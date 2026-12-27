"""Tests for the shadow mode comparison. All data here is synthetic."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.shadow import (
    ShadowThresholds,
    evaluate_shadow,
    format_shadow,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_pairs(n=400):
    """Clean paired records: candidate slightly better on every axis."""
    pairs = []
    for i in range(n):
        latency = 1000.0 + (i % 10) * 10.0
        is_error = i % 50 == 0
        pairs.append({
            "request_id": f"req-{i:04d}",
            "baseline": {
                "error": is_error,
                "latency_ms": latency,
                "cost_usd": 0.006,
                "quality": 0.90,
            },
            "candidate": {
                "error": is_error,
                "latency_ms": latency * 0.95,
                "cost_usd": 0.0058,
                "quality": 0.905,
            },
        })
    return pairs


def check_named(report, name):
    for check in report["checks"]:
        if check["name"] == name:
            return check
    raise AssertionError(f"no check named {name}")


class AdvanceTests(unittest.TestCase):
    def test_clean_candidate_advances(self):
        report = evaluate_shadow(pairs=make_pairs())
        self.assertEqual(report["verdict"], "advance")
        self.assertEqual(report["reasons"], [])
        self.assertTrue(all(c["status"] == "pass" for c in report["checks"]))
        self.assertEqual(len(report["checks"]), 7)

    def test_report_shape_and_json(self):
        report = evaluate_shadow(pairs=make_pairs())
        for check in report["checks"]:
            for key in ("name", "status", "baseline", "candidate",
                        "delta", "ci_low", "ci_high", "margin", "n",
                        "reason"):
                self.assertIn(key, check)
            self.assertTrue(check["reason"])
        self.assertIn("max_error_rate_delta", report["thresholds"])
        self.assertEqual(report["integrity"]["matched_pairs"], 400)
        self.assertEqual(report["integrity"]["match_rate"], 1.0)
        json.dumps(report)

    def test_separate_logs_joined_on_request_id(self):
        pairs = make_pairs()
        baseline = [dict(p["baseline"], request_id=p["request_id"])
                    for p in pairs]
        candidate = [dict(p["candidate"], request_id=p["request_id"])
                     for p in reversed(pairs)]
        report = evaluate_shadow(baseline=baseline, candidate=candidate)
        self.assertEqual(report["verdict"], "advance")

    def test_flat_pairs_accepted(self):
        flat = []
        for pair in make_pairs():
            row = {"request_id": pair["request_id"]}
            for side in ("baseline", "candidate"):
                for key, value in pair[side].items():
                    row[f"{side}_{key}"] = value
            flat.append(row)
        self.assertEqual(evaluate_shadow(pairs=flat)["verdict"], "advance")

    def test_status_strings_accepted(self):
        pairs = make_pairs()
        for pair in pairs:
            for side in ("baseline", "candidate"):
                pair[side]["status"] = (
                    "error" if pair[side].pop("error") else "ok")
        self.assertEqual(evaluate_shadow(pairs=pairs)["verdict"], "advance")

    def test_identical_sides_advance(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"] = copy.deepcopy(pair["baseline"])
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["verdict"], "advance")
        check = check_named(report, "error_rate_delta")
        self.assertEqual(check["delta"], 0.0)
        self.assertEqual(check["discordant_pairs"], 0)


class StatisticalGuardrailTests(unittest.TestCase):
    def test_point_estimate_inside_margin_but_interval_straddles_holds(self):
        # One extra candidate error in 200 pairs: the point delta is
        # inside the margin, but the interval is not, so this holds
        # where a point estimate comparison would advance.
        pairs = make_pairs(n=200)
        pairs[1]["candidate"]["error"] = True
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "error_rate_delta")
        self.assertLess(check["delta"], check["margin"])
        self.assertGreater(check["ci_high"], check["margin"])
        self.assertEqual(check["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_point_estimate_beyond_margin_but_interval_straddles_holds(self):
        # Six extra candidate errors in 200 pairs: the point delta
        # is beyond the margin, but the interval still straddles it,
        # so this holds where a point estimate comparison would
        # reject. Shadow traffic is cheap; gather more.
        pairs = make_pairs(n=200)
        added = 0
        for pair in pairs:
            if not pair["baseline"]["error"] and added < 6:
                pair["candidate"]["error"] = True
                added += 1
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "error_rate_delta")
        self.assertGreater(check["delta"], check["margin"])
        self.assertLess(check["ci_low"], check["margin"])
        self.assertEqual(check["status"], "hold")
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(check["candidate_only_errors"], 6)
        self.assertEqual(check["baseline_only_errors"], 0)

    def test_more_pairs_resolve_the_same_rate(self):
        # The same extra error rate that holds at 200 pairs advances
        # once the sample is large enough to pin the interval down.
        pairs = make_pairs(n=4000)
        pairs[1]["candidate"]["error"] = True
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["verdict"], "advance")

    def test_higher_confidence_widens_interval_to_hold(self):
        pairs = make_pairs()
        pairs[1]["candidate"]["error"] = True
        self.assertEqual(evaluate_shadow(pairs=pairs)["verdict"],
                         "advance")
        report = evaluate_shadow(
            pairs=pairs, thresholds={"confidence": 0.999})
        self.assertEqual(report["verdict"], "hold")

    def test_severe_error_regression_rejects(self):
        pairs = make_pairs()
        for i, pair in enumerate(pairs):
            if i % 10 == 0:
                pair["candidate"]["error"] = True
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "error_rate_delta")
        self.assertGreater(check["ci_low"], check["margin"])
        self.assertEqual(check["status"], "reject")
        self.assertEqual(report["verdict"], "reject")

    def test_latency_regression_rejects(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["latency_ms"] = (
                pair["baseline"]["latency_ms"] * 1.6)
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(
            check_named(report, "latency_delta_ratio")["status"],
            "reject")
        self.assertEqual(report["verdict"], "reject")

    def test_noisy_latency_at_margin_holds(self):
        pairs = make_pairs()
        for i, pair in enumerate(pairs):
            pair["candidate"]["latency_ms"] = (
                500.0 if i % 2 == 0 else 1900.0)
            pair["baseline"]["latency_ms"] = 1000.0
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "latency_delta_ratio")
        self.assertEqual(check["status"], "hold")
        self.assertIn("median_delta", check)

    def test_cost_regression_rejects(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["cost_usd"] = 0.012
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(
            check_named(report, "cost_delta_ratio")["status"], "reject")
        self.assertEqual(report["verdict"], "reject")

    def test_quality_drop_rejects(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["quality"] = 0.80
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "quality_drop")
        self.assertAlmostEqual(check["delta"], 0.10)
        self.assertEqual(check["status"], "reject")
        self.assertEqual(report["verdict"], "reject")

    def test_custom_margin_changes_verdict(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["quality"] = 0.85
        self.assertEqual(evaluate_shadow(pairs=pairs)["verdict"],
                         "reject")
        report = evaluate_shadow(
            pairs=pairs, thresholds={"max_quality_drop": 0.08})
        self.assertEqual(report["verdict"], "advance")


class FailClosedTests(unittest.TestCase):
    def test_nothing_supplied_holds(self):
        report = evaluate_shadow()
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(len(report["checks"]), 7)
        self.assertTrue(report["reasons"])

    def test_undersized_sample_holds(self):
        report = evaluate_shadow(pairs=make_pairs(n=50))
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "paired_sample")["status"], "hold")

    def test_duplicate_ids_hold_and_outrank_rejection(self):
        pairs = make_pairs()
        for i, pair in enumerate(pairs):
            if i % 10 == 0:
                pair["candidate"]["error"] = True
        pairs.append(copy.deepcopy(pairs[0]))
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["integrity"]["duplicate_ids"], 1)
        self.assertEqual(
            check_named(report, "join_integrity")["status"], "hold")
        # The error guardrail alone would reject, but a broken join
        # proves nothing in either direction.
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "reject")
        self.assertEqual(report["verdict"], "hold")

    def test_low_match_rate_holds(self):
        pairs = make_pairs()
        baseline = [dict(p["baseline"], request_id=p["request_id"])
                    for p in pairs]
        candidate = [dict(p["candidate"], request_id=p["request_id"])
                     for p in pairs[:300]]
        report = evaluate_shadow(baseline=baseline, candidate=candidate)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "match_rate")["status"], "hold")
        self.assertEqual(report["integrity"]["unmatched_baseline"], 100)

    def test_missing_quality_holds(self):
        pairs = make_pairs()
        for pair in pairs:
            del pair["candidate"]["quality"]
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "quality_drop")["status"], "hold")

    def test_partial_cost_coverage_holds(self):
        pairs = make_pairs()
        for pair in pairs[:100]:
            del pair["candidate"]["cost_usd"]
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "cost_delta_ratio")
        self.assertEqual(check["status"], "hold")
        self.assertIn("coverage", check["reason"])
        self.assertEqual(report["verdict"], "hold")

    def test_missing_error_field_holds(self):
        pairs = make_pairs()
        del pairs[0]["candidate"]["error"]
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "hold")

    def test_out_of_range_quality_holds(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["quality"] = 1.5
        report = evaluate_shadow(pairs=pairs)
        self.assertEqual(report["verdict"], "hold")

    def test_zero_baseline_latency_holds(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["baseline"]["latency_ms"] = 0.0
        report = evaluate_shadow(pairs=pairs)
        check = check_named(report, "latency_delta_ratio")
        self.assertEqual(check["status"], "hold")
        self.assertIn("zero", check["reason"])

    def test_pairs_and_sides_together_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_shadow(pairs=make_pairs(), baseline=[])


class ThresholdTests(unittest.TestCase):
    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_shadow(pairs=make_pairs(),
                            thresholds={"max_vibes": 1})

    def test_bad_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ShadowThresholds(confidence=1.0)
        with self.assertRaises(ValueError):
            ShadowThresholds(confidence=0.5)

    def test_negative_margin_rejected(self):
        with self.assertRaises(ValueError):
            ShadowThresholds(max_quality_drop=-0.01)

    def test_bad_coverage_rejected(self):
        with self.assertRaises(ValueError):
            ShadowThresholds(min_match_rate=0.0)
        with self.assertRaises(ValueError):
            ShadowThresholds(min_pairs=0)

    def test_thresholds_object_accepted(self):
        report = evaluate_shadow(
            pairs=make_pairs(),
            thresholds=ShadowThresholds(min_pairs=1000))
        self.assertEqual(report["verdict"], "hold")


class FormatAndCliTests(unittest.TestCase):
    def test_format_names_verdict_and_interval(self):
        text = format_shadow(evaluate_shadow(pairs=make_pairs()))
        self.assertIn("shadow comparison: advance", text)
        self.assertIn("error_rate_delta", text)
        self.assertIn("[", text)

    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shadow.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "fde_toolkit", "shadow", str(path)],
                capture_output=True, text=True, cwd=REPO_ROOT,
                env={"PYTHONPATH": str(REPO_ROOT / "src"),
                     "PATH": "/usr/bin:/bin"},
            )

    def test_cli_advance_exit_zero(self):
        result = self.run_cli({"pairs": make_pairs()})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("advance", result.stdout)

    def test_cli_hold_exit_two(self):
        result = self.run_cli({"pairs": make_pairs(n=50)})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("hold", result.stdout)

    def test_cli_reject_exit_three(self):
        pairs = make_pairs()
        for pair in pairs:
            pair["candidate"]["quality"] = 0.80
        result = self.run_cli({"pairs": pairs})
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("reject", result.stdout)

    def test_cli_unknown_key_rejected(self):
        result = self.run_cli({"pairs": [], "surprise": True})
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown shadow config keys", result.stderr)

    def test_cli_pairs_and_sides_rejected(self):
        result = self.run_cli({"pairs": [], "baseline": []})
        self.assertEqual(result.returncode, 1)
        self.assertIn("either pairs or baseline", result.stderr)

    def test_cli_synthetic_example_advances(self):
        result = subprocess.run(
            [sys.executable, "-m", "fde_toolkit", "shadow",
             "examples/synthetic-shadow-config.json"],
            capture_output=True, text=True, cwd=REPO_ROOT,
            env={"PYTHONPATH": str(REPO_ROOT / "src"),
                 "PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("advance", result.stdout)


if __name__ == "__main__":
    unittest.main()
