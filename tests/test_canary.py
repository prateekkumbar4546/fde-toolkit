"""Tests for the canary rollout decision. All data here is synthetic."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.canary import (
    CanaryThresholds,
    evaluate_canary,
    format_canary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def side(n_traces=2000, error_rate=0.02, p95=1800.0, mean_cost=0.006,
         unpriced=0, n_cases=50, recall=0.90, faithfulness=0.90):
    return {
        "traces": {
            "n_traces": n_traces,
            "overall": {
                "n": n_traces,
                "error_rate": error_rate,
                "latency_ms": {"p95": p95},
                "cost_usd": {
                    "mean": mean_cost,
                    "priced_traces": n_traces - unpriced,
                    "unpriced_traces": unpriced,
                },
            },
        },
        "rag": {
            "n_cases": n_cases,
            "retrieval": {"recall_at_k": {"5": recall}},
            "mean_faithfulness_score": faithfulness,
        },
    }


def clean_pair():
    return side(), side(n_traces=500, error_rate=0.018, p95=1750.0,
                        mean_cost=0.0058, recall=0.91, faithfulness=0.91)


def check_named(report, name):
    for check in report["checks"]:
        if check["name"] == name:
            return check
    raise AssertionError(f"no check named {name}")


class PromoteTests(unittest.TestCase):
    def test_clean_canary_promotes(self):
        baseline, canary = clean_pair()
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(report["reasons"], [])
        self.assertTrue(all(c["status"] == "pass" for c in report["checks"]))
        self.assertEqual(len(report["checks"]), 9)

    def test_report_shape(self):
        baseline, canary = clean_pair()
        report = evaluate_canary(baseline=baseline, canary=canary)
        for check in report["checks"]:
            self.assertEqual(
                set(check),
                {"name", "status", "baseline", "canary", "delta",
                 "threshold", "rollback_threshold", "reason"},
            )
            self.assertTrue(check["reason"])
        self.assertIn("max_error_rate_delta", report["thresholds"])
        json.dumps(report)  # report must stay JSON serialisable

    def test_exactly_at_hold_threshold_still_promotes(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.03  # delta = 0.01
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "pass")
        self.assertEqual(report["verdict"], "promote")

    def test_flat_aliases_accepted(self):
        baseline = {
            "traces": {"n_traces": 200, "error_rate": 0.02,
                       "p95_latency_ms": 1800.0, "mean_cost_usd": 0.006},
            "rag": {"n_cases": 50, "recall": 0.90, "faithfulness": 0.90},
        }
        canary = copy.deepcopy(baseline)
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "promote")

    def test_real_module_outputs(self):
        from fde_toolkit import evaluate_rag_dataset
        from fde_toolkit.synthetic import (
            SYNTHETIC_PRICING,
            synthetic_rag_cases,
            synthetic_traces,
        )
        from fde_toolkit.traces import summarize_traces

        traces = summarize_traces(
            synthetic_traces(n=200), pricing=SYNTHETIC_PRICING)
        rag = evaluate_rag_dataset(synthetic_rag_cases())
        both = {"traces": traces, "rag": rag}
        # Identical sides have zero deltas; only the small synthetic
        # RAG set (4 cases) is below the default minimum, so relax it
        # and confirm the wiring reads real module output.
        report = evaluate_canary(
            baseline=both, canary=copy.deepcopy(both),
            thresholds={"min_baseline_rag_cases": 1,
                        "min_canary_rag_cases": 1})
        self.assertEqual(report["verdict"], "promote")


class HoldAndRollbackTests(unittest.TestCase):
    def test_mild_error_regression_holds(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.04
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "hold")
        self.assertTrue(any("error rate" in r for r in report["reasons"]))

    def test_severe_error_regression_rolls_back(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.08
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "rollback")
        check = check_named(report, "error_rate_delta")
        self.assertEqual(check["status"], "rollback")
        self.assertAlmostEqual(check["delta"], 0.06)

    def test_latency_regression_holds_then_rolls_back(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["latency_ms"]["p95"] = 1800.0 * 1.35
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        canary["traces"]["overall"]["latency_ms"]["p95"] = 1800.0 * 1.8
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "rollback")
        check = check_named(report, "p95_latency_delta_ratio")
        self.assertAlmostEqual(check["delta"], 0.8)

    def test_cost_regression_rolls_back(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["cost_usd"]["mean"] = 0.006 * 1.8
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "rollback")
        self.assertEqual(
            check_named(report, "cost_delta_ratio")["status"], "rollback")

    def test_faithfulness_drop_rolls_back(self):
        baseline, canary = clean_pair()
        canary["rag"]["mean_faithfulness_score"] = 0.78
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "rollback")
        check = check_named(report, "faithfulness_drop")
        self.assertAlmostEqual(check["delta"], 0.12)

    def test_recall_drop_holds(self):
        baseline, canary = clean_pair()
        canary["rag"]["retrieval"]["recall_at_k"]["5"] = 0.85
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "recall_at_5_drop")["status"], "hold")

    def test_improvements_never_hold(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.0
        canary["rag"]["mean_faithfulness_score"] = 1.0
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "promote")


class FailClosedTests(unittest.TestCase):
    def test_nothing_supplied_holds(self):
        report = evaluate_canary()
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(len(report["checks"]), 9)
        self.assertEqual(len(report["reasons"]), 9)

    def test_missing_canary_rag_holds(self):
        baseline, canary = clean_pair()
        del canary["rag"]
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "canary_rag_cases")["status"], "missing")
        self.assertEqual(
            check_named(report, "faithfulness_drop")["status"], "hold")

    def test_missing_baseline_traces_holds(self):
        baseline, canary = clean_pair()
        del baseline["traces"]
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "baseline_traces")["status"], "missing")

    def test_undersized_canary_holds(self):
        baseline, _ = clean_pair()
        canary = side(n_traces=50, error_rate=0.018)
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "canary_traces")["status"], "insufficient")
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "hold")

    def test_undersized_severe_error_holds_not_rollback(self):
        baseline, _ = clean_pair()
        canary = side(n_traces=20, error_rate=0.30)
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertNotIn(
            "rollback", {c["status"] for c in report["checks"]})

    def test_undersized_rag_holds(self):
        baseline, canary = clean_pair()
        canary["rag"]["n_cases"] = 5
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "canary_rag_cases")["status"],
            "insufficient")

    def test_missing_rag_but_severe_error_rolls_back(self):
        baseline, canary = clean_pair()
        del canary["rag"]
        canary["traces"]["overall"]["error_rate"] = 0.09
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "rollback")

    def test_unpriced_canary_traces_block_cost(self):
        baseline, _ = clean_pair()
        canary = side(n_traces=500, error_rate=0.018, unpriced=10)
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        check = check_named(report, "cost_delta_ratio")
        self.assertEqual(check["status"], "hold")
        self.assertIn("unpriced", check["reason"])

    def test_out_of_range_error_rate_holds(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 1.5
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check_named(report, "error_rate_delta")["status"], "hold")

    def test_zero_baseline_p95_holds(self):
        baseline = side(p95=0.0)
        _, canary = clean_pair()
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")
        check = check_named(report, "p95_latency_delta_ratio")
        self.assertIn("zero", check["reason"])

    def test_non_numeric_values_hold(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = "low"
        canary["rag"]["mean_faithfulness_score"] = True
        report = evaluate_canary(baseline=baseline, canary=canary)
        self.assertEqual(report["verdict"], "hold")


class ThresholdTests(unittest.TestCase):
    def test_custom_thresholds_change_verdict(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.04
        report = evaluate_canary(
            baseline=baseline, canary=canary,
            thresholds={"max_error_rate_delta": 0.05,
                        "rollback_error_rate_delta": 0.10})
        self.assertEqual(report["verdict"], "promote")

    def test_thresholds_object_accepted(self):
        baseline, canary = clean_pair()
        report = evaluate_canary(
            baseline=baseline, canary=canary,
            thresholds=CanaryThresholds(min_canary_traces=1000))
        self.assertEqual(report["verdict"], "hold")

    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_canary(thresholds={"max_vibes": 1})

    def test_rollback_below_hold_rejected(self):
        with self.assertRaises(ValueError):
            CanaryThresholds(max_error_rate_delta=0.05,
                             rollback_error_rate_delta=0.01)

    def test_negative_threshold_rejected(self):
        with self.assertRaises(ValueError):
            CanaryThresholds(max_cost_delta_ratio=-0.1)

    def test_recall_k_selects_recall_value(self):
        baseline, canary = clean_pair()
        for s in (baseline, canary):
            s["rag"]["retrieval"]["recall_at_k"] = {"1": 0.70, "5": 0.90}
        canary["rag"]["retrieval"]["recall_at_k"]["1"] = 0.60
        report = evaluate_canary(
            baseline=baseline, canary=canary, thresholds={"recall_k": 1})
        self.assertEqual(report["verdict"], "rollback")
        self.assertEqual(
            check_named(report, "recall_at_1_drop")["status"], "rollback")


class FormatAndCliTests(unittest.TestCase):
    def test_format_names_verdict_and_reasons(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.09
        text = format_canary(evaluate_canary(baseline=baseline,
                                             canary=canary))
        self.assertIn("canary rollout: rollback", text)
        self.assertIn("error_rate_delta", text)
        self.assertIn("reasons:", text)

    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "canary.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "fde_toolkit", "canary", str(path)],
                capture_output=True, text=True, cwd=REPO_ROOT,
                env={"PYTHONPATH": str(REPO_ROOT / "src"),
                     "PATH": "/usr/bin:/bin"},
            )

    def test_cli_promote_exit_zero(self):
        baseline, canary = clean_pair()
        result = self.run_cli({"baseline": baseline, "canary": canary})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("promote", result.stdout)

    def test_cli_hold_exit_two(self):
        baseline, canary = clean_pair()
        del canary["rag"]
        result = self.run_cli({"baseline": baseline, "canary": canary})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("hold", result.stdout)

    def test_cli_rollback_exit_three(self):
        baseline, canary = clean_pair()
        canary["traces"]["overall"]["error_rate"] = 0.09
        result = self.run_cli({"baseline": baseline, "canary": canary})
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("rollback", result.stdout)

    def test_cli_unknown_key_rejected(self):
        result = self.run_cli({"baseline": {}, "canary": {},
                               "surprise": True})
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown canary config keys", result.stderr)

    def test_cli_synthetic_example_promotes(self):
        result = subprocess.run(
            [sys.executable, "-m", "fde_toolkit", "canary",
             "examples/synthetic-canary-config.json"],
            capture_output=True, text=True, cwd=REPO_ROOT,
            env={"PYTHONPATH": str(REPO_ROOT / "src"),
                 "PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("promote", result.stdout)


if __name__ == "__main__":
    unittest.main()
