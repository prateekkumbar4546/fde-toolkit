"""Tests for the deployment gate. All signal data here is synthetic."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.gate import GateThresholds, evaluate_gate, format_gate

REPO_ROOT = Path(__file__).resolve().parent.parent


def passing_readiness():
    return {"score": 0.92, "verdict": "ready", "blockers": []}


def passing_traces():
    return {
        "n_traces": 200,
        "overall": {
            "n": 200,
            "error_rate": 0.01,
            "latency_ms": {"p95": 1800.0},
            "cost_usd": {"priced_traces": 200, "unpriced_traces": 0},
        },
    }


def passing_rag():
    return {
        "n_cases": 50,
        "retrieval": {"recall_at_k": {"1": 0.7, "5": 0.9, "10": 0.95}},
        "mean_faithfulness_score": 0.9,
        "mean_citation_coverage": 0.88,
    }


def passing_signals():
    return {
        "readiness": passing_readiness(),
        "traces": passing_traces(),
        "rag": passing_rag(),
    }


def check_named(report, name):
    for check in report["checks"]:
        if check["name"] == name:
            return check
    raise AssertionError(f"no check named {name}")


class GatePassTests(unittest.TestCase):
    def test_all_signals_pass(self):
        report = evaluate_gate(**passing_signals())
        self.assertEqual(report["verdict"], "pass")
        self.assertTrue(report["passed"])
        self.assertEqual(report["reasons"], [])
        self.assertTrue(all(c["passed"] for c in report["checks"]))
        self.assertEqual(len(report["checks"]), 8)

    def test_report_shape(self):
        report = evaluate_gate(**passing_signals())
        for check in report["checks"]:
            self.assertEqual(
                set(check),
                {"name", "observed", "threshold", "passed", "reason"},
            )
        self.assertIn("min_readiness_score", report["thresholds"])
        json.dumps(report)  # report must stay JSON serialisable

    def test_real_module_outputs_pass(self):
        from fde_toolkit import evaluate_rag_dataset, score_readiness
        from fde_toolkit.readiness import DEFAULT_CHECKLIST
        from fde_toolkit.synthetic import (
            SYNTHETIC_PRICING,
            synthetic_rag_cases,
            synthetic_traces,
        )
        from fde_toolkit.traces import summarize_traces

        readiness = score_readiness(
            {item.item_id: "done" for item in DEFAULT_CHECKLIST})
        traces = summarize_traces(
            synthetic_traces(), pricing=SYNTHETIC_PRICING)
        rag = evaluate_rag_dataset(synthetic_rag_cases())
        # Synthetic data has planted RAG failures, so relax those two
        # thresholds and confirm the wiring reads real module output.
        report = evaluate_gate(
            readiness=readiness,
            traces=traces,
            rag=rag,
            thresholds={
                "max_error_rate": 0.05,
                "min_faithfulness": 0.75,
                "min_citation_coverage": 0.85,
            },
        )
        self.assertEqual(report["verdict"], "pass", report["reasons"])

    def test_flat_aliases_accepted(self):
        report = evaluate_gate(
            readiness=passing_readiness(),
            traces={
                "n_traces": 10,
                "error_rate": 0.0,
                "p95_latency_ms": 900.0,
                "cost_completeness": 1.0,
            },
            rag={
                "n_cases": 10,
                "recall": 0.9,
                "faithfulness": 0.9,
                "citation_coverage": 0.9,
            },
        )
        self.assertEqual(report["verdict"], "pass", report["reasons"])


class GateFailureTests(unittest.TestCase):
    def assert_single_failure(self, report, name):
        self.assertEqual(report["verdict"], "fail")
        self.assertFalse(report["passed"])
        failed = [c["name"] for c in report["checks"] if not c["passed"]]
        self.assertEqual(failed, [name])
        self.assertEqual(len(report["reasons"]), 1)

    def test_low_readiness_score_fails(self):
        signals = passing_signals()
        signals["readiness"]["score"] = 0.5
        self.assert_single_failure(evaluate_gate(**signals), "readiness_score")

    def test_blocker_fails_even_with_high_score(self):
        signals = passing_signals()
        signals["readiness"]["blockers"] = [{"item_id": "rollback"}]
        report = evaluate_gate(**signals)
        self.assert_single_failure(report, "readiness_blockers")
        self.assertEqual(
            check_named(report, "readiness_blockers")["observed"], 1)

    def test_high_error_rate_fails(self):
        signals = passing_signals()
        signals["traces"]["overall"]["error_rate"] = 0.2
        self.assert_single_failure(evaluate_gate(**signals), "trace_error_rate")

    def test_slow_p95_fails(self):
        signals = passing_signals()
        signals["traces"]["overall"]["latency_ms"]["p95"] = 9000.0
        self.assert_single_failure(
            evaluate_gate(**signals), "trace_p95_latency_ms")

    def test_unpriced_traces_fail_cost_completeness(self):
        signals = passing_signals()
        signals["traces"]["overall"]["cost_usd"] = {
            "priced_traces": 190, "unpriced_traces": 10}
        report = evaluate_gate(**signals)
        self.assert_single_failure(report, "trace_cost_completeness")
        self.assertAlmostEqual(
            check_named(report, "trace_cost_completeness")["observed"], 0.95)

    def test_low_recall_fails(self):
        signals = passing_signals()
        signals["rag"]["retrieval"]["recall_at_k"]["5"] = 0.4
        self.assert_single_failure(evaluate_gate(**signals), "rag_recall_at_5")

    def test_low_faithfulness_fails(self):
        signals = passing_signals()
        signals["rag"]["mean_faithfulness_score"] = 0.3
        self.assert_single_failure(evaluate_gate(**signals), "rag_faithfulness")

    def test_low_citation_coverage_fails(self):
        signals = passing_signals()
        signals["rag"]["mean_citation_coverage"] = 0.3
        self.assert_single_failure(
            evaluate_gate(**signals), "rag_citation_coverage")


class GateFailClosedTests(unittest.TestCase):
    def test_no_signals_at_all_fails_every_check(self):
        report = evaluate_gate()
        self.assertEqual(report["verdict"], "fail")
        self.assertTrue(all(not c["passed"] for c in report["checks"]))
        self.assertTrue(
            all(c["observed"] is None for c in report["checks"]))
        self.assertTrue(
            all("failing closed" in r for r in report["reasons"]))

    def test_each_missing_section_fails_only_its_checks(self):
        cases = {
            "readiness": {"readiness_score", "readiness_blockers"},
            "traces": {
                "trace_error_rate",
                "trace_p95_latency_ms",
                "trace_cost_completeness",
            },
            "rag": {
                "rag_recall_at_5",
                "rag_faithfulness",
                "rag_citation_coverage",
            },
        }
        for section, expected_failed in cases.items():
            with self.subTest(section=section):
                signals = passing_signals()
                signals[section] = None
                report = evaluate_gate(**signals)
                failed = {c["name"] for c in report["checks"]
                          if not c["passed"]}
                self.assertEqual(failed, expected_failed)
                for reason in report["reasons"]:
                    self.assertIn("failing closed", reason)

    def test_empty_sections_fail_closed(self):
        report = evaluate_gate(readiness={}, traces={}, rag={})
        self.assertEqual(report["verdict"], "fail")
        self.assertTrue(all(not c["passed"] for c in report["checks"]))

    def test_zero_traces_fail_closed(self):
        signals = passing_signals()
        signals["traces"] = {
            "n_traces": 0,
            "overall": {
                "n": 0,
                "error_rate": 0.0,
                "latency_ms": {"p95": 0.0},
                "cost_usd": {"priced_traces": 0, "unpriced_traces": 0},
            },
        }
        report = evaluate_gate(**signals)
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertEqual(failed, {
            "trace_error_rate",
            "trace_p95_latency_ms",
            "trace_cost_completeness",
        })

    def test_zero_rag_cases_fail_closed(self):
        signals = passing_signals()
        signals["rag"] = {
            "n_cases": 0,
            "retrieval": {"recall_at_k": {"5": 0.0}},
            "mean_faithfulness_score": 0.0,
            "mean_citation_coverage": 0.0,
        }
        report = evaluate_gate(**signals)
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertEqual(failed, {
            "rag_recall_at_5", "rag_faithfulness", "rag_citation_coverage"})

    def test_missing_field_fails_closed_not_skipped(self):
        signals = passing_signals()
        del signals["rag"]["mean_faithfulness_score"]
        report = evaluate_gate(**signals)
        check = check_named(report, "rag_faithfulness")
        self.assertFalse(check["passed"])
        self.assertIsNone(check["observed"])
        self.assertIn("failing closed", check["reason"])

    def test_non_numeric_value_fails_closed(self):
        signals = passing_signals()
        signals["traces"]["overall"]["error_rate"] = "low"
        report = evaluate_gate(**signals)
        check = check_named(report, "trace_error_rate")
        self.assertFalse(check["passed"])
        self.assertIsNone(check["observed"])

    def test_missing_recall_k_fails_closed(self):
        signals = passing_signals()
        signals["rag"]["retrieval"]["recall_at_k"] = {"1": 0.9}
        report = evaluate_gate(**signals)
        check = check_named(report, "rag_recall_at_5")
        self.assertFalse(check["passed"])
        self.assertIn("recall@5", check["reason"])


class GateThresholdTests(unittest.TestCase):
    def test_threshold_override_can_pass_a_borderline_signal(self):
        signals = passing_signals()
        signals["readiness"]["score"] = 0.7
        self.assertEqual(evaluate_gate(**signals)["verdict"], "fail")
        report = evaluate_gate(
            thresholds={"min_readiness_score": 0.65}, **signals)
        self.assertEqual(report["verdict"], "pass", report["reasons"])
        self.assertEqual(report["thresholds"]["min_readiness_score"], 0.65)

    def test_threshold_override_can_tighten(self):
        report = evaluate_gate(
            thresholds={"max_p95_latency_ms": 1000.0}, **passing_signals())
        self.assertEqual(report["verdict"], "fail")
        self.assertFalse(
            check_named(report, "trace_p95_latency_ms")["passed"])

    def test_recall_k_override_reads_that_k(self):
        report = evaluate_gate(
            thresholds={"recall_k": 1, "min_recall": 0.65},
            **passing_signals())
        self.assertEqual(report["verdict"], "pass", report["reasons"])
        self.assertTrue(check_named(report, "rag_recall_at_1")["passed"])

    def test_min_sample_overrides(self):
        report = evaluate_gate(
            thresholds={"min_traces": 500, "min_rag_cases": 100},
            **passing_signals())
        self.assertEqual(report["verdict"], "fail")
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertEqual(len(failed), 6)

    def test_thresholds_object_accepted(self):
        report = evaluate_gate(
            thresholds=GateThresholds(min_readiness_score=0.95),
            **passing_signals())
        self.assertEqual(report["verdict"], "fail")

    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_gate(thresholds={"min_vibes": 0.5}, **passing_signals())

    def test_out_of_range_threshold_rejected(self):
        with self.assertRaises(ValueError):
            GateThresholds(min_recall=1.5)
        with self.assertRaises(ValueError):
            GateThresholds(recall_k=0)
        with self.assertRaises(ValueError):
            GateThresholds(max_error_rate=-0.1)


class GateFormatAndCliTests(unittest.TestCase):
    def test_format_gate_names_verdict_and_reasons(self):
        text = format_gate(evaluate_gate())
        self.assertIn("deployment gate: fail", text)
        self.assertIn("missing", text)
        self.assertIn("failing closed", text)

    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "fde_toolkit", "gate", str(path),
                 "--json"],
                cwd=REPO_ROOT,
                env={"PYTHONPATH": str(REPO_ROOT / "src"),
                     "PATH": "/usr/bin:/bin"},
                capture_output=True, text=True, timeout=30,
            )

    def test_cli_pass_exits_zero(self):
        result = self.run_cli(passing_signals())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["verdict"], "pass")

    def test_cli_fail_exits_two(self):
        config = passing_signals()
        config["rag"]["mean_faithfulness_score"] = 0.1
        result = self.run_cli(config)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stdout)["verdict"], "fail")

    def test_cli_missing_section_fails_closed(self):
        config = passing_signals()
        del config["traces"]
        result = self.run_cli(config)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["verdict"], "fail")
        self.assertTrue(any("trace summary missing" in r
                            for r in report["reasons"]))


if __name__ == "__main__":
    unittest.main()
