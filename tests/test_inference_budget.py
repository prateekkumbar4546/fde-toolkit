"""Tests for the inference budget gate."""

import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    InferenceBudgetThresholds,
    evaluate_inference_budget,
    format_inference_budget,
)
from fde_toolkit.cli import main
from fde_toolkit.synthetic import (
    SYNTHETIC_INFERENCE_PRICING,
    synthetic_inference_records,
    synthetic_inference_thresholds,
)

PRICING = {"input_per_1m": 1.0, "cached_input_per_1m": 0.25,
           "output_per_1m": 4.0}
BUDGETS = {
    "max_cost_per_successful_task_usd": 0.01,
    "max_p95_latency_ms": 2500.0,
    "max_mean_total_tokens": 4000.0,
    "max_mean_output_tokens": 600.0,
    "min_kv_cache_hit_rate": 0.5,
    "min_success_rate": 0.9,
    "min_records": 50,
}


def records(n=200, **overrides):
    rows = []
    for i in range(n):
        row = {
            "task_id": f"task-{i}",
            "success": i % 50 != 0,
            "latency_ms": 1000.0 + (i % 20) * 10.0,
            "input_tokens": 3000,
            "output_tokens": 400,
            "cached_tokens": 2100,
        }
        row.update(overrides)
        rows.append(row)
    return rows


def check(report, name):
    return next(c for c in report["checks"] if c["name"] == name)


class InferenceBudgetTests(unittest.TestCase):
    def evaluate(self, rows, budgets=None, pricing=PRICING):
        return evaluate_inference_budget(
            rows, budgets or BUDGETS, pricing)

    def test_clean_candidate_within_budget(self):
        report = self.evaluate(records())
        self.assertEqual(report["verdict"], "within_budget")
        self.assertEqual(report["reasons"], [])
        self.assertAlmostEqual(
            report["summary"]["kv_cache_hit_rate"], 0.7)
        self.assertAlmostEqual(report["summary"]["success_rate"], 0.98)

    def test_cost_per_successful_task_counts_failures_in_numerator(self):
        # 100 tasks at 0.01 each, half fail: cost per success doubles.
        rows = records(100, cost_usd=0.01)
        for i, row in enumerate(rows):
            row["success"] = i % 2 == 0
        report = self.evaluate(rows, {**BUDGETS, "min_success_rate": 0.4})
        self.assertAlmostEqual(
            report["summary"]["cost_per_successful_task_usd"], 0.02)
        self.assertAlmostEqual(
            report["summary"]["cost_per_1000_successful_tasks_usd"], 20.0)
        self.assertEqual(
            check(report, "cost_per_successful_task")["status"], "fail")
        self.assertEqual(report["verdict"], "over_budget")

    def test_cached_tokens_billed_at_cached_price(self):
        rows = records(100, success=True)
        report = self.evaluate(rows)
        # (900 uncached * 1.0 + 2100 cached * 0.25 + 400 out * 4.0)
        # per 1M tokens = 3025 / 1e6 per task, all succeed.
        self.assertAlmostEqual(
            report["summary"]["cost_per_successful_task_usd"],
            0.003025, places=9)

    def test_no_cached_price_means_no_invented_discount(self):
        pricing = {"input_per_1m": 1.0, "output_per_1m": 4.0}
        report = self.evaluate(records(100, success=True), pricing=pricing)
        self.assertAlmostEqual(
            report["summary"]["cost_per_successful_task_usd"],
            0.0046, places=9)

    def test_per_model_pricing_table(self):
        rows = records(100, success=True)
        for row in rows:
            row["model"] = "model-b"
        pricing = {"model-b": PRICING, "model-a": {
            "input_per_1m": 9.0, "output_per_1m": 9.0}}
        report = self.evaluate(rows, pricing=pricing)
        self.assertAlmostEqual(
            report["summary"]["cost_per_successful_task_usd"],
            0.003025, places=9)

    def test_unknown_model_is_unpriced_and_holds(self):
        rows = records(100, success=True)
        for row in rows:
            row["model"] = "model-z"
        report = self.evaluate(rows, pricing={"model-b": PRICING})
        self.assertEqual(
            check(report, "cost_per_successful_task")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")
        self.assertIsNone(
            report["summary"]["cost_per_successful_task_usd"])

    def test_explicit_cost_wins_over_pricing(self):
        rows = records(100, success=True, cost_usd=0.005)
        report = self.evaluate(rows)
        self.assertAlmostEqual(
            report["summary"]["cost_per_successful_task_usd"], 0.005)

    def test_interval_straddling_budget_holds(self):
        # Mean total tokens 3400 with wide spread, budget at the mean:
        # the point estimate sits on the budget and the interval
        # straddles it, so the gate holds instead of guessing.
        rows = records(60)
        for i, row in enumerate(rows):
            row["input_tokens"] = 1000 if i % 2 == 0 else 5000
            row["cached_tokens"] = int(row["input_tokens"] * 0.7)
        budgets = {**BUDGETS, "max_mean_total_tokens": 3400.0}
        report = self.evaluate(rows, budgets)
        token_check = check(report, "mean_total_tokens")
        self.assertEqual(token_check["status"], "hold")
        self.assertLess(token_check["ci_low"], 3400.0)
        self.assertGreater(token_check["ci_high"], 3400.0)
        self.assertEqual(report["verdict"], "hold")

    def test_clearly_over_budget_fails(self):
        report = self.evaluate(records(200, latency_ms=9000.0))
        self.assertEqual(check(report, "p95_latency")["status"], "fail")
        self.assertEqual(report["verdict"], "over_budget")

    def test_low_cache_hit_rate_fails_floor(self):
        report = self.evaluate(records(200, cached_tokens=300))
        self.assertEqual(
            check(report, "kv_cache_hit_rate")["status"], "fail")
        self.assertEqual(report["verdict"], "over_budget")

    def test_cache_hit_rate_is_token_weighted(self):
        # Many small fully cached prompts, one huge uncached prompt:
        # a per record average would read near 1, the token weighted
        # rate must not.
        rows = records(99, input_tokens=100, cached_tokens=100,
                       success=True)
        rows.append({**rows[0], "task_id": "task-big",
                     "input_tokens": 100000, "cached_tokens": 0})
        report = self.evaluate(rows)
        self.assertLess(report["summary"]["kv_cache_hit_rate"], 0.1)

    def test_cache_hit_rate_field_accepted(self):
        rows = records(100, success=True)
        for row in rows:
            del row["cached_tokens"]
            row["kv_cache_hit_rate"] = 0.7
        report = self.evaluate(rows)
        self.assertAlmostEqual(
            report["summary"]["kv_cache_hit_rate"], 0.7)

    def test_success_floor_catches_cheap_failures(self):
        rows = records(200, cost_usd=0.0001)
        for i, row in enumerate(rows):
            row["success"] = i % 2 == 0
        report = self.evaluate(rows)
        self.assertEqual(
            check(report, "cost_per_successful_task")["status"], "pass")
        self.assertEqual(check(report, "success_rate")["status"], "fail")
        self.assertEqual(report["verdict"], "over_budget")

    def test_no_budgets_holds_instead_of_passing_vacuously(self):
        report = evaluate_inference_budget(records(), {"min_records": 50},
                                           PRICING)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            check(report, "budgets_configured")["status"], "hold")
        # Summary still reports the measured quantities.
        self.assertIsNotNone(report["summary"]["p95_latency_ms"])

    def test_unset_budget_is_not_checked(self):
        budgets = {"max_p95_latency_ms": 2500.0, "min_records": 50}
        report = self.evaluate(records(200, cached_tokens=0), budgets)
        names = [c["name"] for c in report["checks"]]
        self.assertNotIn("kv_cache_hit_rate", names)
        self.assertEqual(report["verdict"], "within_budget")

    def test_undersized_sample_holds(self):
        report = self.evaluate(records(10))
        self.assertEqual(check(report, "sample_size")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_partial_coverage_holds_that_check(self):
        rows = records(200)
        for row in rows[100:]:
            del row["cached_tokens"]
        report = self.evaluate(rows)
        cache_check = check(report, "kv_cache_hit_rate")
        self.assertEqual(cache_check["status"], "hold")
        self.assertAlmostEqual(cache_check["coverage"], 0.5)
        self.assertEqual(report["verdict"], "hold")

    def test_duplicate_task_ids_hold_and_outrank_failure(self):
        rows = records(200, latency_ms=9000.0)
        rows[1]["task_id"] = rows[0]["task_id"]
        report = self.evaluate(rows)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["integrity"]["duplicate_task_ids"], 1)

    def test_cached_above_input_is_integrity_hold(self):
        rows = records(200)
        rows[0]["cached_tokens"] = 99999
        report = self.evaluate(rows)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            report["integrity"]["cache_inconsistent_records"], 1)

    def test_unknown_success_holds(self):
        rows = records(200)
        for row in rows:
            del row["success"]
        report = self.evaluate(rows)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(
            report["integrity"]["success_unknown_records"], 200)

    def test_status_and_error_spellings(self):
        rows = records(100)
        for i, row in enumerate(rows):
            del row["success"]
            row["status"] = "error" if i % 50 == 0 else "ok"
        report = self.evaluate(rows)
        self.assertAlmostEqual(report["summary"]["success_rate"], 0.98)

    def test_no_successes_holds_cost_check(self):
        rows = records(100, success=False, cost_usd=0.01)
        budgets = {**BUDGETS, "min_success_rate": None}
        report = self.evaluate(rows, budgets)
        self.assertEqual(
            check(report, "cost_per_successful_task")["status"], "hold")
        self.assertIsNone(
            report["summary"]["cost_per_successful_task_usd"])

    def test_empty_records_hold(self):
        report = self.evaluate([])
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["n_records"], 0)

    def test_malformed_records_hold(self):
        rows = records(100) + ["not a record"]
        report = self.evaluate(rows)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["integrity"]["malformed_records"], 1)

    def test_thresholds_validation(self):
        with self.assertRaises(ValueError):
            InferenceBudgetThresholds(max_p95_latency_ms=-1)
        with self.assertRaises(ValueError):
            InferenceBudgetThresholds(min_kv_cache_hit_rate=1.5)
        with self.assertRaises(ValueError):
            InferenceBudgetThresholds(confidence=1.0)
        with self.assertRaises(ValueError):
            InferenceBudgetThresholds.from_dict({"unknown_budget": 1})
        limits = InferenceBudgetThresholds.from_dict(BUDGETS)
        self.assertEqual(limits.budgets_set(), 6)
        self.assertEqual(limits.to_dict()["min_records"], 50)

    def test_synthetic_demo_data_within_budget(self):
        report = evaluate_inference_budget(
            synthetic_inference_records(),
            synthetic_inference_thresholds(),
            SYNTHETIC_INFERENCE_PRICING)
        self.assertEqual(report["verdict"], "within_budget")
        text = format_inference_budget(report)
        self.assertIn("within_budget", text)
        self.assertIn("kv_cache_hit_rate", text)

    def test_cli_exit_codes(self):
        cases = [
            (records(), 0),
            (records(10), 2),
            (records(200, latency_ms=9000.0), 3),
        ]
        for rows, expected in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.json"
                path.write_text(json.dumps({
                    "records": rows, "thresholds": BUDGETS,
                    "pricing": PRICING}), encoding="utf-8")
                self.assertEqual(
                    main(["inference-budget", str(path)]), expected)

    def test_cli_rejects_unknown_config_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"records": [], "bogus": 1}),
                            encoding="utf-8")
            self.assertEqual(main(["inference-budget", str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
