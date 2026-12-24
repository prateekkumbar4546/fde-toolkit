import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.synthetic import SYNTHETIC_PRICING, synthetic_traces
from fde_toolkit.traces import (
    Trace,
    estimate_cost,
    format_summary,
    load_traces_jsonl,
    percentile,
    summarize_traces,
)


def make_trace(**overrides):
    values = dict(
        trace_id="t1", model="model-a", latency_ms=1000.0,
        prompt_name="support-answer", prompt_version="1.0.0",
        input_tokens=1000, output_tokens=100,
    )
    values.update(overrides)
    return Trace(**values)


class TraceTests(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            make_trace(latency_ms=-1)
        with self.assertRaises(ValueError):
            make_trace(input_tokens=-5)

    def test_error_detection(self):
        self.assertFalse(make_trace(status="ok").is_error)
        self.assertTrue(make_trace(status="error", error_type="timeout").is_error)
        self.assertTrue(make_trace(status="rate_limited").is_error)

    def test_from_dict_aliases(self):
        trace = Trace.from_dict(
            {"id": "x", "model": "m", "latency_s": 1.5, "error_type": "timeout"}
        )
        self.assertEqual(trace.trace_id, "x")
        self.assertEqual(trace.latency_ms, 1500.0)
        self.assertTrue(trace.is_error)
        with self.assertRaises(ValueError):
            Trace.from_dict({"latency_ms": 10})


class CostTests(unittest.TestCase):
    def test_estimate_from_pricing(self):
        trace = make_trace(input_tokens=1_000_000, output_tokens=1_000_000)
        self.assertEqual(estimate_cost(trace, SYNTHETIC_PRICING), 18.0)

    def test_explicit_cost_wins(self):
        trace = make_trace(cost_usd=0.25)
        self.assertEqual(estimate_cost(trace, SYNTHETIC_PRICING), 0.25)

    def test_unknown_model_unpriced_not_free(self):
        trace = make_trace(model="unknown-model")
        self.assertIsNone(estimate_cost(trace, SYNTHETIC_PRICING))


class PercentileTests(unittest.TestCase):
    def test_percentiles(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 100), 100)
        self.assertEqual(percentile(values, 0), 1)
        self.assertEqual(percentile([], 95), 0.0)
        with self.assertRaises(ValueError):
            percentile(values, 101)


class SummarizeTests(unittest.TestCase):
    def test_grouping_by_model_and_prompt(self):
        traces = [
            make_trace(trace_id="1", model="model-a", latency_ms=100),
            make_trace(trace_id="2", model="model-a", latency_ms=300,
                       status="error", error_type="timeout"),
            make_trace(trace_id="3", model="model-b", latency_ms=200,
                       prompt_version="1.1.0"),
        ]
        summary = summarize_traces(
            traces, group_by=("model", "prompt"), pricing=SYNTHETIC_PRICING
        )
        self.assertEqual(summary["n_traces"], 3)
        self.assertEqual(summary["overall"]["errors"], 1)
        self.assertAlmostEqual(summary["overall"]["error_rate"], 1 / 3)
        self.assertEqual(summary["groups"]["model"]["model-a"]["n"], 2)
        self.assertEqual(
            summary["groups"]["model"]["model-a"]["error_types"], {"timeout": 1}
        )
        self.assertIn("support-answer@1.1.0", summary["groups"]["prompt"])
        self.assertEqual(summary["overall"]["cost_usd"]["unpriced_traces"], 0)
        self.assertGreater(summary["overall"]["cost_usd"]["total"], 0)

    def test_unpriced_counted(self):
        summary = summarize_traces([make_trace(model="mystery")], group_by="model")
        self.assertEqual(summary["overall"]["cost_usd"]["unpriced_traces"], 1)
        self.assertEqual(summary["overall"]["cost_usd"]["total"], 0.0)

    def test_unknown_group_key(self):
        with self.assertRaises(ValueError):
            summarize_traces([], group_by="customer")

    def test_empty(self):
        summary = summarize_traces([], group_by="model")
        self.assertEqual(summary["n_traces"], 0)
        self.assertEqual(summary["overall"]["latency_ms"]["p95"], 0.0)

    def test_synthetic_and_format(self):
        summary = summarize_traces(
            synthetic_traces(), group_by=("model", "prompt"),
            pricing=SYNTHETIC_PRICING,
        )
        self.assertEqual(summary["n_traces"], 60)
        text = format_summary(summary)
        self.assertIn("by model:", text)
        self.assertIn("p95", text)

    def test_load_jsonl(self):
        records = [
            {"trace_id": "1", "model": "model-a", "latency_ms": 100},
            {"trace_id": "2", "model": "model-b", "latency_ms": 200},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traces.jsonl"
            path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n\n",
                encoding="utf-8",
            )
            traces = load_traces_jsonl(path)
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"model": "m"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_traces_jsonl(bad)
        self.assertEqual(len(traces), 2)


if __name__ == "__main__":
    unittest.main()
