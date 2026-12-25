import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.otel import load_traces_otlp, traces_from_otlp
from fde_toolkit.traces import summarize_traces


def span(name="chat", model="model-a", start=1_700_000_000_000_000_000,
         duration_ms=250, status_code=1, extra_attrs=None, events=None):
    attrs = [
        {"key": "gen_ai.request.model", "value": {"stringValue": model}},
        {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "120"}},
        {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "45"}},
    ]
    attrs.extend(extra_attrs or [])
    result = {
        "traceId": "abc123",
        "spanId": "span-1",
        "parentSpanId": "parent-1",
        "name": name,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + duration_ms * 1_000_000),
        "attributes": attrs,
        "status": {"code": status_code},
    }
    if events:
        result["events"] = events
    return result


def payload(spans, service="support-api"):
    return {
        "resourceSpans": [{
            "resource": {"attributes": [
                {"key": "service.name", "value": {"stringValue": service}},
            ]},
            "scopeSpans": [{"scope": {"name": "test"}, "spans": spans}],
        }]
    }


class OtlpAdapterTests(unittest.TestCase):
    def test_genai_span_maps_to_trace(self):
        report = traces_from_otlp(payload([span()]))
        self.assertEqual(report["skipped_non_genai"], 0)
        trace = report["traces"][0]
        self.assertEqual(trace.model, "model-a")
        self.assertEqual(trace.operation, "chat")
        self.assertEqual(trace.latency_ms, 250.0)
        self.assertEqual(trace.input_tokens, 120)
        self.assertEqual(trace.output_tokens, 45)
        self.assertEqual(trace.status, "ok")
        self.assertEqual(trace.metadata["service_name"], "support-api")
        self.assertEqual(trace.metadata["parent_span_id"], "parent-1")
        self.assertTrue(trace.timestamp.startswith("2023-11-14T"))

    def test_response_model_wins_and_old_token_spellings_work(self):
        s = span(extra_attrs=[
            {"key": "gen_ai.response.model", "value": {"stringValue": "model-b"}},
        ])
        s["attributes"] = [
            a for a in s["attributes"]
            if "usage" not in a["key"]
        ] + [
            {"key": "gen_ai.usage.prompt_tokens", "value": {"intValue": 10}},
            {"key": "gen_ai.usage.completion_tokens", "value": {"intValue": 3}},
        ]
        trace = traces_from_otlp(payload([s]))["traces"][0]
        self.assertEqual(trace.model, "model-b")
        self.assertEqual((trace.input_tokens, trace.output_tokens), (10, 3))

    def test_error_status_and_exception_event(self):
        s = span(status_code=2, events=[{
            "name": "exception",
            "attributes": [
                {"key": "exception.type", "value": {"stringValue": "RateLimitError"}},
            ],
        }])
        trace = traces_from_otlp(payload([s]))["traces"][0]
        self.assertEqual(trace.status, "error")
        self.assertEqual(trace.error_type, "RateLimitError")
        self.assertTrue(trace.is_error)

    def test_non_genai_spans_skipped_by_default_kept_on_request(self):
        plain = span(name="db.query", model="")
        plain["attributes"] = []
        report = traces_from_otlp(payload([span(), plain]))
        self.assertEqual(len(report["traces"]), 1)
        self.assertEqual(report["skipped_non_genai"], 1)
        kept = traces_from_otlp(payload([plain]), include_non_genai=True)
        self.assertEqual(kept["traces"][0].model, "db.query")

    def test_malformed_span_raises_with_position_or_is_counted(self):
        bad = span()
        del bad["endTimeUnixNano"]
        with self.assertRaisesRegex(ValueError, r"spans\[0\]"):
            traces_from_otlp(payload([bad]))
        report = traces_from_otlp(payload([span(), bad]), skip_malformed=True)
        self.assertEqual(len(report["traces"]), 1)
        self.assertEqual(report["skipped_malformed"], 1)

    def test_end_before_start_is_malformed(self):
        bad = span(duration_ms=-5)
        with self.assertRaisesRegex(ValueError, "before startTimeUnixNano"):
            traces_from_otlp(payload([bad]))

    def test_non_otlp_payload_rejected(self):
        with self.assertRaisesRegex(ValueError, "resourceSpans"):
            traces_from_otlp({"spans": []})

    def test_cost_attribute_and_summary_integration(self):
        s = span(extra_attrs=[
            {"key": "gen_ai.usage.cost_usd", "value": {"doubleValue": 0.012}},
            {"key": "gen_ai.prompt.name", "value": {"stringValue": "support"}},
            {"key": "gen_ai.prompt.version", "value": {"stringValue": "1.1.0"}},
        ])
        traces = traces_from_otlp(payload([s, span(status_code=2)]))["traces"]
        summary = summarize_traces(traces, group_by=("model", "prompt"))
        self.assertEqual(summary["n_traces"], 2)
        self.assertEqual(summary["overall"]["errors"], 1)
        self.assertEqual(summary["overall"]["cost_usd"]["priced_traces"], 1)
        self.assertIn("support@1.1.0", summary["groups"]["prompt"])

    def test_load_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traces.json"
            path.write_text(json.dumps(payload([span()])), encoding="utf-8")
            report = load_traces_otlp(path)
            self.assertEqual(len(report["traces"]), 1)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_traces_otlp(path)


if __name__ == "__main__":
    unittest.main()
