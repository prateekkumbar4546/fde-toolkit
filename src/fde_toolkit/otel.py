"""OpenTelemetry trace adapter.

Converts OTLP JSON exports (the ``resourceSpans`` shape produced by the
OpenTelemetry collector file exporter and most SDK JSON exporters) into
:class:`~fde_toolkit.traces.Trace` records, so existing GenAI
instrumentation can feed the trace summarizer without a vendor SDK.

GenAI semantic convention attributes are read when present:
``gen_ai.request.model`` / ``gen_ai.response.model``,
``gen_ai.operation.name``, ``gen_ai.usage.input_tokens`` /
``gen_ai.usage.output_tokens`` (the older ``gen_ai.usage.prompt_tokens``
and ``gen_ai.usage.completion_tokens`` spellings are accepted too).
Spans without a model attribute are skipped by default, because a trace
summary grouped by model cannot use them; pass ``include_non_genai=True``
to keep them under the span name. Malformed spans raise with their
position in the payload instead of being silently dropped, unless
``skip_malformed=True`` is set, in which case they are counted in the
returned report.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .traces import Trace

_MODEL_KEYS = ("gen_ai.response.model", "gen_ai.request.model", "llm.model_name")
_INPUT_TOKEN_KEYS = ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")
_OUTPUT_TOKEN_KEYS = ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens")


def _attr_value(value: Mapping) -> object:
    """Unwrap one OTLP AnyValue object to a plain Python value."""
    if "stringValue" in value:
        return value["stringValue"]
    if "intValue" in value:
        # OTLP JSON encodes 64-bit ints as strings.
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "arrayValue" in value:
        return [_attr_value(v) for v in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return _attributes(value["kvlistValue"].get("values", []))
    return None


def _attributes(items) -> dict:
    attrs = {}
    for item in items or []:
        key = item.get("key")
        if key:
            attrs[key] = _attr_value(item.get("value", {}))
    return attrs


def _first(attrs: Mapping, keys) -> object:
    for key in keys:
        if attrs.get(key) not in (None, ""):
            return attrs[key]
    return None


def _nanos(span: Mapping, key: str) -> int:
    raw = span.get(key)
    if raw is None:
        raise ValueError(f"span is missing {key}")
    return int(raw)


def _iso_from_nanos(nanos: int) -> str:
    return datetime.fromtimestamp(nanos / 1e9, tz=timezone.utc).isoformat()


def _span_to_trace(span: Mapping, resource_attrs: Mapping) -> Trace | None:
    attrs = _attributes(span.get("attributes"))
    model = _first(attrs, _MODEL_KEYS)
    start = _nanos(span, "startTimeUnixNano")
    end = _nanos(span, "endTimeUnixNano")
    if end < start:
        raise ValueError("span endTimeUnixNano is before startTimeUnixNano")

    status_code = (span.get("status") or {}).get("code")
    # OTLP status codes: 0 unset, 1 ok, 2 error (string forms also appear).
    is_error = status_code in (2, "2", "STATUS_CODE_ERROR")
    error_type = str(attrs.get("error.type") or "")
    if not error_type:
        for event in span.get("events") or []:
            if event.get("name") == "exception":
                event_attrs = _attributes(event.get("attributes"))
                error_type = str(event_attrs.get("exception.type") or "")
                if error_type:
                    is_error = True
                break

    metadata = {
        "span_id": span.get("spanId", ""),
        "parent_span_id": span.get("parentSpanId", ""),
        "span_name": span.get("name", ""),
    }
    if resource_attrs.get("service.name"):
        metadata["service_name"] = resource_attrs["service.name"]
    for key, val in attrs.items():
        if key not in _MODEL_KEYS and val is not None:
            metadata[key] = val

    return Trace(
        trace_id=str(span.get("traceId") or ""),
        model=str(model) if model else "",
        latency_ms=(end - start) / 1e6,
        prompt_name=str(attrs.get("gen_ai.prompt.name") or ""),
        prompt_version=str(attrs.get("gen_ai.prompt.version") or ""),
        operation=str(attrs.get("gen_ai.operation.name") or span.get("name") or "completion"),
        input_tokens=int(_first(attrs, _INPUT_TOKEN_KEYS) or 0),
        output_tokens=int(_first(attrs, _OUTPUT_TOKEN_KEYS) or 0),
        cost_usd=(
            float(attrs["gen_ai.usage.cost_usd"])
            if attrs.get("gen_ai.usage.cost_usd") is not None
            else None
        ),
        status="error" if is_error else "ok",
        error_type=error_type,
        timestamp=_iso_from_nanos(start),
        metadata=metadata,
    )


def traces_from_otlp(
    payload: Mapping,
    *,
    include_non_genai: bool = False,
    skip_malformed: bool = False,
) -> dict:
    """Convert an OTLP JSON payload to traces plus a conversion report.

    Returns ``{"traces": [...], "skipped_non_genai": int,
    "skipped_malformed": int}``. A span counts as GenAI when it carries a
    model attribute; other spans are skipped unless ``include_non_genai``
    keeps them with the span name as the model label.
    """
    if not isinstance(payload, Mapping) or "resourceSpans" not in payload:
        raise ValueError("payload is not OTLP JSON: missing 'resourceSpans'")
    traces: list[Trace] = []
    skipped_non_genai = 0
    skipped_malformed = 0
    for r_index, resource_span in enumerate(payload.get("resourceSpans") or []):
        resource_attrs = _attributes(
            (resource_span.get("resource") or {}).get("attributes")
        )
        for s_index, scope_span in enumerate(resource_span.get("scopeSpans") or []):
            for span_index, span in enumerate(scope_span.get("spans") or []):
                where = f"resourceSpans[{r_index}].scopeSpans[{s_index}].spans[{span_index}]"
                try:
                    trace = _span_to_trace(span, resource_attrs)
                except (ValueError, TypeError, KeyError) as exc:
                    if skip_malformed:
                        skipped_malformed += 1
                        continue
                    raise ValueError(f"{where}: {exc}") from exc
                if not trace.model:
                    if not include_non_genai:
                        skipped_non_genai += 1
                        continue
                    trace.model = trace.metadata.get("span_name") or "(unnamed span)"
                traces.append(trace)
    return {
        "traces": traces,
        "skipped_non_genai": skipped_non_genai,
        "skipped_malformed": skipped_malformed,
    }


def load_traces_otlp(path: str | Path, **kwargs) -> dict:
    """Load an OTLP JSON file. Keyword arguments match traces_from_otlp."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    return traces_from_otlp(payload, **kwargs)
