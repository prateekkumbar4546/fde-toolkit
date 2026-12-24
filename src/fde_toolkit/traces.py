"""LLM observability trace summarizer.

Reads trace records (dicts or JSON lines) and summarises latency, cost,
tokens, and errors overall and grouped by model, prompt name, prompt
version, or operation. No vendor SDK is required: any system that can
emit one JSON object per call can feed this.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

GROUP_KEYS = ("model", "prompt_name", "prompt_version", "operation", "status")


@dataclass
class Trace:
    trace_id: str
    model: str
    latency_ms: float
    prompt_name: str = ""
    prompt_version: str = ""
    operation: str = "completion"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    status: str = "ok"
    error_type: str = ""
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.latency_ms < 0:
            raise ValueError("latency_ms must not be negative")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must not be negative")
        if self.cost_usd is not None and self.cost_usd < 0:
            raise ValueError("cost_usd must not be negative")
        self.status = self.status.lower()

    @property
    def is_error(self) -> bool:
        return self.status not in ("ok", "success", "succeeded")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def prompt_label(self) -> str:
        if self.prompt_name and self.prompt_version:
            return f"{self.prompt_name}@{self.prompt_version}"
        return self.prompt_name or "(none)"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "Trace":
        allowed = {
            "trace_id", "model", "latency_ms", "prompt_name", "prompt_version",
            "operation", "input_tokens", "output_tokens", "cost_usd",
            "status", "error_type", "timestamp", "metadata",
        }
        values = {k: v for k, v in data.items() if k in allowed}
        if "trace_id" not in values:
            values["trace_id"] = str(data.get("id", ""))
        if "model" not in values:
            raise ValueError("trace record is missing 'model'")
        if "latency_ms" not in values:
            # Accept seconds under a common alias, converted once here.
            if "latency_s" in data:
                values["latency_ms"] = float(data["latency_s"]) * 1000.0
            else:
                raise ValueError("trace record is missing 'latency_ms'")
        if values.get("error_type") and "status" not in values:
            values["status"] = "error"
        return cls(**values)


def estimate_cost(
    trace: Trace,
    pricing: Mapping[str, Mapping[str, float]],
) -> float | None:
    """Cost from a price table: USD per 1M input and output tokens.

    Example pricing: ``{"model-a": {"input_per_1m": 3.0, "output_per_1m": 15.0}}``.
    Returns None when the model is not in the table, rather than guessing.
    An explicit ``cost_usd`` on the trace always wins.
    """
    if trace.cost_usd is not None:
        return trace.cost_usd
    prices = pricing.get(trace.model)
    if not prices:
        return None
    return (
        trace.input_tokens * float(prices.get("input_per_1m", 0.0)) / 1_000_000
        + trace.output_tokens * float(prices.get("output_per_1m", 0.0)) / 1_000_000
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. ``pct`` is between 0 and 100."""
    if not 0 <= pct <= 100:
        raise ValueError("pct must be between 0 and 100")
    if not values:
        return 0.0
    ordered = sorted(values)
    if pct == 0:
        return ordered[0]
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[min(rank, len(ordered)) - 1]


def _summarise_group(
    traces: Sequence[Trace],
    pricing: Mapping[str, Mapping[str, float]] | None,
) -> dict:
    latencies = [t.latency_ms for t in traces]
    errors = [t for t in traces if t.is_error]
    costs: list[float] = []
    unpriced = 0
    for trace in traces:
        cost = estimate_cost(trace, pricing or {})
        if cost is None:
            unpriced += 1
        else:
            costs.append(cost)
    error_types: dict[str, int] = {}
    for trace in errors:
        key = trace.error_type or trace.status
        error_types[key] = error_types.get(key, 0) + 1
    n = len(traces)
    return {
        "n": n,
        "errors": len(errors),
        "error_rate": len(errors) / n if n else 0.0,
        "error_types": dict(sorted(error_types.items())),
        "latency_ms": {
            "mean": sum(latencies) / n if n else 0.0,
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else 0.0,
        },
        "input_tokens": sum(t.input_tokens for t in traces),
        "output_tokens": sum(t.output_tokens for t in traces),
        "total_tokens": sum(t.total_tokens for t in traces),
        "mean_total_tokens": (
            sum(t.total_tokens for t in traces) / n if n else 0.0
        ),
        "cost_usd": {
            "total": round(sum(costs), 10),
            "mean": round(sum(costs) / len(costs), 10) if costs else 0.0,
            "priced_traces": len(costs),
            "unpriced_traces": unpriced,
        },
    }


def summarize_traces(
    traces: Sequence[Trace],
    group_by: str | Sequence[str] = ("model", "prompt_version"),
    pricing: Mapping[str, Mapping[str, float]] | None = None,
) -> dict:
    """Summarise traces overall and by each requested grouping.

    ``group_by`` accepts keys from GROUP_KEYS plus ``prompt`` for the
    combined ``name@version`` label. Unpriced traces are counted, never
    silently treated as free.
    """
    if isinstance(group_by, str):
        group_by = (group_by,)
    valid = set(GROUP_KEYS) | {"prompt"}
    unknown = [key for key in group_by if key not in valid]
    if unknown:
        raise ValueError(
            f"unknown group_by keys {unknown}; valid keys are {sorted(valid)}"
        )
    groups: dict[str, dict] = {}
    for key in group_by:
        buckets: dict[str, list[Trace]] = {}
        for trace in traces:
            label = trace.prompt_label if key == "prompt" else str(getattr(trace, key) or "(none)")
            buckets.setdefault(label, []).append(trace)
        groups[key] = {
            label: _summarise_group(bucket, pricing)
            for label, bucket in sorted(buckets.items())
        }
    return {
        "n_traces": len(traces),
        "overall": _summarise_group(list(traces), pricing),
        "groups": groups,
    }


def load_traces_jsonl(path: str | Path) -> list[Trace]:
    """Load traces from a JSON lines file, one object per line."""
    traces = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            traces.append(Trace.from_dict(json.loads(line)))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return traces


def traces_from_dicts(records: Iterable[Mapping]) -> list[Trace]:
    return [Trace.from_dict(record) for record in records]


def format_summary(summary: Mapping) -> str:
    """Plain text rendering of a summary, for terminals and tickets."""
    overall = summary["overall"]
    lines = [
        f"traces: {summary['n_traces']}",
        (
            f"errors: {overall['errors']} "
            f"({overall['error_rate']:.1%})"
        ),
        (
            "latency_ms: mean={mean:.0f} p50={p50:.0f} "
            "p95={p95:.0f} p99={p99:.0f} max={max:.0f}"
        ).format(**overall["latency_ms"]),
        (
            f"tokens: in={overall['input_tokens']} "
            f"out={overall['output_tokens']} total={overall['total_tokens']}"
        ),
        (
            f"cost_usd: total={overall['cost_usd']['total']:.4f} "
            f"mean={overall['cost_usd']['mean']:.6f} "
            f"unpriced={overall['cost_usd']['unpriced_traces']}"
        ),
    ]
    for key, groups in summary["groups"].items():
        lines.append(f"by {key}:")
        for label, stats in groups.items():
            lines.append(
                f"  {label}: n={stats['n']} "
                f"error_rate={stats['error_rate']:.1%} "
                f"p95_ms={stats['latency_ms']['p95']:.0f} "
                f"cost_usd={stats['cost_usd']['total']:.4f}"
            )
    return "\n".join(lines)
