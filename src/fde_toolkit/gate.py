"""Deployment gate: one go or no-go verdict from existing signals.

Combines the three signal families this toolkit already produces:

- a readiness result from ``score_readiness`` (score and blockers),
- a trace summary from ``summarize_traces`` (error rate, p95 latency,
  and cost completeness),
- a RAG eval report from ``evaluate_rag_dataset`` (recall at k,
  faithfulness, and citation coverage).

Each dimension is checked against a caller-supplied threshold. The
gate fails closed: a missing or empty signal section, a missing field,
or a value that is not a usable number fails its checks with an
explicit reason instead of being skipped. A deployment decision made
on absent evidence should look absent, not green.

The gate only compares numbers it is given. It does not judge whether
the thresholds are right for a given customer, and a passing verdict
does not prove a deployment is safe. It proves the supplied signals
met the supplied thresholds, nothing more.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class GateThresholds:
    """Thresholds for ``evaluate_gate``. Defaults are starting points.

    Rates and scores are fractions between 0 and 1. ``max_blockers``
    is a count of required readiness items marked missing.
    ``min_cost_completeness`` is priced traces over all traces; the
    default of 1.0 means any unpriced trace fails, because unpriced
    traces are unknown cost, not free. ``recall_k`` selects which
    recall value is read from the RAG report. ``min_traces`` and
    ``min_rag_cases`` guard against verdicts on tiny samples; raise
    them to match the evidence bar for the deployment.
    """

    min_readiness_score: float = 0.85
    max_blockers: int = 0
    max_error_rate: float = 0.05
    max_p95_latency_ms: float = 5000.0
    min_cost_completeness: float = 1.0
    min_recall: float = 0.80
    recall_k: int = 5
    min_faithfulness: float = 0.80
    min_citation_coverage: float = 0.80
    min_traces: int = 1
    min_rag_cases: int = 1

    def __post_init__(self) -> None:
        for name in (
            "min_readiness_score",
            "max_error_rate",
            "min_cost_completeness",
            "min_recall",
            "min_faithfulness",
            "min_citation_coverage",
        ):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a number between 0 and 1")
        if not _is_number(self.max_p95_latency_ms) or self.max_p95_latency_ms < 0:
            raise ValueError("max_p95_latency_ms must be a non-negative number")
        for name in ("max_blockers", "recall_k", "min_traces", "min_rag_cases"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.recall_k == 0:
            raise ValueError("recall_k must be a positive integer")

    @classmethod
    def from_dict(cls, data: Mapping) -> "GateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown gate thresholds: {', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        return asdict(self)


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _number(value: object) -> float | None:
    return float(value) if _is_number(value) else None


def _check(
    name: str,
    observed: float | int | None,
    threshold: float | int,
    passed: bool,
    reason: str,
) -> dict:
    return {
        "name": name,
        "observed": observed,
        "threshold": threshold,
        "passed": passed,
        "reason": reason,
    }


def _at_least(name: str, observed: float | None, threshold: float,
              missing_reason: str) -> dict:
    if observed is None:
        return _check(name, None, threshold, False, missing_reason)
    passed = observed >= threshold
    reason = (
        f"{name} {observed:.4g} meets minimum {threshold:.4g}"
        if passed
        else f"{name} {observed:.4g} is below minimum {threshold:.4g}"
    )
    return _check(name, observed, threshold, passed, reason)


def _at_most(name: str, observed: float | None, threshold: float,
             missing_reason: str) -> dict:
    if observed is None:
        return _check(name, None, threshold, False, missing_reason)
    passed = observed <= threshold
    reason = (
        f"{name} {observed:.4g} is within maximum {threshold:.4g}"
        if passed
        else f"{name} {observed:.4g} exceeds maximum {threshold:.4g}"
    )
    return _check(name, observed, threshold, passed, reason)


def _section(value: Mapping | None) -> Mapping | None:
    """Return the section if it is a non-empty mapping, else None."""
    if isinstance(value, Mapping) and value:
        return value
    return None


def evaluate_gate(
    readiness: Mapping | None = None,
    traces: Mapping | None = None,
    rag: Mapping | None = None,
    thresholds: GateThresholds | Mapping | None = None,
) -> dict:
    """Combine readiness, trace, and RAG signals into one verdict.

    ``readiness`` is a ``score_readiness`` result, ``traces`` is a
    ``summarize_traces`` result, and ``rag`` is an
    ``evaluate_rag_dataset`` result. Flat aliases are also accepted
    for the trace and RAG metrics (for example ``error_rate`` at the
    top level, or ``faithfulness`` for ``mean_faithfulness_score``),
    so a hand-written config file does not need the full nested
    shape. ``thresholds`` is a ``GateThresholds`` or a mapping of
    threshold overrides.

    Returns a report with ``verdict`` (``pass`` or ``fail``),
    ``passed``, per-check ``checks`` (name, observed, threshold,
    passed, reason), the failing ``reasons``, and the effective
    ``thresholds``. Every check is always reported. Missing or empty
    sections fail closed: their checks report ``observed`` as None
    with a reason naming the missing signal.
    """
    if thresholds is None:
        limits = GateThresholds()
    elif isinstance(thresholds, GateThresholds):
        limits = thresholds
    else:
        limits = GateThresholds.from_dict(thresholds)

    checks: list[dict] = []

    # Readiness: weighted score plus required-item blockers.
    ready = _section(readiness)
    if ready is None:
        missing = "readiness signal missing or empty; failing closed"
        checks.append(_at_least(
            "readiness_score", None, limits.min_readiness_score, missing))
        checks.append(_at_most(
            "readiness_blockers", None, limits.max_blockers, missing))
    else:
        checks.append(_at_least(
            "readiness_score",
            _number(ready.get("score")),
            limits.min_readiness_score,
            "readiness result has no usable 'score'; failing closed",
        ))
        blockers = ready.get("blockers")
        if isinstance(blockers, (list, tuple)):
            checks.append(_at_most(
                "readiness_blockers", len(blockers), limits.max_blockers,
                "readiness result has no 'blockers' list; failing closed",
            ))
        else:
            checks.append(_at_most(
                "readiness_blockers", None, limits.max_blockers,
                "readiness result has no 'blockers' list; failing closed",
            ))

    # Traces: error rate, p95 latency, cost completeness, sample size.
    trace_section = _section(traces)
    overall = None
    if trace_section is not None:
        nested = trace_section.get("overall")
        overall = nested if isinstance(nested, Mapping) and nested else trace_section
    if overall is None:
        missing = "trace summary missing or empty; failing closed"
        checks.append(_at_most(
            "trace_error_rate", None, limits.max_error_rate, missing))
        checks.append(_at_most(
            "trace_p95_latency_ms", None, limits.max_p95_latency_ms, missing))
        checks.append(_at_least(
            "trace_cost_completeness", None,
            limits.min_cost_completeness, missing))
    else:
        n_traces = _number(
            trace_section.get("n_traces", overall.get("n")))
        if n_traces is None or n_traces < limits.min_traces:
            if n_traces is None:
                empty = ("trace summary has no usable trace count; "
                         "failing closed")
            else:
                empty = (
                    f"trace summary covers {n_traces:.4g} traces, below "
                    f"the minimum {limits.min_traces}; failing closed"
                )
            checks.append(_at_most(
                "trace_error_rate", None, limits.max_error_rate, empty))
            checks.append(_at_most(
                "trace_p95_latency_ms", None,
                limits.max_p95_latency_ms, empty))
            checks.append(_at_least(
                "trace_cost_completeness", None,
                limits.min_cost_completeness, empty))
        else:
            checks.append(_at_most(
                "trace_error_rate",
                _number(overall.get("error_rate")),
                limits.max_error_rate,
                "trace summary has no usable 'error_rate'; failing closed",
            ))
            latency = overall.get("latency_ms")
            p95 = None
            if isinstance(latency, Mapping):
                p95 = _number(latency.get("p95"))
            if p95 is None:
                p95 = _number(overall.get("p95_latency_ms"))
            checks.append(_at_most(
                "trace_p95_latency_ms", p95, limits.max_p95_latency_ms,
                "trace summary has no usable p95 latency; failing closed",
            ))
            checks.append(_at_least(
                "trace_cost_completeness",
                _cost_completeness(overall),
                limits.min_cost_completeness,
                "trace summary has no usable priced/unpriced counts; "
                "failing closed",
            ))

    # RAG: recall at k, faithfulness, citation coverage, sample size.
    rag_section = _section(rag)
    recall_name = f"rag_recall_at_{limits.recall_k}"
    if rag_section is None:
        missing = "RAG eval signal missing or empty; failing closed"
        checks.append(_at_least(recall_name, None, limits.min_recall, missing))
        checks.append(_at_least(
            "rag_faithfulness", None, limits.min_faithfulness, missing))
        checks.append(_at_least(
            "rag_citation_coverage", None,
            limits.min_citation_coverage, missing))
    else:
        n_cases = _number(rag_section.get("n_cases"))
        if n_cases is None or n_cases < limits.min_rag_cases:
            if n_cases is None:
                empty = ("RAG eval report has no usable 'n_cases'; "
                         "failing closed")
            else:
                empty = (
                    f"RAG eval covers {n_cases:.4g} cases, below the "
                    f"minimum {limits.min_rag_cases}; failing closed"
                )
            checks.append(_at_least(
                recall_name, None, limits.min_recall, empty))
            checks.append(_at_least(
                "rag_faithfulness", None, limits.min_faithfulness, empty))
            checks.append(_at_least(
                "rag_citation_coverage", None,
                limits.min_citation_coverage, empty))
        else:
            checks.append(_at_least(
                recall_name,
                _recall(rag_section, limits.recall_k),
                limits.min_recall,
                f"RAG eval report has no usable recall@{limits.recall_k}; "
                "failing closed",
            ))
            faithfulness = _number(rag_section.get("mean_faithfulness_score"))
            if faithfulness is None:
                faithfulness = _number(rag_section.get("faithfulness"))
            checks.append(_at_least(
                "rag_faithfulness", faithfulness, limits.min_faithfulness,
                "RAG eval report has no usable faithfulness score; "
                "failing closed",
            ))
            coverage = _number(rag_section.get("mean_citation_coverage"))
            if coverage is None:
                coverage = _number(rag_section.get("citation_coverage"))
            checks.append(_at_least(
                "rag_citation_coverage", coverage,
                limits.min_citation_coverage,
                "RAG eval report has no usable citation coverage; "
                "failing closed",
            ))

    passed = all(check["passed"] for check in checks)
    return {
        "verdict": "pass" if passed else "fail",
        "passed": passed,
        "checks": checks,
        "reasons": [c["reason"] for c in checks if not c["passed"]],
        "thresholds": limits.to_dict(),
    }


def _cost_completeness(overall: Mapping) -> float | None:
    """Priced traces over all traces, or None when counts are absent."""
    direct = _number(overall.get("cost_completeness"))
    if direct is not None:
        return direct
    cost = overall.get("cost_usd")
    if not isinstance(cost, Mapping):
        return None
    priced = _number(cost.get("priced_traces"))
    unpriced = _number(cost.get("unpriced_traces"))
    if priced is None or unpriced is None or priced < 0 or unpriced < 0:
        return None
    total = priced + unpriced
    if total == 0:
        return None
    return priced / total


def _recall(rag: Mapping, k: int) -> float | None:
    """Recall at k from a nested or flat RAG report, or None."""
    retrieval = rag.get("retrieval")
    for source in (retrieval, rag):
        if not isinstance(source, Mapping):
            continue
        by_k = source.get("recall_at_k")
        if isinstance(by_k, Mapping):
            value = _number(by_k.get(str(k), by_k.get(k)))
            if value is not None:
                return value
    return _number(rag.get("recall"))


def format_gate(report: Mapping) -> str:
    """Plain text rendering of a gate report, for terminals and CI logs."""
    lines = [f"deployment gate: {report['verdict']}"]
    for check in report["checks"]:
        mark = "ok  " if check["passed"] else "FAIL"
        observed = check["observed"]
        rendered = "missing" if observed is None else f"{observed:.4g}"
        lines.append(
            f"  [{mark}] {check['name']}: observed {rendered}, "
            f"threshold {check['threshold']:.4g}"
        )
    if report["reasons"]:
        lines.append("reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)
