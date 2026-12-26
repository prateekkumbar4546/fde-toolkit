"""Canary rollout decision: promote, hold, or roll back.

The deployment gate answers "may this go live at all". This module
answers the next question, once a canary slice is serving real
traffic: given the baseline signals and the canary signals, should
the rollout be promoted to full traffic, held where it is, or rolled
back?

Inputs are the shapes this toolkit already produces, once per side:

- a trace summary from ``summarize_traces`` (error rate, p95
  latency, mean cost per trace, trace count), and
- a RAG eval report from ``evaluate_rag_dataset`` (recall at k,
  mean faithfulness, case count).

Each guardrail compares canary against baseline. Error rate,
faithfulness, and recall are compared as absolute deltas (fractions,
so 0.01 is one percentage point). Latency and cost are compared as
relative deltas, (canary - baseline) / baseline, because an absolute
millisecond or dollar budget rarely transfers between deployments.

Every guardrail has two thresholds. Crossing the first holds the
rollout: something moved the wrong way, gather more evidence or fix
it before promoting. Crossing the second rolls back: the regression
is large enough that keeping the canary serving is the risky option.

The decision fails closed to hold. A missing section, a missing or
unusable field, an out of range value, unpriced traces behind a cost
mean, or a sample below the configured minimum all hold the rollout
with an explicit reason. Missing evidence never promotes, and it
never rolls back either: a rollback verdict only comes from a
guardrail measured on an adequate sample, so a handful of unlucky
traces cannot trigger one. Sample size checks are reported as their
own guardrails, and a delta guardrail whose sample is undersized
reports hold instead of a delta verdict.

This is a heuristic comparison of summary numbers, not a statistical
test. It does not model variance, traffic mix shift, seasonality, or
whether the two windows are comparable at all. A promote verdict
proves only that the supplied canary summaries stayed within the
supplied deltas of the supplied baseline summaries.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class CanaryThresholds:
    """Thresholds for ``evaluate_canary``. Defaults are starting points.

    ``max_*`` fields are the hold thresholds and ``rollback_*`` fields
    the rollback thresholds; a rollback threshold must be at least its
    hold counterpart. Error rate delta, faithfulness drop, and recall
    drop are absolute fractions. Latency and cost deltas are relative
    fractions of the baseline (0.20 means 20 percent worse). The
    ``min_*`` fields are the smallest samples a verdict may rest on,
    per side; raise them to match the traffic and the stakes.
    ``recall_k`` selects which recall value is read from the RAG
    reports.
    """

    max_error_rate_delta: float = 0.01
    rollback_error_rate_delta: float = 0.03
    max_p95_latency_delta_ratio: float = 0.20
    rollback_p95_latency_delta_ratio: float = 0.50
    max_cost_delta_ratio: float = 0.20
    rollback_cost_delta_ratio: float = 0.50
    max_faithfulness_drop: float = 0.03
    rollback_faithfulness_drop: float = 0.08
    max_recall_drop: float = 0.03
    rollback_recall_drop: float = 0.08
    recall_k: int = 5
    min_baseline_traces: int = 100
    min_canary_traces: int = 100
    min_baseline_rag_cases: int = 20
    min_canary_rag_cases: int = 20

    def __post_init__(self) -> None:
        pairs = (
            ("max_error_rate_delta", "rollback_error_rate_delta"),
            ("max_p95_latency_delta_ratio",
             "rollback_p95_latency_delta_ratio"),
            ("max_cost_delta_ratio", "rollback_cost_delta_ratio"),
            ("max_faithfulness_drop", "rollback_faithfulness_drop"),
            ("max_recall_drop", "rollback_recall_drop"),
        )
        for hold_name, rollback_name in pairs:
            for name in (hold_name, rollback_name):
                value = getattr(self, name)
                if not _is_number(value) or value < 0:
                    raise ValueError(
                        f"{name} must be a non-negative number")
            if getattr(self, rollback_name) < getattr(self, hold_name):
                raise ValueError(
                    f"{rollback_name} must be at least {hold_name}")
        for name in ("recall_k", "min_baseline_traces",
                     "min_canary_traces", "min_baseline_rag_cases",
                     "min_canary_rag_cases"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) \
                    or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.recall_k == 0:
            raise ValueError("recall_k must be a positive integer")

    @classmethod
    def from_dict(cls, data: Mapping) -> "CanaryThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown canary thresholds: {', '.join(unknown)}")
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


def _section(value: Mapping | None) -> Mapping | None:
    """Return the section if it is a non-empty mapping, else None."""
    if isinstance(value, Mapping) and value:
        return value
    return None


def _side(signals: Mapping | None) -> dict:
    """Normalise one side: {"traces": ..., "rag": ...} or flat aliases."""
    section = _section(signals)
    if section is None:
        return {"traces": None, "rag": None}
    return {
        "traces": section.get("traces", section.get("trace_summary")),
        "rag": section.get("rag", section.get("rag_eval")),
    }


def _trace_overall(traces: Mapping | None) -> Mapping | None:
    section = _section(traces)
    if section is None:
        return None
    nested = section.get("overall")
    return nested if isinstance(nested, Mapping) and nested else section


def _trace_count(traces: Mapping | None) -> float | None:
    section = _section(traces)
    if section is None:
        return None
    overall = _trace_overall(traces)
    count = _number(section.get("n_traces"))
    if count is None and overall is not None:
        count = _number(overall.get("n"))
    if count is None or count < 0:
        return None
    return count


def _rag_count(rag: Mapping | None) -> float | None:
    section = _section(rag)
    if section is None:
        return None
    count = _number(section.get("n_cases"))
    if count is None or count < 0:
        return None
    return count


def _fraction(value: float | None) -> float | None:
    """A rate or score, or None when absent or outside 0 to 1."""
    if value is None or not 0.0 <= value <= 1.0:
        return None
    return value


def _error_rate(traces: Mapping | None) -> float | None:
    overall = _trace_overall(traces)
    if overall is None:
        return None
    return _fraction(_number(overall.get("error_rate")))


def _p95_latency(traces: Mapping | None) -> float | None:
    overall = _trace_overall(traces)
    if overall is None:
        return None
    latency = overall.get("latency_ms")
    p95 = None
    if isinstance(latency, Mapping):
        p95 = _number(latency.get("p95"))
    if p95 is None:
        p95 = _number(overall.get("p95_latency_ms"))
    if p95 is None or p95 < 0:
        return None
    return p95


def _mean_cost(traces: Mapping | None) -> tuple[float | None, str | None]:
    """Mean cost per trace, plus why it is unusable when it is.

    A cost mean computed over priced traces only understates cost
    when some traces are unpriced, so unpriced traces make the cost
    evidence unusable rather than merely incomplete. A hand-written
    flat mean with no priced counts is accepted as supplied.
    """
    overall = _trace_overall(traces)
    if overall is None:
        return None, "missing"
    cost = overall.get("cost_usd")
    if isinstance(cost, Mapping):
        unpriced = _number(cost.get("unpriced_traces"))
        if unpriced is not None and unpriced > 0:
            return None, "unpriced"
        mean = _number(cost.get("mean"))
        if mean is not None:
            return (mean, None) if mean >= 0 else (None, "missing")
    for key in ("mean_cost_usd", "cost_mean_usd", "mean_cost"):
        mean = _number(overall.get(key))
        if mean is not None:
            return (mean, None) if mean >= 0 else (None, "missing")
    return None, "missing"


def _recall(rag: Mapping | None, k: int) -> float | None:
    section = _section(rag)
    if section is None:
        return None
    retrieval = section.get("retrieval")
    for source in (retrieval, section):
        if not isinstance(source, Mapping):
            continue
        by_k = source.get("recall_at_k")
        if isinstance(by_k, Mapping):
            value = _fraction(_number(by_k.get(str(k), by_k.get(k))))
            if value is not None:
                return value
    return _fraction(_number(section.get("recall")))


def _faithfulness(rag: Mapping | None) -> float | None:
    section = _section(rag)
    if section is None:
        return None
    value = _fraction(_number(section.get("mean_faithfulness_score")))
    if value is None:
        value = _fraction(_number(section.get("faithfulness")))
    return value


def _check(name, status, baseline, canary, delta, threshold,
           rollback_threshold, reason) -> dict:
    return {
        "name": name,
        "status": status,
        "baseline": baseline,
        "canary": canary,
        "delta": delta,
        "threshold": threshold,
        "rollback_threshold": rollback_threshold,
        "reason": reason,
    }


def _sample_check(name: str, observed: float | None, minimum: int,
                  label: str) -> dict:
    # The observed count sits in the field for its own side, so a
    # baseline count never reads as a canary count.
    baseline = observed if name.startswith("baseline") else None
    canary = observed if name.startswith("canary") else None
    if observed is None:
        return _check(
            name, "missing", baseline, canary, None, minimum, None,
            f"{label} sample size missing or unusable; holding")
    if observed < minimum:
        return _check(
            name, "insufficient", baseline, canary, None, minimum, None,
            f"{label} covers {observed:.4g} samples, below the "
            f"minimum {minimum}; holding")
    return _check(
        name, "pass", baseline, canary, None, minimum, None,
        f"{label} covers {observed:.4g} samples, at least the "
        f"minimum {minimum}")


def _delta_check(name, baseline, canary, delta, hold_threshold,
                 rollback_threshold, blocked_reason, describe) -> dict:
    """One guardrail. ``delta`` is signed so positive means worse."""
    if blocked_reason is not None:
        return _check(name, "hold", baseline, canary, None,
                      hold_threshold, rollback_threshold,
                      f"{name}: {blocked_reason}")
    if delta > rollback_threshold:
        status = "rollback"
    elif delta > hold_threshold:
        status = "hold"
    else:
        status = "pass"
    return _check(name, status, baseline, canary, delta,
                  hold_threshold, rollback_threshold,
                  describe(baseline, canary, delta, status))


def evaluate_canary(
    baseline: Mapping | None = None,
    canary: Mapping | None = None,
    thresholds: CanaryThresholds | Mapping | None = None,
) -> dict:
    """Compare baseline and canary signals into one rollout verdict.

    ``baseline`` and ``canary`` are mappings with ``traces`` (a
    ``summarize_traces`` result) and ``rag`` (an
    ``evaluate_rag_dataset`` result) sections; ``trace_summary`` and
    ``rag_eval`` are accepted as aliases, as are the flat metric
    aliases the deployment gate accepts. ``thresholds`` is a
    ``CanaryThresholds`` or a mapping of threshold overrides.

    Returns a report with ``verdict`` (``promote``, ``hold``, or
    ``rollback``), per-guardrail ``checks`` (name, status, baseline,
    canary, delta, threshold, rollback_threshold, reason), the
    non-passing ``reasons``, and the effective ``thresholds``. Every
    guardrail is always reported. Missing or undersized evidence
    fails closed to hold; rollback requires a guardrail breach
    measured on an adequate sample.
    """
    if thresholds is None:
        limits = CanaryThresholds()
    elif isinstance(thresholds, CanaryThresholds):
        limits = thresholds
    else:
        limits = CanaryThresholds.from_dict(thresholds)

    base = _side(baseline)
    can = _side(canary)

    counts = {
        "baseline_traces": _trace_count(base["traces"]),
        "canary_traces": _trace_count(can["traces"]),
        "baseline_rag_cases": _rag_count(base["rag"]),
        "canary_rag_cases": _rag_count(can["rag"]),
    }
    minimums = {
        "baseline_traces": limits.min_baseline_traces,
        "canary_traces": limits.min_canary_traces,
        "baseline_rag_cases": limits.min_baseline_rag_cases,
        "canary_rag_cases": limits.min_canary_rag_cases,
    }
    labels = {
        "baseline_traces": "baseline traces",
        "canary_traces": "canary traces",
        "baseline_rag_cases": "baseline RAG eval",
        "canary_rag_cases": "canary RAG eval",
    }
    checks = [
        _sample_check(name, counts[name], minimums[name], labels[name])
        for name in ("baseline_traces", "canary_traces",
                     "baseline_rag_cases", "canary_rag_cases")
    ]

    def sample_blocked(*names: str) -> str | None:
        for name in names:
            if counts[name] is None:
                return (f"{labels[name]} sample size missing or "
                        "unusable; holding instead of judging a delta")
            if counts[name] < minimums[name]:
                return (f"{labels[name]} covers {counts[name]:.4g} "
                        f"samples, below the minimum "
                        f"{minimums[name]}; holding instead of judging "
                        "a delta on an undersized sample")
        return None

    trace_block = sample_blocked("baseline_traces", "canary_traces")
    rag_block = sample_blocked("baseline_rag_cases", "canary_rag_cases")

    # Error rate: absolute delta, positive means the canary errors more.
    base_err, can_err = _error_rate(base["traces"]), _error_rate(can["traces"])
    blocked = trace_block
    if blocked is None and (base_err is None or can_err is None):
        side = "baseline" if base_err is None else "canary"
        blocked = (f"{side} trace summary has no usable error rate; "
                   "holding")
    checks.append(_delta_check(
        "error_rate_delta", base_err, can_err,
        None if base_err is None or can_err is None else can_err - base_err,
        limits.max_error_rate_delta, limits.rollback_error_rate_delta,
        blocked,
        lambda b, c, d, s: (
            f"error rate {b:.4g} baseline to {c:.4g} canary, delta "
            f"{d:+.4g}; " + {
                "pass": f"within hold threshold "
                        f"{limits.max_error_rate_delta:.4g}",
                "hold": f"above hold threshold "
                        f"{limits.max_error_rate_delta:.4g}",
                "rollback": f"above rollback threshold "
                            f"{limits.rollback_error_rate_delta:.4g}",
            }[s]),
    ))

    # Latency p95: relative delta against the baseline p95.
    base_p95 = _p95_latency(base["traces"])
    can_p95 = _p95_latency(can["traces"])
    blocked = trace_block
    if blocked is None and (base_p95 is None or can_p95 is None):
        side = "baseline" if base_p95 is None else "canary"
        blocked = (f"{side} trace summary has no usable p95 latency; "
                   "holding")
    if blocked is None and base_p95 == 0:
        blocked = ("baseline p95 latency is zero, so a relative delta "
                   "cannot be formed; holding")
    checks.append(_delta_check(
        "p95_latency_delta_ratio", base_p95, can_p95,
        None if not base_p95 or can_p95 is None
        else (can_p95 - base_p95) / base_p95,
        limits.max_p95_latency_delta_ratio,
        limits.rollback_p95_latency_delta_ratio,
        blocked,
        lambda b, c, d, s: (
            f"p95 latency {b:.4g} ms baseline to {c:.4g} ms canary, "
            f"relative delta {d:+.4g}; " + {
                "pass": f"within hold threshold "
                        f"{limits.max_p95_latency_delta_ratio:.4g}",
                "hold": f"above hold threshold "
                        f"{limits.max_p95_latency_delta_ratio:.4g}",
                "rollback": f"above rollback threshold "
                            f"{limits.rollback_p95_latency_delta_ratio:.4g}",
            }[s]),
    ))

    # Mean cost per trace: relative delta, unpriced traces block it.
    base_cost, base_cost_why = _mean_cost(base["traces"])
    can_cost, can_cost_why = _mean_cost(can["traces"])
    blocked = trace_block
    if blocked is None and (base_cost is None or can_cost is None):
        if base_cost is None:
            side, why = "baseline", base_cost_why
        else:
            side, why = "canary", can_cost_why
        if why == "unpriced":
            blocked = (f"{side} trace summary has unpriced traces, so "
                       "its mean cost understates the true cost; "
                       "holding")
        else:
            blocked = (f"{side} trace summary has no usable mean "
                       "cost; holding")
    if blocked is None and base_cost == 0:
        blocked = ("baseline mean cost is zero, so a relative delta "
                   "cannot be formed; holding")
    checks.append(_delta_check(
        "cost_delta_ratio", base_cost, can_cost,
        None if not base_cost or can_cost is None
        else (can_cost - base_cost) / base_cost,
        limits.max_cost_delta_ratio, limits.rollback_cost_delta_ratio,
        blocked,
        lambda b, c, d, s: (
            f"mean cost {b:.4g} USD baseline to {c:.4g} USD canary, "
            f"relative delta {d:+.4g}; " + {
                "pass": f"within hold threshold "
                        f"{limits.max_cost_delta_ratio:.4g}",
                "hold": f"above hold threshold "
                        f"{limits.max_cost_delta_ratio:.4g}",
                "rollback": f"above rollback threshold "
                            f"{limits.rollback_cost_delta_ratio:.4g}",
            }[s]),
    ))

    # Faithfulness and recall: absolute drop, positive means worse.
    for name, base_value, can_value, hold_t, rollback_t, missing in (
        ("faithfulness_drop",
         _faithfulness(base["rag"]), _faithfulness(can["rag"]),
         limits.max_faithfulness_drop,
         limits.rollback_faithfulness_drop,
         "faithfulness score"),
        (f"recall_at_{limits.recall_k}_drop",
         _recall(base["rag"], limits.recall_k),
         _recall(can["rag"], limits.recall_k),
         limits.max_recall_drop, limits.rollback_recall_drop,
         f"recall@{limits.recall_k}"),
    ):
        blocked = rag_block
        if blocked is None and (base_value is None or can_value is None):
            side = "baseline" if base_value is None else "canary"
            blocked = (f"{side} RAG eval report has no usable "
                       f"{missing}; holding")
        label = missing
        checks.append(_delta_check(
            name, base_value, can_value,
            None if base_value is None or can_value is None
            else base_value - can_value,
            hold_t, rollback_t, blocked,
            lambda b, c, d, s, label=label, hold_t=hold_t,
            rollback_t=rollback_t: (
                f"{label} {b:.4g} baseline to {c:.4g} canary, drop "
                f"{d:+.4g}; " + {
                    "pass": f"within hold threshold {hold_t:.4g}",
                    "hold": f"above hold threshold {hold_t:.4g}",
                    "rollback": f"above rollback threshold "
                                f"{rollback_t:.4g}",
                }[s]),
        ))

    statuses = {check["status"] for check in checks}
    if "rollback" in statuses:
        verdict = "rollback"
    elif statuses == {"pass"}:
        verdict = "promote"
    else:
        verdict = "hold"
    return {
        "verdict": verdict,
        "checks": checks,
        "reasons": [c["reason"] for c in checks if c["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_canary(report: Mapping) -> str:
    """Plain text rendering of a canary report, for terminals and CI logs."""
    lines = [f"canary rollout: {report['verdict']}"]
    for check in report["checks"]:
        delta = check["delta"]
        rendered = "n/a" if delta is None else f"{delta:+.4g}"
        lines.append(
            f"  [{check['status']:<12}] {check['name']}: "
            f"delta {rendered}, threshold {check['threshold']:.4g}"
        )
    if report["reasons"]:
        lines.append("reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)
