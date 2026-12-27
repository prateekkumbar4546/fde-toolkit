"""Shadow mode comparison: advance, hold, or reject a candidate.

Shadow mode runs a candidate on mirrored copies of live requests
while users still see the baseline answer. Nothing is at risk for
users, so the question is narrower than the canary question: is the
candidate close enough to the baseline, on the same requests, to be
worth a canary slice at all?

That pairing is the point. Baseline and candidate records are joined
on ``request_id`` and every guardrail is computed from the paired
differences, not from two independent summary numbers. Traffic mix,
time of day, and request difficulty cancel out of a paired
difference in a way they never cancel out of two window summaries.

Each guardrail is a non-inferiority test against a margin. The
candidate does not have to beat the baseline; it has to be shown,
with a confidence interval on the mean paired difference, to be no
worse than the margin:

- the whole interval inside the margin advances that guardrail,
- the whole interval beyond the margin rejects it,
- an interval that straddles the margin holds: the point estimate
  may look fine or may look bad, but the sample cannot tell yet,
  and shadow traffic is cheap, so gather more of it.

This is the statistical guardrail the canary decision deliberately
does not have. The canary compares point estimates because a serving
slice needs a decision; shadow mode can afford to wait for evidence,
so it refuses to call a noisy point estimate a pass or a failure.

Data integrity fails closed to hold, and it outranks a rejection:
duplicate request ids, a low match rate between the baseline and
candidate logs, missing or unusable fields, partial cost or quality
coverage, and samples below the configured minimum all hold. A
candidate is not serving users, so there is no urgency that would
justify rejecting (or advancing) on a biased or broken join.

Limits, stated plainly. The intervals are normal approximations on
the mean paired difference; with heavy tailed latency or cost, read
the reported median paired difference next to the mean. There is no
multiple comparison correction across guardrails, and repeatedly
checking the verdict as pairs accumulate (sequential peeking) makes
the stated confidence optimistic. Quality is whatever score the
caller supplies per request, for example a faithfulness score; this
module compares scores, it does not judge answers. An advance
verdict proves only that the supplied pairs cleared the supplied
margins at the supplied confidence.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ShadowThresholds:
    """Thresholds for ``evaluate_shadow``. Defaults are starting points.

    Margins are non-inferiority margins: how much worse than the
    baseline the candidate may be before it stops being worth a
    canary. ``max_error_rate_delta`` and ``max_quality_drop`` are
    absolute fractions (0.01 is one percentage point).
    ``max_latency_delta_ratio`` and ``max_cost_delta_ratio`` are
    relative to the baseline mean (0.20 means 20 percent worse on
    average). ``confidence`` is the two sided confidence level for
    every interval. ``min_pairs`` is the smallest paired sample a
    verdict may rest on. ``min_match_rate`` is the smallest share of
    distinct request ids that must appear on both sides.
    ``min_cost_coverage`` and ``min_quality_coverage`` are the
    smallest shares of pairs that must carry usable cost and quality
    values on both sides; below them the guardrail holds instead of
    judging a possibly biased subset.
    """

    max_error_rate_delta: float = 0.01
    max_latency_delta_ratio: float = 0.20
    max_cost_delta_ratio: float = 0.20
    max_quality_drop: float = 0.03
    confidence: float = 0.95
    min_pairs: int = 200
    min_match_rate: float = 0.95
    min_cost_coverage: float = 0.95
    min_quality_coverage: float = 0.95

    def __post_init__(self) -> None:
        for name in ("max_error_rate_delta", "max_latency_delta_ratio",
                     "max_cost_delta_ratio", "max_quality_drop"):
            value = getattr(self, name)
            if not _is_number(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if not _is_number(self.confidence) \
                or not 0.5 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0.5 and 1.0")
        if not isinstance(self.min_pairs, int) \
                or isinstance(self.min_pairs, bool) or self.min_pairs < 1:
            raise ValueError("min_pairs must be a positive integer")
        for name in ("min_match_rate", "min_cost_coverage",
                     "min_quality_coverage"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in the range (0, 1]")

    @classmethod
    def from_dict(cls, data: Mapping) -> "ShadowThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown shadow thresholds: {', '.join(unknown)}")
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


def _error_value(record: Mapping) -> float | None:
    """1.0 for an error, 0.0 for success, None when unusable."""
    for key in ("error", "is_error", "failed"):
        value = record.get(key)
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        number = _number(value)
        if number is not None:
            return number if number in (0.0, 1.0) else None
    status = record.get("status")
    if isinstance(status, str) and status:
        lowered = status.strip().lower()
        if lowered in ("error", "failed", "failure", "timeout"):
            return 1.0
        if lowered in ("ok", "success", "succeeded", "completed"):
            return 0.0
    return None


def _field(record: Mapping, keys: Sequence[str]) -> float | None:
    for key in keys:
        value = _number(record.get(key))
        if value is not None:
            return value
    return None


def _normalise_record(record: object) -> dict | None:
    """One side of one request, or None when it is not a mapping."""
    if not isinstance(record, Mapping):
        return None
    latency = _field(record, ("latency_ms",))
    if latency is None:
        latency_s = _field(record, ("latency_s",))
        latency = latency_s * 1000.0 if latency_s is not None else None
    quality = _field(
        record, ("quality", "quality_score", "faithfulness",
                 "faithfulness_score"))
    if quality is not None and not 0.0 <= quality <= 1.0:
        quality = None
    cost = _field(record, ("cost_usd", "cost"))
    return {
        "error": _error_value(record),
        "latency_ms": latency if latency is None or latency >= 0 else None,
        "cost_usd": cost if cost is None or cost >= 0 else None,
        "quality": quality,
    }


def _request_id(record: object) -> str | None:
    if not isinstance(record, Mapping):
        return None
    value = record.get("request_id", record.get("id"))
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _index_side(records: Iterable, label: str) -> tuple[dict, dict]:
    """Index one log by request id, counting integrity problems."""
    indexed: dict[str, dict] = {}
    problems = {"duplicates": 0, "missing_id": 0, "malformed": 0}
    for record in records:
        normalised = _normalise_record(record)
        if normalised is None:
            problems["malformed"] += 1
            continue
        request_id = _request_id(record)
        if request_id is None:
            problems["missing_id"] += 1
            continue
        if request_id in indexed:
            problems["duplicates"] += 1
            continue
        indexed[request_id] = normalised
    return indexed, problems


def _pairs_from_sides(baseline, candidate) -> tuple[list, dict]:
    base_index, base_problems = _index_side(baseline or [], "baseline")
    cand_index, cand_problems = _index_side(candidate or [], "candidate")
    matched = sorted(set(base_index) & set(cand_index))
    distinct = set(base_index) | set(cand_index)
    pairs = [
        {"request_id": request_id,
         "baseline": base_index[request_id],
         "candidate": cand_index[request_id]}
        for request_id in matched
    ]
    integrity = {
        "baseline_records": len(base_index) + base_problems["duplicates"]
        + base_problems["missing_id"] + base_problems["malformed"],
        "candidate_records": len(cand_index)
        + cand_problems["duplicates"] + cand_problems["missing_id"]
        + cand_problems["malformed"],
        "matched_pairs": len(matched),
        "unmatched_baseline": len(set(base_index) - set(cand_index)),
        "unmatched_candidate": len(set(cand_index) - set(base_index)),
        "duplicate_ids": base_problems["duplicates"]
        + cand_problems["duplicates"],
        "missing_ids": base_problems["missing_id"]
        + cand_problems["missing_id"],
        "malformed_records": base_problems["malformed"]
        + cand_problems["malformed"],
        "match_rate": (len(matched) / len(distinct)) if distinct else None,
    }
    return pairs, integrity


def _pairs_from_paired(pairs_input) -> tuple[list, dict]:
    """Accept pre-joined pairs, nested or flat, with the same checks."""
    pairs = []
    seen: set[str] = set()
    duplicates = missing_ids = malformed = 0
    total = 0
    for item in pairs_input or []:
        total += 1
        if not isinstance(item, Mapping):
            malformed += 1
            continue
        request_id = _request_id(item)
        if request_id is None:
            missing_ids += 1
            continue
        if request_id in seen:
            duplicates += 1
            continue
        base_raw = item.get("baseline")
        cand_raw = item.get("candidate")
        if not isinstance(base_raw, Mapping) \
                or not isinstance(cand_raw, Mapping):
            # Flat form: baseline_error, candidate_latency_ms, and so on.
            base_raw = {
                key[len("baseline_"):]: value
                for key, value in item.items()
                if key.startswith("baseline_")
            }
            cand_raw = {
                key[len("candidate_"):]: value
                for key, value in item.items()
                if key.startswith("candidate_")
            }
            if not base_raw and not cand_raw:
                malformed += 1
                continue
        seen.add(request_id)
        pairs.append({
            "request_id": request_id,
            "baseline": _normalise_record(base_raw),
            "candidate": _normalise_record(cand_raw),
        })
    integrity = {
        "baseline_records": total,
        "candidate_records": total,
        "matched_pairs": len(pairs),
        "unmatched_baseline": 0,
        "unmatched_candidate": 0,
        "duplicate_ids": duplicates,
        "missing_ids": missing_ids,
        "malformed_records": malformed,
        "match_rate": 1.0 if pairs else None,
    }
    return pairs, integrity


def _interval(differences: Sequence[float], confidence: float) -> dict:
    """Mean paired difference with a normal approximation interval."""
    n = len(differences)
    mean = statistics.fmean(differences)
    if n < 2:
        half_width = math.inf
        sd = None
    else:
        sd = statistics.stdev(differences)
        z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
        half_width = z * sd / math.sqrt(n)
    return {
        "n": n,
        "mean_delta": mean,
        "median_delta": statistics.median(differences),
        "sd_delta": sd,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def _check(name, status, baseline, candidate, delta, ci_low, ci_high,
           margin, n, reason) -> dict:
    return {
        "name": name,
        "status": status,
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "margin": margin,
        "n": n,
        "reason": reason,
    }


def _guardrail(name, label, pairs, field, margin, confidence,
               scale_by_baseline=False, min_coverage=1.0,
               total_pairs=0) -> dict:
    """One non-inferiority guardrail on paired differences.

    The delta is signed so positive means the candidate is worse,
    except quality, where the caller passes ``field`` values already
    flipped by using drop semantics below.
    """
    usable = [
        (pair["baseline"][field], pair["candidate"][field])
        for pair in pairs
        if pair["baseline"][field] is not None
        and pair["candidate"][field] is not None
    ]
    coverage = (len(usable) / total_pairs) if total_pairs else 0.0
    if not usable:
        return _check(
            name, "hold", None, None, None, None, None, margin, 0,
            f"{label}: no pairs carry a usable value on both sides; "
            "holding")
    if coverage < min_coverage:
        return _check(
            name, "hold", None, None, None, None, None, margin,
            len(usable),
            f"{label}: only {coverage:.4g} of pairs carry a usable "
            f"value on both sides, below the minimum coverage "
            f"{min_coverage:.4g}; holding instead of judging a "
            "possibly biased subset")
    baseline_mean = statistics.fmean(base for base, _ in usable)
    candidate_mean = statistics.fmean(cand for _, cand in usable)
    if field == "quality":
        # Drop semantics: positive means the candidate scores lower.
        differences = [base - cand for base, cand in usable]
    else:
        differences = [cand - base for base, cand in usable]
    stats = _interval(differences, confidence)
    delta, ci_low, ci_high = (
        stats["mean_delta"], stats["ci_low"], stats["ci_high"])
    if scale_by_baseline:
        if baseline_mean == 0:
            return _check(
                name, "hold", baseline_mean, candidate_mean, None,
                None, None, margin, len(usable),
                f"{label}: baseline mean is zero, so a relative "
                "delta cannot be formed; holding")
        delta /= baseline_mean
        ci_low /= baseline_mean
        ci_high /= baseline_mean
    if ci_high <= margin:
        status = "pass"
        verdict_text = (
            f"interval entirely within margin {margin:.4g}; "
            "non-inferior at the stated confidence")
    elif ci_low > margin:
        status = "reject"
        verdict_text = (
            f"interval entirely beyond margin {margin:.4g}; "
            "worse than the margin at the stated confidence")
    else:
        status = "hold"
        verdict_text = (
            f"interval straddles margin {margin:.4g}; the sample "
            "cannot tell yet, gather more shadow pairs")
    check = _check(
        name, status, baseline_mean, candidate_mean, delta,
        ci_low, ci_high, margin, len(usable),
        f"{label}: baseline mean {baseline_mean:.4g}, candidate mean "
        f"{candidate_mean:.4g}, paired delta {delta:+.4g} with "
        f"interval [{ci_low:+.4g}, {ci_high:+.4g}] over "
        f"{len(usable)} pairs; {verdict_text}")
    check["median_delta"] = (
        stats["median_delta"] / baseline_mean
        if scale_by_baseline and baseline_mean else stats["median_delta"])
    check["coverage"] = coverage
    if field == "error":
        check["discordant_pairs"] = sum(
            1 for base, cand in usable if base != cand)
        check["candidate_only_errors"] = sum(
            1 for base, cand in usable if cand == 1.0 and base == 0.0)
        check["baseline_only_errors"] = sum(
            1 for base, cand in usable if base == 1.0 and cand == 0.0)
    return check


def evaluate_shadow(
    pairs: Iterable | None = None,
    baseline: Iterable | None = None,
    candidate: Iterable | None = None,
    thresholds: ShadowThresholds | Mapping | None = None,
) -> dict:
    """Compare shadow candidate records against baseline records.

    Supply either ``pairs`` (pre-joined records with ``request_id``
    plus ``baseline`` and ``candidate`` mappings, or flat
    ``baseline_error`` style fields) or separate ``baseline`` and
    ``candidate`` record lists joined here on ``request_id``. Each
    record carries ``error`` (bool) or ``status``, ``latency_ms``,
    ``cost_usd``, and ``quality`` (a 0 to 1 score, for example
    faithfulness). ``thresholds`` is a ``ShadowThresholds`` or a
    mapping of overrides.

    Returns a report with ``verdict`` (``advance``, ``hold``, or
    ``reject``), per-guardrail ``checks`` (name, status, baseline
    and candidate means, paired delta, confidence interval, margin,
    pair count, reason), the join ``integrity`` counts, the
    non-passing ``reasons``, and the effective ``thresholds``.
    Integrity failures hold and outrank a rejection, because the
    candidate is not serving users and a broken join proves nothing
    in either direction.
    """
    if pairs is not None and (baseline is not None
                              or candidate is not None):
        raise ValueError(
            "supply either pairs or baseline and candidate, not both")
    if thresholds is None:
        limits = ShadowThresholds()
    elif isinstance(thresholds, ShadowThresholds):
        limits = thresholds
    else:
        limits = ShadowThresholds.from_dict(thresholds)

    if pairs is not None:
        joined, integrity = _pairs_from_paired(pairs)
    else:
        joined, integrity = _pairs_from_sides(baseline, candidate)
    total = len(joined)

    checks = []

    # Integrity guardrails first: they outrank every other verdict.
    integrity_problems = []
    if integrity["duplicate_ids"]:
        integrity_problems.append(
            f"{integrity['duplicate_ids']} duplicate request ids")
    if integrity["missing_ids"]:
        integrity_problems.append(
            f"{integrity['missing_ids']} records without a request id")
    if integrity["malformed_records"]:
        integrity_problems.append(
            f"{integrity['malformed_records']} malformed records")
    checks.append(_check(
        "join_integrity",
        "hold" if integrity_problems else "pass",
        None, None, None, None, None, None, total,
        "join integrity: " + (
            "; ".join(integrity_problems)
            + "; holding, a broken join proves nothing either way"
            if integrity_problems else
            "no duplicate, missing, or malformed request ids")))

    match_rate = integrity["match_rate"]
    if match_rate is None:
        match_status = "hold"
        match_reason = ("match rate: no records supplied on either "
                        "side; holding")
    elif match_rate < limits.min_match_rate:
        match_status = "hold"
        match_reason = (
            f"match rate {match_rate:.4g} is below the minimum "
            f"{limits.min_match_rate:.4g} "
            f"({integrity['unmatched_baseline']} baseline only, "
            f"{integrity['unmatched_candidate']} candidate only); "
            "the paired subset may be biased, holding")
    else:
        match_status = "pass"
        match_reason = (
            f"match rate {match_rate:.4g} meets the minimum "
            f"{limits.min_match_rate:.4g}")
    checks.append(_check(
        "match_rate", match_status, None, None, match_rate,
        None, None, limits.min_match_rate, total, match_reason))

    if total < limits.min_pairs:
        sample_status = "hold"
        sample_reason = (
            f"paired sample covers {total} pairs, below the minimum "
            f"{limits.min_pairs}; holding")
    else:
        sample_status = "pass"
        sample_reason = (
            f"paired sample covers {total} pairs, at least the "
            f"minimum {limits.min_pairs}")
    checks.append(_check(
        "paired_sample", sample_status, None, None, float(total),
        None, None, float(limits.min_pairs), total, sample_reason))

    checks.append(_guardrail(
        "error_rate_delta", "error rate", joined, "error",
        limits.max_error_rate_delta, limits.confidence,
        total_pairs=total))
    checks.append(_guardrail(
        "latency_delta_ratio", "latency", joined, "latency_ms",
        limits.max_latency_delta_ratio, limits.confidence,
        scale_by_baseline=True, total_pairs=total))
    checks.append(_guardrail(
        "cost_delta_ratio", "cost", joined, "cost_usd",
        limits.max_cost_delta_ratio, limits.confidence,
        scale_by_baseline=True,
        min_coverage=limits.min_cost_coverage, total_pairs=total))
    checks.append(_guardrail(
        "quality_drop", "quality", joined, "quality",
        limits.max_quality_drop, limits.confidence,
        min_coverage=limits.min_quality_coverage, total_pairs=total))

    integrity_hold = any(
        check["status"] != "pass" for check in checks[:3])
    statuses = {check["status"] for check in checks}
    if integrity_hold:
        verdict = "hold"
    elif "reject" in statuses:
        verdict = "reject"
    elif statuses == {"pass"}:
        verdict = "advance"
    else:
        verdict = "hold"
    return {
        "verdict": verdict,
        "checks": checks,
        "integrity": integrity,
        "reasons": [c["reason"] for c in checks if c["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_shadow(report: Mapping) -> str:
    """Plain text rendering of a shadow report, for terminals and CI."""
    lines = [f"shadow comparison: {report['verdict']}"]
    for check in report["checks"]:
        delta = check["delta"]
        rendered = "n/a" if delta is None else f"{delta:+.4g}"
        if check["ci_low"] is not None:
            rendered += (f" [{check['ci_low']:+.4g}, "
                         f"{check['ci_high']:+.4g}]")
        margin = check["margin"]
        margin_text = "n/a" if margin is None else f"{margin:.4g}"
        lines.append(
            f"  [{check['status']:<12}] {check['name']}: "
            f"delta {rendered}, margin {margin_text}, "
            f"n {check['n']}"
        )
    if report["reasons"]:
        lines.append("reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)
