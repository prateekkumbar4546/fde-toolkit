"""Inference budget gate: within budget, hold, or over budget.

A model swap can win every relative comparison and still break the
deployment. The shadow comparison asks whether a candidate is close
to the baseline on the same requests, and the canary decision asks
whether a serving slice drifted from the baseline window. Neither
asks the absolute question a budget owner asks before a swap: what
does one successful task cost on the candidate, how slow is its tail,
how many tokens does it burn, and how much of its input is served
from the KV cache, each against a number agreed in advance?

That is this gate. It takes per task records from a candidate run
(a load test, a replay, a shadow window) and checks five budgets:

- cost per successful task: total cost over successful tasks, so a
  candidate that is cheap because it fails does not look efficient.
  Failed and retried attempts stay in the numerator; only successes
  count in the denominator.
- p95 latency: the tail users feel, not the mean.
- mean total tokens per task, and mean output tokens per task when
  generation length is the cost driver.
- KV cache hit rate: cached input tokens over all input tokens,
  token weighted, so a few large uncached prompts cannot hide behind
  many small cached ones. A floor, not a ceiling: cache hits are
  what make a long shared prefix affordable.
- success rate floor: the guard against buying the other four
  budgets by failing fast and cheap.

Every check is statistical, in the same spirit as the shadow
comparison. A budget passes only when the whole confidence interval
sits inside it, fails only when the whole interval sits beyond it,
and holds when the interval straddles it: the sample cannot tell
yet, so gather more of it instead of guessing. Means and the two
ratio metrics (cost per successful task, cache hit rate) use normal
approximations, the ratios through the delta method so the
uncertainty in both numerator and denominator is counted. The p95
interval is distribution free, from order statistics. The success
rate interval is Wilson.

Budgets have no defaults. A millisecond or dollar figure that is
right for one deployment is meaningless for another, so every budget
starts unset, an unset budget is reported as not checked, and a run
with no budget set at all holds rather than passing vacuously. Set
the budgets with the deployment owner before looking at the verdict.

Data integrity fails closed to hold, and it outranks an over budget
verdict: duplicate task ids, malformed records, records whose
success is unknowable, cached tokens exceeding input tokens, partial
coverage of any checked field, and samples below the configured
minimum all hold. Unpriced records are never treated as free: cost
needs an explicit ``cost_usd`` per record or a price table, and
partial cost coverage holds the cost check instead of judging a
possibly biased subset.

Limits, stated plainly. Intervals are approximations with no
multiple comparison correction, and repeatedly checking as records
accumulate makes the stated confidence optimistic. Cost is only as
honest as the price table: it excludes fixed serving cost, retries
outside the records, and any discount not in the table. Cache hit
rate says tokens were reused, not that reuse was correct; a stale
prefix can hit the cache and still be wrong. Success is whatever the
caller recorded per task. A within budget verdict proves only that
the supplied records cleared the supplied budgets at the supplied
confidence; it does not prove the budgets are right.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class InferenceBudgetThresholds:
    """Budgets and evidence floors for ``evaluate_inference_budget``.

    Every budget defaults to ``None``, meaning not checked, because
    absolute budgets belong to the deployment, not to this toolkit.
    ``max_cost_per_successful_task_usd`` caps total cost divided by
    successful tasks. ``max_p95_latency_ms`` caps the p95 latency.
    ``max_mean_total_tokens`` and ``max_mean_output_tokens`` cap mean
    tokens per task. ``min_kv_cache_hit_rate`` floors cached input
    tokens over input tokens. ``min_success_rate`` floors the share
    of tasks that succeeded. ``confidence`` is the two sided level
    for every interval. ``min_records`` is the smallest sample a
    verdict may rest on. ``min_coverage`` is the smallest share of
    records that must carry a usable value for a checked field;
    below it the check holds instead of judging a subset.
    """

    max_cost_per_successful_task_usd: float | None = None
    max_p95_latency_ms: float | None = None
    max_mean_total_tokens: float | None = None
    max_mean_output_tokens: float | None = None
    min_kv_cache_hit_rate: float | None = None
    min_success_rate: float | None = None
    confidence: float = 0.95
    min_records: int = 200
    min_coverage: float = 0.95

    def __post_init__(self) -> None:
        for name in ("max_cost_per_successful_task_usd",
                     "max_p95_latency_ms", "max_mean_total_tokens",
                     "max_mean_output_tokens"):
            value = getattr(self, name)
            if value is not None and (not _is_number(value) or value < 0):
                raise ValueError(
                    f"{name} must be a non-negative number or None")
        for name in ("min_kv_cache_hit_rate", "min_success_rate"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_number(value) or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1] or None")
        if not _is_number(self.confidence) \
                or not 0.5 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0.5 and 1.0")
        if not isinstance(self.min_records, int) \
                or isinstance(self.min_records, bool) \
                or self.min_records < 1:
            raise ValueError("min_records must be a positive integer")
        if not _is_number(self.min_coverage) \
                or not 0.0 < self.min_coverage <= 1.0:
            raise ValueError("min_coverage must be in the range (0, 1]")

    @classmethod
    def from_dict(cls, data: Mapping) -> "InferenceBudgetThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown inference budget thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        return asdict(self)

    def budgets_set(self) -> int:
        """How many of the six budgets are configured."""
        return sum(
            1 for name in (
                "max_cost_per_successful_task_usd", "max_p95_latency_ms",
                "max_mean_total_tokens", "max_mean_output_tokens",
                "min_kv_cache_hit_rate", "min_success_rate")
            if getattr(self, name) is not None)


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _number(value: object) -> float | None:
    return float(value) if _is_number(value) else None


def _field(record: Mapping, keys: Sequence[str]) -> float | None:
    for key in keys:
        value = _number(record.get(key))
        if value is not None:
            return value
    return None


def _success_value(record: Mapping) -> float | None:
    """1.0 for success, 0.0 for failure, None when unknowable."""
    for key in ("success", "succeeded", "ok"):
        value = record.get(key)
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        number = _number(value)
        if number is not None:
            return number if number in (0.0, 1.0) else None
    for key in ("error", "is_error", "failed"):
        value = record.get(key)
        if isinstance(value, bool):
            return 0.0 if value else 1.0
        number = _number(value)
        if number is not None:
            return 1.0 - number if number in (0.0, 1.0) else None
    status = record.get("status")
    if isinstance(status, str) and status:
        lowered = status.strip().lower()
        if lowered in ("ok", "success", "succeeded", "completed"):
            return 1.0
        if lowered in ("error", "failed", "failure", "timeout"):
            return 0.0
    return None


def _prices_for(record: Mapping, pricing: Mapping | None) -> dict | None:
    """Price row for one record, or None when unpriced.

    ``pricing`` is either one flat row with ``input_per_1m`` and
    ``output_per_1m`` (and optionally ``cached_input_per_1m``), or a
    per model table in the same shape the trace summarizer takes,
    keyed by the record ``model`` field.
    """
    if not pricing:
        return None
    if any(key in pricing for key in
           ("input_per_1m", "output_per_1m", "cached_input_per_1m")):
        return dict(pricing)
    model = record.get("model")
    if isinstance(model, str) and isinstance(pricing.get(model), Mapping):
        return dict(pricing[model])
    return None


def _record_cost(record: Mapping, normalised: Mapping,
                 pricing: Mapping | None) -> float | None:
    """Explicit cost wins; otherwise price the tokens, cache aware.

    Cached input tokens are a subset of input tokens. They are
    billed at ``cached_input_per_1m`` when the table gives one and
    at the plain input price when it does not, so a table without a
    cache price never invents a discount.
    """
    explicit = _field(record, ("cost_usd", "cost"))
    if explicit is not None:
        return explicit if explicit >= 0 else None
    prices = _prices_for(record, pricing)
    if prices is None:
        return None
    input_tokens = normalised["input_tokens"]
    output_tokens = normalised["output_tokens"]
    if input_tokens is None or output_tokens is None:
        return None
    input_price = _number(prices.get("input_per_1m"))
    output_price = _number(prices.get("output_per_1m"))
    if input_price is None or output_price is None \
            or input_price < 0 or output_price < 0:
        return None
    cached_price = _number(prices.get("cached_input_per_1m"))
    if cached_price is None or cached_price < 0:
        cached_price = input_price
    cached = normalised["cached_tokens"] or 0.0
    cached = min(cached, input_tokens)
    return (
        (input_tokens - cached) * input_price
        + cached * cached_price
        + output_tokens * output_price
    ) / 1_000_000


def _normalise_record(record: object,
                      pricing: Mapping | None) -> dict | None:
    """One task record, or None when it is not a mapping.

    Unusable field values become None and are handled by coverage,
    except cached tokens above input tokens, which is flagged: the
    record contradicts itself, so no cache number from it is
    trustworthy.
    """
    if not isinstance(record, Mapping):
        return None
    latency = _field(record, ("latency_ms",))
    if latency is None:
        latency_s = _field(record, ("latency_s",))
        latency = latency_s * 1000.0 if latency_s is not None else None
    input_tokens = _field(record, ("input_tokens", "prompt_tokens"))
    output_tokens = _field(
        record, ("output_tokens", "completion_tokens"))
    total_tokens = _field(record, ("total_tokens",))
    if total_tokens is None and input_tokens is not None \
            and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    cached = _field(record, (
        "cached_tokens", "cached_input_tokens", "kv_cache_hit_tokens",
        "cache_read_tokens", "prompt_cache_hit_tokens"))
    if cached is None:
        hit_rate = _field(record, (
            "kv_cache_hit_rate", "cache_hit_rate"))
        if hit_rate is not None and 0.0 <= hit_rate <= 1.0 \
                and input_tokens is not None:
            cached = hit_rate * input_tokens

    def non_negative(value: float | None) -> float | None:
        return value if value is None or value >= 0 else None

    normalised = {
        "success": _success_value(record),
        "latency_ms": non_negative(latency),
        "input_tokens": non_negative(input_tokens),
        "output_tokens": non_negative(output_tokens),
        "total_tokens": non_negative(total_tokens),
        "cached_tokens": non_negative(cached),
        "cache_inconsistent": bool(
            cached is not None and input_tokens is not None
            and cached > input_tokens),
    }
    normalised["cost_usd"] = _record_cost(record, normalised, pricing)
    return normalised


def _task_id(record: object) -> str | None:
    if not isinstance(record, Mapping):
        return None
    value = record.get("task_id", record.get("request_id",
                                            record.get("id")))
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _z(confidence: float) -> float:
    return statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)


def _mean_interval(values: Sequence[float],
                   confidence: float) -> tuple[float, float, float]:
    """Mean with a normal approximation interval."""
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return mean, mean, mean
    spread = statistics.stdev(values)
    half = _z(confidence) * spread / math.sqrt(n)
    return mean, mean - half, mean + half


def _ratio_interval(numerators: Sequence[float],
                    denominators: Sequence[float],
                    confidence: float) -> tuple[float, float, float] | None:
    """Ratio of totals with a delta method interval.

    The estimate is sum(numerator) / sum(denominator). Each record
    contributes an influence value (numerator - ratio * denominator)
    scaled by the mean denominator, so records that move either side
    of the ratio widen the interval. Returns None when the
    denominator total is zero, where the ratio does not exist.
    """
    n = len(numerators)
    denominator_total = math.fsum(denominators)
    if n == 0 or denominator_total == 0:
        return None
    ratio = math.fsum(numerators) / denominator_total
    if n < 2:
        return ratio, ratio, ratio
    mean_denominator = denominator_total / n
    influence = [
        (numerator - ratio * denominator) / mean_denominator
        for numerator, denominator in zip(numerators, denominators)
    ]
    half = _z(confidence) * statistics.stdev(influence) / math.sqrt(n)
    return ratio, ratio - half, ratio + half


def _wilson_interval(successes: int, n: int,
                     confidence: float) -> tuple[float, float, float]:
    """Success rate with a Wilson score interval."""
    rate = successes / n
    z = _z(confidence)
    denominator = 1.0 + z * z / n
    centre = (rate + z * z / (2 * n)) / denominator
    half = z * math.sqrt(
        rate * (1.0 - rate) / n + z * z / (4 * n * n)) / denominator
    return rate, max(0.0, centre - half), min(1.0, centre + half)


def _quantile_interval(values: Sequence[float], pct: float,
                       confidence: float) -> tuple[float, float, float]:
    """Nearest-rank quantile with a distribution free interval.

    The interval endpoints are order statistics whose ranks come
    from a normal approximation to the binomial count of samples at
    or below the true quantile. No shape is assumed for the latency
    distribution, which is the point: tails are rarely normal.
    """
    ordered = sorted(values)
    n = len(ordered)
    rank = min(max(math.ceil(pct * n), 1), n)
    estimate = ordered[rank - 1]
    spread = _z(confidence) * math.sqrt(n * pct * (1.0 - pct))
    low_rank = min(max(int(math.floor(pct * n - spread)), 1), n)
    high_rank = min(max(int(math.ceil(pct * n + spread)), 1), n)
    return estimate, ordered[low_rank - 1], ordered[high_rank - 1]


def _check(name: str, status: str, observed, ci_low, ci_high, budget,
           n: int, coverage, reason: str) -> dict:
    return {
        "name": name,
        "status": status,
        "observed": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "budget": budget,
        "n": n,
        "coverage": coverage,
        "reason": reason,
    }


def _judge_ceiling(name: str, label: str, estimate, budget: float,
                   n: int, coverage: float, fmt: str = ".4g") -> dict:
    """Pass, hold, or fail one ceiling budget against an interval."""
    observed, ci_low, ci_high = estimate
    if ci_high <= budget:
        status = "pass"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] sits inside the "
            f"budget {budget:{fmt}}")
    elif ci_low > budget:
        status = "fail"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] sits entirely beyond "
            f"the budget {budget:{fmt}}")
    else:
        status = "hold"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] straddles the budget "
            f"{budget:{fmt}}; the sample cannot tell yet, holding")
    return _check(name, status, observed, ci_low, ci_high, budget, n,
                  coverage, reason)


def _judge_floor(name: str, label: str, estimate, budget: float,
                 n: int, coverage: float, fmt: str = ".4g") -> dict:
    """Pass, hold, or fail one floor budget against an interval."""
    observed, ci_low, ci_high = estimate
    if ci_low >= budget:
        status = "pass"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] sits at or above the "
            f"floor {budget:{fmt}}")
    elif ci_high < budget:
        status = "fail"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] sits entirely below "
            f"the floor {budget:{fmt}}")
    else:
        status = "hold"
        reason = (
            f"{label} {observed:{fmt}} with interval "
            f"[{ci_low:{fmt}}, {ci_high:{fmt}}] straddles the floor "
            f"{budget:{fmt}}; the sample cannot tell yet, holding")
    return _check(name, status, observed, ci_low, ci_high, budget, n,
                  coverage, reason)


def _coverage_hold(name: str, label: str, budget, usable: int,
                   total: int, min_coverage: float) -> dict:
    coverage = usable / total if total else 0.0
    return _check(
        name, "hold", None, None, None, budget, usable, coverage,
        f"{label}: only {usable} of {total} records carry a usable "
        f"value (coverage {coverage:.4g}, minimum {min_coverage:.4g}); "
        f"judging the subset could be biased, holding")


def evaluate_inference_budget(
    records: Iterable | None = None,
    thresholds: InferenceBudgetThresholds | Mapping | None = None,
    pricing: Mapping | None = None,
) -> dict:
    """Judge candidate task records against absolute inference budgets.

    ``records`` is one mapping per task attempt with ``success`` (or
    ``error`` / ``status``), ``latency_ms``, ``input_tokens``,
    ``output_tokens``, ``cached_tokens`` (input tokens served from
    the KV cache), and either ``cost_usd`` or tokens plus a
    ``pricing`` table. ``task_id`` is optional; when present,
    duplicates hold the verdict. ``thresholds`` is an
    ``InferenceBudgetThresholds`` or a mapping overriding its
    fields. ``pricing`` is a flat price row or a per model table in
    USD per 1M tokens, with an optional ``cached_input_per_1m``.

    Returns a report with ``verdict`` (``within_budget``, ``hold``,
    or ``over_budget``), one check per budget plus the integrity and
    sample checks, a ``summary`` of the measured quantities whether
    or not a budget was set for them, and ``reasons`` for every
    check that did not pass.
    """
    if thresholds is None:
        limits = InferenceBudgetThresholds()
    elif isinstance(thresholds, InferenceBudgetThresholds):
        limits = thresholds
    else:
        limits = InferenceBudgetThresholds.from_dict(thresholds)

    normalised: list[dict] = []
    malformed = 0
    seen_ids: set[str] = set()
    duplicate_ids = 0
    for record in records or []:
        row = _normalise_record(record, pricing)
        if row is None:
            malformed += 1
            continue
        task_id = _task_id(record)
        if task_id is not None:
            if task_id in seen_ids:
                duplicate_ids += 1
            seen_ids.add(task_id)
        normalised.append(row)
    total = len(normalised)
    cache_inconsistent = sum(
        1 for row in normalised if row["cache_inconsistent"])
    success_unknown = sum(
        1 for row in normalised if row["success"] is None)

    def usable(key: str) -> list[dict]:
        return [row for row in normalised if row[key] is not None]

    def coverage_of(rows: Sequence) -> float:
        return len(rows) / total if total else 0.0

    checks: list[dict] = []

    integrity_problems = []
    if duplicate_ids:
        integrity_problems.append(f"{duplicate_ids} duplicate task ids")
    if malformed:
        integrity_problems.append(f"{malformed} malformed records")
    if cache_inconsistent:
        integrity_problems.append(
            f"{cache_inconsistent} records with cached tokens above "
            f"input tokens")
    if success_unknown:
        integrity_problems.append(
            f"{success_unknown} records whose success is unknowable")
    checks.append(_check(
        "record_integrity",
        "hold" if integrity_problems else "pass",
        None, None, None, None, total, None,
        "record integrity: " + (
            "; ".join(integrity_problems)
            + "; holding, broken records prove nothing either way"
            if integrity_problems else
            "no duplicate, malformed, or self-contradicting records")))

    if total < limits.min_records:
        sample_status = "hold"
        sample_reason = (
            f"sample covers {total} records, below the minimum "
            f"{limits.min_records}; holding")
    else:
        sample_status = "pass"
        sample_reason = (
            f"sample covers {total} records, at least the minimum "
            f"{limits.min_records}")
    checks.append(_check(
        "sample_size", sample_status, float(total), None, None,
        float(limits.min_records), total, None, sample_reason))

    if limits.budgets_set() == 0:
        checks.append(_check(
            "budgets_configured", "hold", 0.0, None, None, None, total,
            None,
            "no budget is configured; a gate with nothing to check "
            "must not pass vacuously, holding. Set at least one "
            "budget with the deployment owner"))
    else:
        checks.append(_check(
            "budgets_configured", "pass",
            float(limits.budgets_set()), None, None, None, total, None,
            f"{limits.budgets_set()} budgets configured"))

    confidence = limits.confidence
    summary: dict = {"n_records": total}

    # Cost per successful task: a ratio, judged as a ceiling.
    cost_rows = [row for row in normalised
                 if row["cost_usd"] is not None
                 and row["success"] is not None]
    cost_estimate = _ratio_interval(
        [row["cost_usd"] for row in cost_rows],
        [row["success"] for row in cost_rows], confidence)
    summary["cost_per_successful_task_usd"] = (
        cost_estimate[0] if cost_estimate else None)
    summary["cost_per_1000_successful_tasks_usd"] = (
        cost_estimate[0] * 1000 if cost_estimate else None)
    summary["total_cost_usd"] = (
        math.fsum(row["cost_usd"] for row in cost_rows)
        if cost_rows else None)
    budget = limits.max_cost_per_successful_task_usd
    if budget is not None:
        if coverage_of(cost_rows) < limits.min_coverage or not cost_rows:
            checks.append(_coverage_hold(
                "cost_per_successful_task", "cost per successful task",
                budget, len(cost_rows), total, limits.min_coverage))
        elif cost_estimate is None:
            checks.append(_check(
                "cost_per_successful_task", "hold", None, None, None,
                budget, len(cost_rows), coverage_of(cost_rows),
                "cost per successful task: no successful tasks in "
                "the sample, so the ratio does not exist; holding"))
        else:
            checks.append(_judge_ceiling(
                "cost_per_successful_task", "cost per successful task",
                cost_estimate, budget, len(cost_rows),
                coverage_of(cost_rows), fmt=".6g"))

    # p95 latency: an order statistic, judged as a ceiling.
    latency_rows = usable("latency_ms")
    latency_estimate = (
        _quantile_interval(
            [row["latency_ms"] for row in latency_rows], 0.95,
            confidence)
        if latency_rows else None)
    summary["p95_latency_ms"] = (
        latency_estimate[0] if latency_estimate else None)
    summary["mean_latency_ms"] = (
        statistics.fmean(row["latency_ms"] for row in latency_rows)
        if latency_rows else None)
    budget = limits.max_p95_latency_ms
    if budget is not None:
        if coverage_of(latency_rows) < limits.min_coverage \
                or not latency_rows:
            checks.append(_coverage_hold(
                "p95_latency", "p95 latency", budget,
                len(latency_rows), total, limits.min_coverage))
        else:
            checks.append(_judge_ceiling(
                "p95_latency", "p95 latency (ms)", latency_estimate,
                budget, len(latency_rows), coverage_of(latency_rows)))

    # Token means, judged as ceilings.
    for name, key, budget, label in (
            ("mean_total_tokens", "total_tokens",
             limits.max_mean_total_tokens, "mean total tokens per task"),
            ("mean_output_tokens", "output_tokens",
             limits.max_mean_output_tokens,
             "mean output tokens per task")):
        rows = usable(key)
        estimate = (
            _mean_interval([row[key] for row in rows], confidence)
            if rows else None)
        summary[name] = estimate[0] if estimate else None
        if budget is None:
            continue
        if coverage_of(rows) < limits.min_coverage or not rows:
            checks.append(_coverage_hold(
                name, label, budget, len(rows), total,
                limits.min_coverage))
        else:
            checks.append(_judge_ceiling(
                name, label, estimate, budget, len(rows),
                coverage_of(rows)))

    # KV cache hit rate: a token weighted ratio, judged as a floor.
    cache_rows = [row for row in normalised
                  if row["cached_tokens"] is not None
                  and row["input_tokens"] is not None
                  and not row["cache_inconsistent"]]
    cache_estimate = _ratio_interval(
        [row["cached_tokens"] for row in cache_rows],
        [row["input_tokens"] for row in cache_rows], confidence)
    if cache_estimate is not None:
        cache_estimate = (
            cache_estimate[0],
            max(0.0, cache_estimate[1]),
            min(1.0, cache_estimate[2]))
    summary["kv_cache_hit_rate"] = (
        cache_estimate[0] if cache_estimate else None)
    budget = limits.min_kv_cache_hit_rate
    if budget is not None:
        if coverage_of(cache_rows) < limits.min_coverage \
                or not cache_rows:
            checks.append(_coverage_hold(
                "kv_cache_hit_rate", "KV cache hit rate", budget,
                len(cache_rows), total, limits.min_coverage))
        elif cache_estimate is None:
            checks.append(_check(
                "kv_cache_hit_rate", "hold", None, None, None, budget,
                len(cache_rows), coverage_of(cache_rows),
                "KV cache hit rate: no input tokens in the sample, "
                "so the rate does not exist; holding"))
        else:
            checks.append(_judge_floor(
                "kv_cache_hit_rate", "KV cache hit rate",
                cache_estimate, budget, len(cache_rows),
                coverage_of(cache_rows)))

    # Success rate: a proportion, judged as a floor.
    success_rows = usable("success")
    successes = int(sum(row["success"] for row in success_rows))
    success_estimate = (
        _wilson_interval(successes, len(success_rows), confidence)
        if success_rows else None)
    summary["success_rate"] = (
        success_estimate[0] if success_estimate else None)
    summary["successful_tasks"] = successes
    budget = limits.min_success_rate
    if budget is not None:
        if coverage_of(success_rows) < limits.min_coverage \
                or not success_rows:
            checks.append(_coverage_hold(
                "success_rate", "success rate", budget,
                len(success_rows), total, limits.min_coverage))
        else:
            checks.append(_judge_floor(
                "success_rate", "success rate", success_estimate,
                budget, len(success_rows), coverage_of(success_rows)))

    integrity_hold = any(
        check["status"] != "pass" for check in checks[:3])
    statuses = {check["status"] for check in checks}
    if integrity_hold:
        verdict = "hold"
    elif "fail" in statuses:
        verdict = "over_budget"
    elif statuses == {"pass"}:
        verdict = "within_budget"
    else:
        verdict = "hold"
    return {
        "verdict": verdict,
        "checks": checks,
        "summary": summary,
        "integrity": {
            "duplicate_task_ids": duplicate_ids,
            "malformed_records": malformed,
            "cache_inconsistent_records": cache_inconsistent,
            "success_unknown_records": success_unknown,
        },
        "reasons": [c["reason"] for c in checks
                    if c["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_inference_budget(report: Mapping) -> str:
    """Plain text rendering of a budget report, for terminals and CI."""
    lines = [f"inference budget gate: {report['verdict']}"]
    for check in report["checks"]:
        observed = check["observed"]
        rendered = "n/a" if observed is None else f"{observed:.6g}"
        if check["ci_low"] is not None:
            rendered += (f" [{check['ci_low']:.6g}, "
                         f"{check['ci_high']:.6g}]")
        budget = check["budget"]
        budget_text = "n/a" if budget is None else f"{budget:.6g}"
        lines.append(
            f"  [{check['status']:<6}] {check['name']}: "
            f"observed {rendered}, budget {budget_text}, "
            f"n {check['n']}")
    if report["reasons"]:
        lines.append("reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)
