"""Prompt cache promotion gate for a cached prefix configuration.

Prompt caching looks like a free discount: mark a stable prefix,
serve later requests from the cached key and value state, and pay
the cached input price instead of the full input price for the
reused tokens. Each part of that sentence can quietly stop being
true. The prefix may have been built under a different model or
tokenizer revision, so the cached state does not describe the
tokens the serving model would compute. The stable part may sit
below the minimum cacheable length, so nothing is ever stored
while the configuration claims a hit rate. The breakpoint may
leave a long unaligned tail, and prefix reuse works in whole
blocks, so the tail is recomputed on every request. The time to
live may be longer than the surface keeps entries, so reuse is
claimed for entries that expired. The cache may be shared across
tenants, so one tenant prefix can be read back by another. The
write price may never be repaid, because a prefix written once
and read once costs more than no cache at all. And the hit rate
and savings in a launch note may not match the token counts in
the records, because cached tokens cannot exceed the cacheable
prefix, cannot exceed the block aligned part of it, and the
billed cost is arithmetic over cached, written, and uncached
tokens at the stated prices. None of these raise an error at
load time; the deployment just pays full price, or worse, serves
state that belongs to another tenant or another model revision.

This module judges whether a candidate prompt cache configuration
may replace the incumbent configuration for the same model. The
caller supplies the candidate identity, the incumbent identity,
the serving surfaces that will hold the cache, and paired
records: the same cases run with each configuration, with a
score, a latency, an output token count, and a success flag per
side, plus the candidate prompt token accounting (prompt tokens,
cacheable prefix tokens, cached read tokens, cache write tokens,
and uncached input tokens), the prefix digest and cache
namespace each record ran under, the age of the prefix entry it
read, and the declared input cost per side. The verdict is
promote only when every check passes:

- Identity: candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, and environment, and
  their prefix digests must differ. A disagreement is reject, not
  a warning: cached state measured under other weights or another
  tokenizer says nothing about this deployment.
- Cache configuration: the declared stable prefix must reach the
  stated minimum cacheable length, because shorter prefixes are
  never stored. The unaligned tail past the last whole block
  must sit under a stated fraction of the prefix, because reuse
  is block granular and the tail is recomputed every time. The
  time to live must be positive and under a stated ceiling. The
  cache isolation mode must be named and known; a shared cache
  in a multi tenant deployment rejects, because a prefix written
  by one tenant must not be readable by another.
- Pricing arithmetic: the cached input price must sit below the
  full input price, or reuse saves nothing. When writing costs
  more than plain input, the expected number of reads of each
  written prefix must clear the break even read count implied by
  the three prices, because a prefix read fewer times than that
  costs more than never caching it.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, model digest, and tokenizer digest,
  must state that it supports prompt caching, must accept the
  candidate prefix length within its stated maximum, must keep
  entries at least as long as the candidate time to live, and
  must hold the resident cache tokens plus the candidate prefix
  inside its cache capacity. A surface that cannot hold the
  prefix is reject, because promotion would leave that surface
  paying full price while the version string claims the saving.
  Required surfaces can be named so a missing surface cannot
  hide.
- Paired evidence: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  prefix digests checked when present; a record whose digest
  disagrees is reject, because it exercised a different prefix
  than the one being judged. Records of another version or
  environment are reported and ignored. Duplicate case ids hold.
- Token accounting: cached read tokens plus uncached input
  tokens must equal the prompt tokens, cache write tokens cannot
  exceed the uncached tokens they were written from, the
  cacheable prefix cannot exceed the prompt, and cached tokens
  cannot exceed the block aligned part of the cacheable prefix.
  A prefix below the minimum cacheable length must report zero
  cached tokens. A record reading cached tokens must name the
  candidate cache namespace and an entry age inside the time to
  live; reading another namespace, or an entry older than the
  time to live, rejects. The declared candidate input cost must
  match the cost recomputed from the token counts and prices
  within a stated tolerance, and a declared hit rate must match
  the aggregate cached share of prompt tokens in the records.
- Hit rate, savings, quality, latency, and output: the per
  record cache hit rate, cached over prompt tokens, is judged by
  a confidence interval against a stated floor, and the per
  record input cost savings fraction against the incumbent is
  judged the same way, because a configuration that rarely hits
  or barely saves has no reason to promote. The paired score
  difference is judged against a non-inferiority margin, overall
  and per slice; correct reuse should keep quality near
  identical, so a collapse means the cached state is not the
  state the prompt implies. The paired latency ratio interval
  must sit at or below a ceiling below one by default, with an
  optional absolute p95 budget. The paired output token ratio
  interval must sit inside a band, and the paired error rate
  difference interval must sit at or below its margin.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time; stale or future
  dated evidence holds. The recorded rollback prefix must be the
  incumbent prefix, so promotion never strands the deployment
  without the configuration the evidence compares against.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it, because a shared cache should not wait for a missing
surface list before anyone hears about it.

The gate cannot prove the cached state really came from the
prefix its digest names, that the namespace was enforced by the
serving stack rather than merely recorded, that token counts
were counted the same way on every surface, or that the eval
slices cover production traffic. Prices are judged as supplied
per million tokens; the gate does not know whether they are the
prices actually billed. Scores are judged as supplied on a zero
to one scale. Set the margins and minimums before looking at the
records: adding cases until an interval passes spends the
confidence the interval claims.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_ISOLATION_MODES = {"tenant", "namespace", "deployment", "shared"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "prefix_digest",
    "prefix_tokens", "block_size_tokens",
    "min_cacheable_prefix_tokens", "ttl_seconds",
    "cache_namespace", "cache_isolation", "multi_tenant",
    "input_price_per_1m", "cached_input_price_per_1m",
    "cache_write_price_per_1m", "expected_reads_per_write",
    "declared_cache_hit_rate", "measured_at",
    "rollback_prefix_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "prefix_digest",
    "prefix_tokens", "block_size_tokens", "ttl_seconds",
}
_SURFACE_FIELDS = {
    "name", "environment", "model_digest", "tokenizer_digest",
    "supports_prompt_caching", "max_prefix_tokens",
    "max_ttl_seconds", "resident_prefix_digests",
    "resident_cache_tokens", "cache_capacity_tokens",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "baseline_score", "candidate_score", "baseline_latency_ms",
    "candidate_latency_ms", "baseline_output_tokens",
    "candidate_output_tokens", "baseline_success",
    "candidate_success", "prompt_tokens",
    "cacheable_prefix_tokens", "cached_tokens",
    "cache_write_tokens", "uncached_input_tokens",
    "prefix_digest", "cache_namespace", "prefix_age_seconds",
    "baseline_input_cost_usd", "candidate_input_cost_usd",
}


@dataclass(frozen=True)
class PromptCacheGateThresholds:
    """Thresholds for ``evaluate_prompt_cache_promotion``.

    Defaults are starting points, not standards. Margins and
    minimums should be set before looking at the records.
    """

    min_records: int = 30
    min_slice_records: int = 10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 0.98
    max_p95_latency_ms: float | None = None
    min_cache_hit_rate: float = 0.30
    hit_rate_tolerance: float = 0.05
    min_cost_savings_fraction: float = 0.10
    cost_tolerance_fraction: float = 0.02
    max_unaligned_fraction: float = 0.05
    max_ttl_seconds: float = 86400.0
    output_token_ratio_low: float = 0.9
    output_token_ratio_high: float = 1.1
    max_error_rate_delta: float = 0.01
    confidence: float = 0.95
    max_measurement_age_days: float = 30.0
    required_environment: str | None = None
    required_slices: tuple = ()
    required_surfaces: tuple = ()

    def __post_init__(self) -> None:
        for field in ("required_slices", "required_surfaces"):
            value = getattr(self, field)
            if isinstance(value, (list, tuple)):
                object.__setattr__(self, field, tuple(value))
        checks = [
            (self.min_records >= 1, "min_records must be at least 1"),
            (self.min_slice_records >= 1,
             "min_slice_records must be at least 1"),
            (0 <= self.quality_margin <= 1,
             "quality_margin must sit in [0, 1]"),
            (0 <= self.slice_quality_margin <= 1,
             "slice_quality_margin must sit in [0, 1]"),
            (self.max_latency_ratio > 0,
             "max_latency_ratio must be positive"),
            (self.max_p95_latency_ms is None
             or self.max_p95_latency_ms > 0,
             "max_p95_latency_ms must be positive"),
            (0 <= self.min_cache_hit_rate <= 1,
             "min_cache_hit_rate must sit in [0, 1]"),
            (0 <= self.hit_rate_tolerance <= 1,
             "hit_rate_tolerance must sit in [0, 1]"),
            (0 <= self.min_cost_savings_fraction < 1,
             "min_cost_savings_fraction must sit in [0, 1)"),
            (0 <= self.cost_tolerance_fraction <= 1,
             "cost_tolerance_fraction must sit in [0, 1]"),
            (0 <= self.max_unaligned_fraction < 1,
             "max_unaligned_fraction must sit in [0, 1)"),
            (self.max_ttl_seconds > 0,
             "max_ttl_seconds must be positive"),
            (0 < self.output_token_ratio_low
             <= self.output_token_ratio_high,
             "output token ratio band is empty"),
            (0 <= self.max_error_rate_delta <= 1,
             "max_error_rate_delta must sit in [0, 1]"),
            (0 < self.confidence < 1,
             "confidence must sit in (0, 1)"),
            (self.max_measurement_age_days >= 0,
             "max_measurement_age_days must not be negative"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @classmethod
    def from_dict(cls, data: Mapping) -> "PromptCacheGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown prompt cache gate thresholds: "
                f"{sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_slices"] = list(self.required_slices)
        data["required_surfaces"] = list(self.required_surfaces)
        return data


def _is_number(value: object) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _digest(value: object) -> str | None:
    if isinstance(value, str):
        match = _DIGEST_RE.match(value.strip())
        if match:
            return match.group(1).lower()
    return None


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _mean_ci(values: Sequence[float], confidence: float):
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return mean, mean, mean
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = (NormalDist().inv_cdf(0.5 + confidence / 2)
            * math.sqrt(variance / n))
    return mean, mean - half, mean + half


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[index]


class _Checks:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, status: str, reason: str) -> None:
        self.rows.append(
            {"check": check, "status": status, "reason": reason})

    def ok(self, check: str, reason: str) -> None:
        self.add(check, "pass", reason)

    def hold(self, check: str, reason: str) -> None:
        self.add(check, "hold", reason)

    def reject(self, check: str, reason: str) -> None:
        self.add(check, "reject", reason)


def _positive_int(record: Mapping, field: str, label: str,
                  checks: _Checks) -> int | None:
    raw = record.get(field)
    value = raw if _is_int(raw) and raw > 0 else None
    if value is None:
        checks.hold(
            label, f"{label} {field} must be a positive integer")
    return value


def _read_side(record: object, label: str, fields: set,
               checks: _Checks) -> dict:
    side: dict = {}
    if not isinstance(record, Mapping):
        checks.hold(label, f"{label} identity is missing")
        return side
    unknown = sorted(set(record) - fields)
    if unknown:
        checks.hold(label, f"{label} has unknown fields: {unknown}")
    for field in ("name", "version", "environment",
                  "model_name", "model_version"):
        side[field] = _text(record.get(field))
        if side[field] is None:
            checks.hold(label, f"{label} {field} is missing")
    for field in ("model_digest", "tokenizer_digest",
                  "prefix_digest"):
        side[field] = _digest(record.get(field))
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 "
                "digest")
    for field in ("prefix_tokens", "block_size_tokens"):
        side[field] = _positive_int(record, field, label, checks)
    ttl = record.get("ttl_seconds")
    side["ttl_seconds"] = (
        float(ttl) if _is_number(ttl) and ttl > 0 else None)
    if side["ttl_seconds"] is None:
        checks.hold(
            label, f"{label} ttl_seconds must be positive")
    return side


def _read_candidate(record: object, checks: _Checks) -> dict:
    cand = _read_side(record, "candidate", _CANDIDATE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return cand
    cand["min_cacheable_prefix_tokens"] = _positive_int(
        record, "min_cacheable_prefix_tokens", "candidate", checks)
    cand["cache_namespace"] = _text(record.get("cache_namespace"))
    if cand["cache_namespace"] is None:
        checks.hold(
            "candidate",
            "candidate cache_namespace is missing; records cannot "
            "be tied to the namespace they read from")
    isolation = _text(record.get("cache_isolation"))
    cand["cache_isolation"] = isolation.lower() if isolation else None
    if cand["cache_isolation"] is None:
        checks.hold(
            "candidate",
            "candidate cache_isolation is missing; the gate must "
            "know who can read a cached prefix back")
    elif cand["cache_isolation"] not in _ISOLATION_MODES:
        checks.hold(
            "candidate",
            f"candidate cache_isolation "
            f"{cand['cache_isolation']!r} is not known; use "
            "tenant, namespace, deployment, or shared")
    multi = record.get("multi_tenant")
    cand["multi_tenant"] = multi if isinstance(multi, bool) else None
    if cand["multi_tenant"] is None:
        checks.hold(
            "candidate",
            "candidate multi_tenant must state whether the "
            "deployment serves more than one tenant")
    for field in ("input_price_per_1m", "cached_input_price_per_1m",
                  "cache_write_price_per_1m"):
        raw = record.get(field)
        cand[field] = (
            float(raw) if _is_number(raw) and raw >= 0 else None)
        if cand[field] is None:
            checks.hold(
                "candidate",
                f"candidate {field} must be a non-negative number")
    reads = record.get("expected_reads_per_write")
    cand["expected_reads_per_write"] = (
        float(reads) if _is_number(reads) and reads >= 0 else None)
    if cand["expected_reads_per_write"] is None:
        checks.hold(
            "candidate",
            "candidate expected_reads_per_write must be a "
            "non-negative number; the write price cannot be "
            "judged without it")
    declared = record.get("declared_cache_hit_rate")
    cand["declared_cache_hit_rate"] = (
        float(declared)
        if _is_number(declared) and 0 <= declared <= 1 else None)
    if declared is not None \
            and cand["declared_cache_hit_rate"] is None:
        checks.hold(
            "candidate",
            "declared_cache_hit_rate must sit in [0, 1]")
    cand["measured_at"] = _parse_time(record.get("measured_at"))
    if cand["measured_at"] is None:
        checks.hold(
            "candidate",
            "candidate measured_at is missing or not ISO 8601")
    rollback = record.get("rollback_prefix_digest")
    cand["rollback_prefix_digest"] = _digest(rollback)
    if rollback is None:
        checks.hold(
            "rollback",
            "no rollback prefix recorded; promotion would strand "
            "the deployment without the incumbent to return to")
    elif cand["rollback_prefix_digest"] is None:
        checks.hold(
            "rollback",
            "rollback_prefix_digest is not a SHA-256 digest")
    return cand


def _check_identity(cand: dict, base: dict,
                    thresholds: PromptCacheGateThresholds,
                    checks: _Checks) -> None:
    for field in ("model_name", "model_version", "model_digest",
                  "tokenizer_digest", "environment"):
        left, right = cand.get(field), base.get(field)
        if left is not None and right is not None and left != right:
            checks.reject(
                "identity",
                f"candidate and incumbent disagree on {field}: "
                f"{left!r} vs {right!r}; the cached state was "
                "measured under a different model than it would "
                "serve")
    if cand.get("prefix_digest") and base.get("prefix_digest") \
            and cand["prefix_digest"] == base["prefix_digest"]:
        checks.reject(
            "identity",
            "candidate and incumbent prefix digests are "
            "identical; there is no new prefix to promote")
    if cand.get("name") and cand.get("version") \
            and cand["name"] == base.get("name") \
            and cand["version"] == base.get("version"):
        checks.reject(
            "identity",
            "candidate carries the incumbent name and version; "
            "two different prefixes under one version string "
            "cannot be told apart in serving or in records")
    if thresholds.required_environment is not None \
            and cand.get("environment") is not None \
            and cand["environment"] \
            != thresholds.required_environment:
        checks.reject(
            "environment",
            f"candidate environment {cand['environment']!r} is "
            f"not the required "
            f"{thresholds.required_environment!r}")
    rollback = cand.get("rollback_prefix_digest")
    if rollback and base.get("prefix_digest") \
            and rollback != base["prefix_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback prefix is not the incumbent "
            "prefix; promotion would not return to the "
            "configuration the evidence compares against")


def _check_configuration(cand: dict,
                         thresholds: PromptCacheGateThresholds,
                         checks: _Checks, summary: dict) -> None:
    prefix = cand.get("prefix_tokens")
    minimum = cand.get("min_cacheable_prefix_tokens")
    block = cand.get("block_size_tokens")
    if prefix and minimum and prefix < minimum:
        checks.reject(
            "cacheable_length",
            f"candidate prefix of {prefix} tokens sits below "
            f"the minimum cacheable length {minimum}; nothing "
            "would ever be stored")
    if prefix and block:
        tail = prefix % block
        fraction = tail / prefix
        summary["unaligned_tail_tokens"] = tail
        summary["unaligned_fraction"] = round(fraction, 6)
        if fraction > thresholds.max_unaligned_fraction:
            checks.reject(
                "block_alignment",
                f"candidate prefix leaves an unaligned tail of "
                f"{tail} tokens, {fraction:.3f} of the prefix, "
                f"past the ceiling "
                f"{thresholds.max_unaligned_fraction}; reuse is "
                "block granular, so the tail is recomputed on "
                "every request")
        else:
            checks.ok(
                "block_alignment",
                f"unaligned tail is {tail} tokens, "
                f"{fraction:.3f} of the prefix")
    ttl = cand.get("ttl_seconds")
    if ttl is not None and ttl > thresholds.max_ttl_seconds:
        checks.reject(
            "ttl",
            f"candidate ttl_seconds {ttl} exceeds the ceiling "
            f"{thresholds.max_ttl_seconds}; entries would be "
            "claimed long after surfaces drop them")
    if cand.get("multi_tenant") \
            and cand.get("cache_isolation") == "shared":
        checks.reject(
            "isolation",
            "candidate cache is shared in a multi tenant "
            "deployment; a prefix written by one tenant could "
            "be read back by another")
    full = cand.get("input_price_per_1m")
    cached = cand.get("cached_input_price_per_1m")
    write = cand.get("cache_write_price_per_1m")
    if full is not None and cached is not None:
        if cached >= full:
            checks.reject(
                "pricing",
                "cached input price does not sit below the full "
                "input price; reuse would save nothing")
        elif write is not None and write > full:
            break_even = (write - full) / (full - cached)
            summary["break_even_reads_per_write"] = round(
                break_even, 6)
            reads = cand.get("expected_reads_per_write")
            if reads is not None and reads <= break_even:
                checks.reject(
                    "pricing",
                    f"expected reads per write {reads} do not "
                    f"clear the break even {break_even:.3f} reads "
                    "implied by the write, input, and cached "
                    "prices; caching this prefix costs more than "
                    "never caching it")
            elif reads is not None:
                checks.ok(
                    "pricing",
                    f"expected reads per write {reads} clear the "
                    f"break even {break_even:.3f}")


def _check_surfaces(surfaces: object, cand: dict,
                    thresholds: PromptCacheGateThresholds,
                    checks: _Checks, summary: dict) -> None:
    if surfaces is None:
        checks.hold(
            "surfaces",
            "no serving surfaces declared; promotion cannot be "
            "checked against the surfaces that must hold the "
            "cache")
        return
    if not isinstance(surfaces, Sequence) \
            or isinstance(surfaces, (str, bytes)):
        checks.hold("surfaces", "surfaces must be a list")
        return
    if not surfaces:
        checks.hold(
            "surfaces",
            "serving surface list is empty; a missing surface "
            "cannot hide behind an empty list")
        return
    names: list[str] = []
    for surface in surfaces:
        if not isinstance(surface, Mapping):
            checks.hold("surfaces", "a surface is not an object")
            continue
        unknown = sorted(set(surface) - _SURFACE_FIELDS)
        name = _text(surface.get("name")) or "<unnamed>"
        if unknown:
            checks.hold(
                "surfaces",
                f"surface {name} has unknown fields: {unknown}")
        names.append(name)
        for field in ("environment", "model_digest",
                      "tokenizer_digest"):
            raw = surface.get(field)
            value = _digest(raw) if field.endswith("digest") \
                else _text(raw)
            if value is None:
                checks.hold(
                    "surfaces",
                    f"surface {name} {field} is missing")
            elif cand.get(field) is not None \
                    and value != cand[field]:
                checks.reject(
                    "surfaces",
                    f"surface {name} disagrees with the candidate "
                    f"on {field}; it would hold state for a "
                    "different deployment than the one promoted")
        supports = surface.get("supports_prompt_caching")
        if not isinstance(supports, bool):
            checks.hold(
                "surfaces",
                f"surface {name} must state whether it supports "
                "prompt caching")
        elif not supports:
            checks.reject(
                "surfaces",
                f"surface {name} does not support prompt "
                "caching; promotion would leave it paying full "
                "price")
        max_prefix = surface.get("max_prefix_tokens")
        if not (_is_int(max_prefix) and max_prefix > 0):
            checks.hold(
                "surfaces",
                f"surface {name} max_prefix_tokens must be a "
                "positive integer")
        elif cand.get("prefix_tokens") \
                and cand["prefix_tokens"] > max_prefix:
            checks.reject(
                "surfaces",
                f"surface {name} accepts prefixes up to "
                f"{max_prefix} tokens, below the candidate "
                f"prefix of {cand['prefix_tokens']} tokens")
        max_ttl = surface.get("max_ttl_seconds")
        if not (_is_number(max_ttl) and max_ttl > 0):
            checks.hold(
                "surfaces",
                f"surface {name} max_ttl_seconds must be positive")
        elif cand.get("ttl_seconds") is not None \
                and cand["ttl_seconds"] > max_ttl:
            checks.reject(
                "surfaces",
                f"surface {name} keeps cache entries for at most "
                f"{max_ttl} seconds, below the candidate time "
                f"to live of {cand['ttl_seconds']} seconds")
        resident = surface.get("resident_prefix_digests")
        if resident is not None:
            if not isinstance(resident, Sequence) \
                    or isinstance(resident, (str, bytes)):
                checks.hold(
                    "surfaces",
                    f"surface {name} resident_prefix_digests must "
                    "be a list")
            elif cand.get("prefix_digest") in [
                    _digest(item) for item in resident]:
                checks.reject(
                    "surfaces",
                    f"surface {name} already holds the candidate "
                    "prefix; the swap being judged has already "
                    "happened there")
        resident_tokens = surface.get("resident_cache_tokens")
        capacity = surface.get("cache_capacity_tokens")
        if not (_is_int(resident_tokens) and resident_tokens >= 0) \
                or not (_is_int(capacity) and capacity > 0):
            checks.hold(
                "surfaces",
                f"surface {name} resident_cache_tokens and "
                "cache_capacity_tokens must be stated")
        elif cand.get("prefix_tokens") and \
                resident_tokens + cand["prefix_tokens"] > capacity:
            checks.reject(
                "surfaces",
                f"surface {name} holds {resident_tokens} cache "
                f"tokens and the candidate prefix adds "
                f"{cand['prefix_tokens']}, past its capacity of "
                f"{capacity} tokens; the prefix would evict "
                "itself or its neighbours")
    summary["surfaces"] = len(names)
    if len(set(names)) != len(names):
        checks.hold(
            "surfaces", "duplicate surface names are declared")
    for required in thresholds.required_surfaces:
        if required not in names:
            checks.hold(
                "surfaces",
                f"required surface {required!r} is not declared; "
                "a missing surface cannot hide")


def _read_records(records: object, cand: dict, base: dict,
                  checks: _Checks, summary: dict) -> list[dict]:
    if records is None:
        checks.hold(
            "records",
            "no paired records supplied; the cache cannot be "
            "judged without evidence")
        return []
    if not isinstance(records, Sequence) \
            or isinstance(records, (str, bytes)):
        checks.hold("records", "records must be a list")
        return []
    rows: list[dict] = []
    ignored = 0
    seen: set[str] = set()
    duplicates = 0
    for record in records:
        if not isinstance(record, Mapping):
            checks.hold("records", "a record is not an object")
            continue
        unknown = sorted(set(record) - _RECORD_FIELDS)
        if unknown:
            checks.hold(
                "records",
                f"a record has unknown fields: {unknown}")
            continue
        case_id = _text(record.get("case_id"))
        slice_name = _text(record.get("slice"))
        if case_id is None or slice_name is None:
            checks.hold(
                "records",
                "a record is missing case_id or slice")
            continue
        if record.get("candidate_version") != cand.get("version") \
                or record.get("baseline_version") \
                != base.get("version") \
                or record.get("environment") \
                != cand.get("environment"):
            ignored += 1
            continue
        for field, side in (("candidate_digest", cand),
                            ("baseline_digest", base)):
            raw = record.get(field)
            if raw is not None and _digest(raw) is None:
                checks.hold(
                    "records",
                    f"record {case_id} {field} is not a SHA-256 "
                    "digest")
            elif raw is not None and side.get("prefix_digest") \
                    and _digest(raw) != side["prefix_digest"]:
                checks.reject(
                    "records",
                    f"record {case_id} {field} disagrees with "
                    "the declared prefix; it exercised a "
                    "different prefix than the one being judged")
        if case_id in seen:
            duplicates += 1
            continue
        seen.add(case_id)
        row: dict = {"case_id": case_id, "slice": slice_name}
        valid = True
        for field in ("baseline_score", "candidate_score"):
            raw = record.get(field)
            if _is_number(raw) and 0 <= raw <= 1:
                row[field] = float(raw)
            else:
                valid = False
        for field in ("baseline_latency_ms", "candidate_latency_ms",
                      "baseline_input_cost_usd",
                      "candidate_input_cost_usd"):
            raw = record.get(field)
            if _is_number(raw) and raw > 0:
                row[field] = float(raw)
            else:
                valid = False
        for field in ("baseline_output_tokens",
                      "candidate_output_tokens", "prompt_tokens"):
            raw = record.get(field)
            if _is_int(raw) and raw > 0:
                row[field] = raw
            else:
                valid = False
        for field in ("cacheable_prefix_tokens", "cached_tokens",
                      "cache_write_tokens", "uncached_input_tokens"):
            raw = record.get(field)
            if _is_int(raw) and raw >= 0:
                row[field] = raw
            else:
                valid = False
        for field in ("baseline_success", "candidate_success"):
            raw = record.get(field)
            if isinstance(raw, bool):
                row[field] = raw
            else:
                valid = False
        row["prefix_digest"] = _digest(record.get("prefix_digest"))
        if record.get("prefix_digest") is not None \
                and row["prefix_digest"] is None:
            checks.hold(
                "records",
                f"record {case_id} prefix_digest is not a "
                "SHA-256 digest")
            valid = False
        row["cache_namespace"] = _text(
            record.get("cache_namespace"))
        age = record.get("prefix_age_seconds")
        row["prefix_age_seconds"] = (
            float(age) if _is_number(age) and age >= 0 else None)
        if age is not None and row["prefix_age_seconds"] is None:
            checks.hold(
                "records",
                f"record {case_id} prefix_age_seconds must be "
                "non-negative")
            valid = False
        if not valid:
            checks.hold(
                "records",
                f"record {case_id} has missing or malformed "
                "measurements")
            continue
        rows.append(row)
    summary["records"] = len(rows)
    summary["ignored_records"] = ignored
    if ignored:
        checks.hold(
            "records",
            f"{ignored} records were not pinned to the candidate "
            "and incumbent versions in the candidate environment "
            "and were ignored")
    if duplicates:
        checks.hold(
            "records",
            f"{duplicates} duplicate case ids were supplied")
    return rows


def _check_token_accounting(rows: list[dict], cand: dict,
                            thresholds: PromptCacheGateThresholds,
                            checks: _Checks,
                            summary: dict) -> None:
    block = cand.get("block_size_tokens")
    minimum = cand.get("min_cacheable_prefix_tokens")
    ttl = cand.get("ttl_seconds")
    namespace = cand.get("cache_namespace")
    full = cand.get("input_price_per_1m")
    cached_price = cand.get("cached_input_price_per_1m")
    write_price = cand.get("cache_write_price_per_1m")
    problems = 0
    for row in rows:
        case = row["case_id"]
        prompt = row["prompt_tokens"]
        cacheable = row["cacheable_prefix_tokens"]
        cached = row["cached_tokens"]
        write = row["cache_write_tokens"]
        uncached = row["uncached_input_tokens"]

        def fail(reason: str) -> None:
            nonlocal problems
            problems += 1
            if problems <= 5:
                checks.reject("token_accounting", reason)

        if cached + uncached != prompt:
            fail(f"record {case} cached plus uncached tokens do "
                 f"not equal its {prompt} prompt tokens; the "
                 "accounting cannot describe the request")
        if write > uncached:
            fail(f"record {case} writes {write} cache tokens "
                 f"from only {uncached} uncached tokens")
        if cacheable > prompt:
            fail(f"record {case} cacheable prefix of "
                 f"{cacheable} tokens exceeds its {prompt} "
                 "prompt tokens")
        if block and cached > (cacheable // block) * block:
            fail(f"record {case} reads {cached} cached tokens "
                 f"from a {cacheable} token cacheable prefix in "
                 f"{block} token blocks; reuse is block granular, "
                 "so at most the block aligned part can be read")
        if minimum and cacheable < minimum and cached > 0:
            fail(f"record {case} reads cached tokens from a "
                 f"{cacheable} token prefix below the minimum "
                 f"cacheable length {minimum}; nothing that "
                 "short is ever stored")
        if row["prefix_digest"] is not None \
                and cand.get("prefix_digest") \
                and row["prefix_digest"] != cand["prefix_digest"]:
            fail(f"record {case} ran under a different prefix "
                 "digest than the candidate; its cached state "
                 "belongs to another prefix")
        if cached > 0:
            if row["cache_namespace"] is None:
                checks.hold(
                    "isolation",
                    f"record {case} reads cached tokens without "
                    "naming its cache namespace")
            elif namespace and row["cache_namespace"] != namespace:
                fail(f"record {case} reads cached tokens from "
                     f"namespace {row['cache_namespace']!r}, not "
                     f"the candidate namespace {namespace!r}; "
                     "cached state crossed a namespace boundary")
            if row["prefix_age_seconds"] is None:
                checks.hold(
                    "ttl",
                    f"record {case} reads cached tokens without "
                    "an entry age; expiry cannot be judged")
            elif ttl is not None \
                    and row["prefix_age_seconds"] > ttl:
                fail(f"record {case} reads a cache entry aged "
                     f"{row['prefix_age_seconds']} seconds, past "
                     f"the time to live of {ttl} seconds; the "
                     "entry it claims had already expired")
        if None not in (full, cached_price, write_price):
            recomputed = (
                cached * cached_price + write * write_price
                + (uncached - write) * full) / 1_000_000
            row["recomputed_input_cost_usd"] = recomputed
            declared = row["candidate_input_cost_usd"]
            if recomputed > 0 and abs(declared - recomputed) \
                    > thresholds.cost_tolerance_fraction \
                    * recomputed:
                fail(f"record {case} declared input cost "
                     f"{declared} does not match the cost "
                     f"{recomputed:.6f} recomputed from its "
                     "token counts at the stated prices")
    if problems > 5:
        checks.reject(
            "token_accounting",
            f"{problems} token accounting violations in total; "
            "only the first five are named")
    if rows:
        total_prompt = sum(r["prompt_tokens"] for r in rows)
        total_cached = sum(r["cached_tokens"] for r in rows)
        aggregate = total_cached / total_prompt
        summary["aggregate_cache_hit_rate"] = round(aggregate, 6)
        summary["total_prompt_tokens"] = total_prompt
        summary["total_cached_tokens"] = total_cached
        declared = cand.get("declared_cache_hit_rate")
        if declared is not None and abs(declared - aggregate) \
                > thresholds.hit_rate_tolerance:
            checks.reject(
                "declared_hit_rate",
                f"declared cache hit rate {declared} does not "
                f"match the aggregate {aggregate:.6f} in the "
                "records within the tolerance "
                f"{thresholds.hit_rate_tolerance}")


def _interval_check(checks: _Checks, name: str, values: list,
                    confidence: float, floor: float | None = None,
                    ceiling: float | None = None,
                    summary: dict | None = None,
                    key: str | None = None) -> None:
    mean, low, high = _mean_ci(values, confidence)
    if summary is not None and key is not None:
        summary[key] = {
            "mean": round(mean, 6), "low": round(low, 6),
            "high": round(high, 6), "n": len(values)}
    if floor is not None and high < floor:
        checks.reject(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] sits "
            f"below the floor {floor}")
    elif ceiling is not None and low > ceiling:
        checks.reject(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] sits "
            f"above the ceiling {ceiling}")
    elif (floor is not None and low < floor) \
            or (ceiling is not None and high > ceiling):
        checks.hold(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] straddles "
            "its bound; more records are needed instead of "
            "guessing")
    else:
        checks.ok(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] clears "
            "its bound")


def _check_records(rows: list[dict], cand: dict,
                   thresholds: PromptCacheGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if len(rows) < thresholds.min_records:
        checks.hold(
            "records",
            f"{len(rows)} pinned paired records, below the "
            f"minimum {thresholds.min_records}; a verdict would "
            "rest on too few cases")
        return
    _interval_check(
        checks, "cache_hit_rate",
        [r["cached_tokens"] / r["prompt_tokens"] for r in rows],
        thresholds.confidence,
        floor=thresholds.min_cache_hit_rate,
        summary=summary, key="cache_hit_rate")
    _interval_check(
        checks, "cost_savings_fraction",
        [1 - r["candidate_input_cost_usd"]
         / r["baseline_input_cost_usd"] for r in rows],
        thresholds.confidence,
        floor=thresholds.min_cost_savings_fraction,
        summary=summary, key="cost_savings_fraction")
    _interval_check(
        checks, "quality",
        [r["candidate_score"] - r["baseline_score"] for r in rows],
        thresholds.confidence, floor=-thresholds.quality_margin,
        summary=summary, key="quality_delta")
    slices: dict[str, list[dict]] = {}
    for row in rows:
        slices.setdefault(row["slice"], []).append(row)
    summary["slices"] = {name: len(group)
                         for name, group in sorted(slices.items())}
    for required in thresholds.required_slices:
        if required not in slices:
            checks.hold(
                "slice_quality",
                f"required slice {required!r} has no pinned "
                "records; a missing slice cannot hide")
    for name, group in sorted(slices.items()):
        if len(group) < thresholds.min_slice_records:
            checks.hold(
                "slice_quality",
                f"slice {name!r} has {len(group)} records, "
                f"below the slice minimum "
                f"{thresholds.min_slice_records}; it would pass "
                "unjudged")
        else:
            _interval_check(
                checks, f"slice_quality:{name}",
                [r["candidate_score"] - r["baseline_score"]
                 for r in group],
                thresholds.confidence,
                floor=-thresholds.slice_quality_margin,
                summary=summary,
                key=f"slice_quality_delta:{name}")
    _interval_check(
        checks, "latency_ratio",
        [r["candidate_latency_ms"] / r["baseline_latency_ms"]
         for r in rows],
        thresholds.confidence,
        ceiling=thresholds.max_latency_ratio,
        summary=summary, key="latency_ratio")
    p95 = _percentile([r["candidate_latency_ms"] for r in rows], 0.95)
    summary["candidate_p95_latency_ms"] = round(p95, 4)
    if thresholds.max_p95_latency_ms is not None:
        if p95 > thresholds.max_p95_latency_ms:
            checks.reject(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms exceeds "
                f"the budget {thresholds.max_p95_latency_ms} ms")
        else:
            checks.ok(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms inside the "
                f"budget {thresholds.max_p95_latency_ms} ms")
    _interval_check(
        checks, "output_token_ratio",
        [r["candidate_output_tokens"] / r["baseline_output_tokens"]
         for r in rows],
        thresholds.confidence,
        floor=thresholds.output_token_ratio_low,
        ceiling=thresholds.output_token_ratio_high,
        summary=summary, key="output_token_ratio")
    _interval_check(
        checks, "error_rate_delta",
        [(0 if r["candidate_success"] else 1)
         - (0 if r["baseline_success"] else 1) for r in rows],
        thresholds.confidence,
        ceiling=thresholds.max_error_rate_delta,
        summary=summary, key="error_rate_delta")


def evaluate_prompt_cache_promotion(candidate: object = None,
                                    baseline: object = None,
                                    surfaces: object = None,
                                    records: object = None,
                                    evaluated_at: object = None,
                                    thresholds: object = None) -> dict:
    """Judge whether a candidate prompt cache may replace the incumbent.

    Returns a report dict with verdict promote, hold, or reject,
    a checks list naming every pass, hold, and reject, and a
    summary of the measured quantities. Missing or malformed
    evidence holds; measured disagreements reject, and a reject
    still reports next to any holds.
    """
    if thresholds is None:
        limits = PromptCacheGateThresholds()
    elif isinstance(thresholds, PromptCacheGateThresholds):
        limits = thresholds
    elif isinstance(thresholds, Mapping):
        limits = PromptCacheGateThresholds.from_dict(thresholds)
    else:
        raise ValueError("thresholds must be a mapping or "
                         "PromptCacheGateThresholds")
    checks = _Checks()
    summary: dict = {}
    cand = _read_candidate(candidate, checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS, checks)
    _check_identity(cand, base, limits, checks)
    _check_configuration(cand, limits, checks, summary)
    _check_surfaces(surfaces, cand, limits, checks, summary)
    rows = _read_records(records, cand, base, checks, summary)
    _check_token_accounting(rows, cand, limits, checks, summary)
    _check_records(rows, cand, limits, checks, summary)
    evaluated = _parse_time(evaluated_at)
    if evaluated is None:
        checks.hold(
            "recency",
            "evaluated_at is missing or not ISO 8601; evidence "
            "age cannot be judged")
    elif cand.get("measured_at") is not None:
        age_days = (evaluated - cand["measured_at"]).total_seconds() \
            / 86400
        summary["measurement_age_days"] = round(age_days, 4)
        if age_days < 0:
            checks.hold(
                "recency",
                "measurement is future dated at the evaluation "
                "time; the clocks disagree")
        elif age_days > limits.max_measurement_age_days:
            checks.hold(
                "recency",
                f"measurement is {age_days:.1f} days old, past "
                f"the maximum {limits.max_measurement_age_days}; "
                "measure again before promoting")
        else:
            checks.ok(
                "recency",
                f"measurement is {age_days:.1f} days old")
    statuses = {row["status"] for row in checks.rows}
    if "reject" in statuses:
        verdict = "reject"
    elif "hold" in statuses:
        verdict = "hold"
    else:
        verdict = "promote"
    return {
        "verdict": verdict,
        "candidate": {
            "name": cand.get("name"),
            "version": cand.get("version"),
            "environment": cand.get("environment"),
            "prefix_tokens": cand.get("prefix_tokens"),
            "cache_isolation": cand.get("cache_isolation"),
            "ttl_seconds": cand.get("ttl_seconds"),
        },
        "baseline": {
            "name": base.get("name"),
            "version": base.get("version"),
            "prefix_tokens": base.get("prefix_tokens"),
        },
        "summary": summary,
        "checks": checks.rows,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_prompt_cache_gate(report: Mapping) -> str:
    """Render a prompt cache gate report as plain text lines."""
    lines = [f"prompt cache gate: {report.get('verdict', 'unknown')}"]
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    lines.append(
        f"candidate {candidate.get('name')} "
        f"{candidate.get('version')} prefix "
        f"{candidate.get('prefix_tokens')} tokens "
        f"{candidate.get('cache_isolation')} isolation ttl "
        f"{candidate.get('ttl_seconds')}s over incumbent "
        f"{baseline.get('name')} {baseline.get('version')} prefix "
        f"{baseline.get('prefix_tokens')} tokens")
    summary = report.get("summary") or {}
    for key in ("records", "ignored_records", "surfaces",
                "aggregate_cache_hit_rate",
                "break_even_reads_per_write",
                "unaligned_fraction",
                "candidate_p95_latency_ms",
                "measurement_age_days"):
        if key in summary:
            lines.append(f"{key}: {summary[key]}")
    for key in ("cache_hit_rate", "cost_savings_fraction",
                 "quality_delta", "latency_ratio",
                 "output_token_ratio", "error_rate_delta"):
        if key in summary:
            value = summary[key]
            lines.append(
                f"{key}: mean {value['mean']} "
                f"interval [{value['low']}, {value['high']}] "
                f"n {value['n']}")
    for row in report.get("checks") or []:
        if row["status"] != "pass":
            lines.append(
                f"{row['status']}: {row['check']}: {row['reason']}")
    return "\n".join(lines)
