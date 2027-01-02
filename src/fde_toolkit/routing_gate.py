"""Mixture of experts routing promotion gate.

A sparse model only earns its parameter count when the router
spreads tokens across the experts it paid for. A routing change
(top k, capacity factor, scoring function, group limited routing,
load balancing) can look fine in a config diff and fail quietly
in serving: one hot expert saturates its capacity and tokens
past the cap are dropped, so answers lose the expert computation
they were routed to; a few experts take nearly every token while
the rest sit resident in memory and unused; the declared expert
capacity does not match the capacity factor arithmetic, so the
drop rate in production is not the one the launch note priced;
router weights are left unnormalized at top k above one, so the
expert contribution scale drifts with the number of experts a
token happens to pick; or the expert parallel degree does not
divide the expert count, so the placement the memory estimate
assumed cannot be built. None of these raise an error at load
time. The model serves, latency may even improve because dropped
tokens do less work, and quality leaks in a way averages hide.

This module judges whether a candidate routing configuration may
replace the incumbent routing configuration for the same mixture
of experts model. The caller supplies the candidate identity, the
incumbent identity, the serving surfaces that will run the
configuration, and paired batch records: the same measured
batches under both configurations, with the candidate expert
assignment counts per batch, dropped assignments, and quality,
latency, output length, and success per side. The verdict is
promote only when every check passes:

- Identity: candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, and environment, and
  their configuration digests and versions must differ. The
  architecture they route over must also agree: expert count,
  shared expert count, parameters per expert, and hidden size.
  Routing evidence measured on other weights, or over a
  different expert pool, says nothing about this change.
- Routing shape: top k must sit between one and the expert
  count, must not select every expert (that is a dense model
  paying sparse bookkeeping), and must keep the active expert
  fraction under a ceiling. The scoring function must be known
  (softmax or sigmoid), and router weights must be normalized
  when top k is above one. Group limited routing must name a
  group count that divides the expert count and a groups per
  token count inside it. A load balancing mechanism must be
  declared: an auxiliary loss coefficient inside bounds, or an
  aux free bias update rate inside bounds. No balancing at all
  rejects, because nothing then pushes back on collapse.
- Capacity arithmetic: the capacity factor must sit inside a
  band whose floor is one, so capacity never plans to drop
  tokens at perfectly balanced load, and whose ceiling bounds
  the padding waste. The declared expert capacity at the
  declared reference batch size must equal the ceiling of
  capacity factor times top k times reference tokens over
  expert count. Declared total expert parameters, active
  parameters per token, active expert fraction, and dispatch
  plus combine payload bytes per token must likewise recompute
  from the declared architecture. A headline number the
  arithmetic does not support rejects, whatever its value.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, model digest, and tokenizer digest,
  must support the candidate scoring function and top k, and
  must place experts at an expert parallel degree that divides
  the expert count. Per device expert bytes, counting the
  shared experts as replicated on every device, plus the
  resident non expert bytes must fit the device memory inside
  a headroom fraction. A candidate configuration already
  resident on a surface rejects.
- Paired batch evidence: only records pinned to the candidate
  and incumbent versions in the candidate environment count,
  with configuration digests checked when present. Each record
  must account for every assignment: accepted expert counts
  plus dropped assignments must equal tokens times top k, no
  expert may accept past the capacity the declared factor
  implies for that batch size, and dropped assignments with no
  expert at capacity reject as unexplained under a uniform
  capacity. Duplicate case ids hold.
- Routing quality: the dropped assignment fraction, the load
  imbalance ratio (hottest expert over the mean, in aggregate
  and in the worst batch), the normalized entropy of the
  aggregate assignment distribution, and the dead expert
  fraction (experts taking no assignments at all) must each
  clear their bound, and the declared dropped fraction,
  imbalance ratio, normalized entropy, and dead expert
  fraction must recompute from the records within a tolerance.
- Paired outcomes: quality overall and per slice, latency
  ratio, output token ratio, and error rate delta are judged
  by interval against stated margins, so a candidate that buys
  latency by dropping tokens or collapses one slice while the
  average holds does not promote.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time, and the recorded
  rollback configuration must be the incumbent configuration.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it.

The gate cannot prove the assignment counts came from the
declared router rather than a simulator, that every layer routes
like the aggregate counts (a single collapsed layer can hide
inside a balanced total), that the quality scores are right, or
that the measured batches cover production traffic. Capacity is
checked as a uniform per expert cap; stacks that enforce
capacity per device group or per expert parallel rank can drop
tokens this arithmetic would accept, so declare counts from the
same capacity rule the stack enforces. The dispatch plus combine
payload is an upper bound that assumes every assignment crosses
a device boundary; local assignments move fewer bytes. Set the
ceilings and minimums before looking at the records.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_SCORING_FUNCTIONS = {"softmax", "sigmoid"}
_BALANCING_METHODS = {"aux_loss", "bias_update", "none"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "num_experts", "shared_experts", "params_per_expert",
    "hidden_size", "top_k", "capacity_factor", "scoring_function",
    "normalize_router_weights", "expert_groups",
    "groups_per_token", "balancing_method", "aux_loss_coefficient",
    "bias_update_rate", "bytes_per_param",
    "reference_batch_tokens", "declared_expert_capacity",
    "declared_total_expert_parameters",
    "declared_active_parameters_per_token",
    "declared_active_expert_fraction",
    "declared_dispatch_combine_bytes_per_token",
    "declared_dropped_fraction", "declared_load_imbalance_ratio",
    "declared_normalized_entropy", "declared_dead_expert_fraction",
    "measured_at", "rollback_config_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "num_experts", "shared_experts", "params_per_expert",
    "hidden_size", "top_k", "capacity_factor", "scoring_function",
}
_SURFACE_FIELDS = {
    "name", "environment", "model_digest", "tokenizer_digest",
    "supported_scoring_functions", "max_top_k_supported",
    "expert_parallel_degree", "device_memory_bytes",
    "resident_non_expert_bytes", "resident_config_digests",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "token_count", "expert_counts", "dropped_assignments",
    "candidate_score", "baseline_score", "candidate_latency_ms",
    "baseline_latency_ms", "candidate_output_tokens",
    "baseline_output_tokens", "candidate_success",
    "baseline_success",
}


@dataclass(frozen=True)
class RoutingGateThresholds:
    """Thresholds for ``evaluate_routing_promotion``.

    Defaults are starting points, not standards. Ceilings and
    minimums should be set before looking at the records.
    """

    min_records: int = 40
    min_slice_records: int = 10
    min_capacity_factor: float = 1.0
    max_capacity_factor: float = 2.5
    max_padding_fraction: float = 0.60
    max_active_expert_fraction: float = 0.25
    max_dispatch_combine_bytes_per_token: int | None = 65536
    min_aux_loss_coefficient: float = 0.0001
    max_aux_loss_coefficient: float = 0.1
    max_bias_update_rate: float = 0.01
    max_dropped_fraction: float = 0.01
    max_load_imbalance_ratio: float = 1.5
    max_batch_imbalance_ratio: float = 1.75
    min_normalized_entropy: float = 0.95
    max_dead_expert_fraction: float = 0.05
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 1.05
    max_p95_latency_ms: float | None = None
    output_token_ratio_low: float = 0.90
    output_token_ratio_high: float = 1.10
    max_error_rate_delta: float = 0.01
    declared_tolerance: float = 0.002
    declared_ratio_tolerance: float = 0.01
    max_device_memory_fraction: float = 0.95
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
            (0 < self.min_capacity_factor
             <= self.max_capacity_factor,
             "capacity factor band is empty"),
            (0 <= self.max_padding_fraction < 1,
             "max_padding_fraction must sit in [0, 1)"),
            (0 < self.max_active_expert_fraction <= 1,
             "max_active_expert_fraction must sit in (0, 1]"),
            (self.max_dispatch_combine_bytes_per_token is None
             or self.max_dispatch_combine_bytes_per_token > 0,
             "dispatch combine byte ceiling must be positive"),
            (0 <= self.min_aux_loss_coefficient
             <= self.max_aux_loss_coefficient,
             "aux loss coefficient band is empty"),
            (self.max_bias_update_rate > 0,
             "max_bias_update_rate must be positive"),
            (0 <= self.max_dropped_fraction <= 1,
             "max_dropped_fraction must sit in [0, 1]"),
            (self.max_load_imbalance_ratio >= 1,
             "max_load_imbalance_ratio must be at least 1"),
            (self.max_batch_imbalance_ratio >= 1,
             "max_batch_imbalance_ratio must be at least 1"),
            (0 <= self.min_normalized_entropy <= 1,
             "min_normalized_entropy must sit in [0, 1]"),
            (0 <= self.max_dead_expert_fraction <= 1,
             "max_dead_expert_fraction must sit in [0, 1]"),
            (self.quality_margin >= 0,
             "quality_margin must not be negative"),
            (self.slice_quality_margin >= 0,
             "slice_quality_margin must not be negative"),
            (self.max_latency_ratio > 0,
             "max_latency_ratio must be positive"),
            (self.max_p95_latency_ms is None
             or self.max_p95_latency_ms > 0,
             "max_p95_latency_ms must be positive"),
            (0 < self.output_token_ratio_low
             <= self.output_token_ratio_high,
             "output token ratio band is empty"),
            (self.max_error_rate_delta >= 0,
             "max_error_rate_delta must not be negative"),
            (self.declared_tolerance >= 0,
             "declared_tolerance must not be negative"),
            (self.declared_ratio_tolerance >= 0,
             "declared_ratio_tolerance must not be negative"),
            (0 < self.max_device_memory_fraction <= 1,
             "max_device_memory_fraction must sit in (0, 1]"),
            (0 < self.confidence < 1,
             "confidence must sit in (0, 1)"),
            (self.max_measurement_age_days >= 0,
             "max_measurement_age_days must not be negative"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @classmethod
    def from_dict(cls, data: Mapping) -> "RoutingGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown routing gate thresholds: {sorted(unknown)}")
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
                  "config_digest"):
        side[field] = _digest(record.get(field))
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 "
                "digest")
    for field in ("num_experts", "params_per_expert", "hidden_size",
                  "top_k"):
        raw = record.get(field)
        side[field] = raw if _is_int(raw) and raw > 0 else None
        if side[field] is None:
            checks.hold(
                label, f"{label} {field} must be a positive integer")
    raw = record.get("shared_experts")
    side["shared_experts"] = raw if _is_int(raw) and raw >= 0 else None
    if side["shared_experts"] is None:
        checks.hold(
            label,
            f"{label} shared_experts must be a non-negative integer")
    raw = record.get("capacity_factor")
    side["capacity_factor"] = float(raw) if _is_number(raw) else None
    if side["capacity_factor"] is None:
        checks.hold(label, f"{label} capacity_factor is missing")
    scoring = _text(record.get("scoring_function"))
    side["scoring_function"] = scoring.lower() if scoring else None
    if side["scoring_function"] is None:
        checks.hold(label, f"{label} scoring_function is missing")
    elif side["scoring_function"] not in _SCORING_FUNCTIONS:
        checks.hold(
            label,
            f"{label} scoring_function "
            f"{side['scoring_function']!r} is not a known router "
            "scoring function")
        side["scoring_function"] = None
    return side


def _check_identity(cand: dict, base: dict,
                    limits: RoutingGateThresholds,
                    checks: _Checks) -> None:
    for field in ("environment", "model_name", "model_version",
                  "model_digest", "tokenizer_digest"):
        if cand.get(field) and base.get(field):
            if cand[field] != base[field]:
                checks.reject(
                    "identity",
                    f"candidate and baseline disagree on {field}: "
                    f"{cand[field]!r} against {base[field]!r}")
            else:
                checks.ok("identity", f"{field} agrees")
    for field in ("num_experts", "shared_experts",
                  "params_per_expert", "hidden_size"):
        if cand.get(field) is not None \
                and base.get(field) is not None:
            if cand[field] != base[field]:
                checks.reject(
                    "identity",
                    f"candidate and baseline disagree on {field}: "
                    f"{cand[field]} against {base[field]}, so the "
                    "evidence routes over a different expert pool")
            else:
                checks.ok("identity", f"{field} agrees")
    if cand.get("name") and base.get("name") \
            and cand["name"] != base["name"]:
        checks.reject(
            "identity",
            "candidate and baseline name different routing "
            f"configurations: {cand['name']!r} against "
            f"{base['name']!r}")
    if cand.get("version") and base.get("version") \
            and cand["version"] == base["version"]:
        checks.reject(
            "identity",
            "candidate and baseline share a version, so the "
            "evidence cannot tell them apart")
    if cand.get("config_digest") and base.get("config_digest") \
            and cand["config_digest"] == base["config_digest"]:
        checks.reject(
            "identity",
            "candidate and baseline share a configuration digest, "
            "so nothing changed")
    if limits.required_environment and cand.get("environment") \
            and cand["environment"] != limits.required_environment:
        checks.reject(
            "identity",
            f"candidate environment {cand['environment']!r} is "
            f"not the required {limits.required_environment!r}")


def _expert_capacity(capacity_factor: float, top_k: int,
                     tokens: int, num_experts: int) -> int:
    return math.ceil(
        capacity_factor * top_k * tokens / num_experts)


def _check_shape(candidate: Mapping, cand: dict,
                 limits: RoutingGateThresholds,
                 checks: _Checks, summary: dict) -> None:
    """Routing shape and declared arithmetic, before records."""
    num_experts = cand.get("num_experts")
    shared = cand.get("shared_experts")
    top_k = cand.get("top_k")
    if num_experts is not None and num_experts < 2:
        checks.reject(
            "routing_shape",
            f"candidate num_experts {num_experts} leaves nothing "
            "to route between")
    if num_experts is not None and top_k is not None:
        if top_k > num_experts:
            checks.reject(
                "routing_shape",
                f"candidate top_k {top_k} exceeds num_experts "
                f"{num_experts}")
        elif top_k == num_experts:
            checks.reject(
                "routing_shape",
                f"candidate top_k {top_k} selects every expert, "
                "so the model is dense and pays sparse "
                "bookkeeping for nothing")
        else:
            checks.ok(
                "routing_shape",
                f"top_k {top_k} of {num_experts} experts")
    normalize = candidate.get("normalize_router_weights")
    if not isinstance(normalize, bool):
        checks.hold(
            "routing_shape",
            "candidate normalize_router_weights is missing")
    elif top_k is not None and top_k > 1 and not normalize:
        checks.reject(
            "routing_shape",
            f"candidate top_k {top_k} with unnormalized router "
            "weights, so the expert contribution scale drifts "
            "with the experts a token picks")
    elif normalize or top_k == 1:
        checks.ok(
            "routing_shape",
            "router weights normalized, or top_k is one so the "
            "single weight carries the whole contribution")
    groups = candidate.get("expert_groups")
    groups_per_token = candidate.get("groups_per_token")
    if groups is None and groups_per_token is None:
        checks.ok("routing_shape",
                  "no group limited routing declared")
    elif not _is_int(groups) or not _is_int(groups_per_token) \
            or groups < 1 or groups_per_token < 1:
        checks.hold(
            "routing_shape",
            "candidate expert_groups and groups_per_token must "
            "both be positive integers when either is declared")
    elif num_experts is not None and num_experts % groups != 0:
        checks.reject(
            "routing_shape",
            f"candidate expert_groups {groups} does not divide "
            f"num_experts {num_experts}, so groups would hold "
            "uneven expert counts")
    elif groups_per_token > groups:
        checks.reject(
            "routing_shape",
            f"candidate groups_per_token {groups_per_token} "
            f"exceeds expert_groups {groups}")
    else:
        checks.ok(
            "routing_shape",
            f"group limited routing over {groups} groups, "
            f"{groups_per_token} per token")
    balancing = _text(candidate.get("balancing_method"))
    balancing = balancing.lower() if balancing else None
    if balancing is None:
        checks.hold("balancing",
                    "candidate balancing_method is missing")
    elif balancing not in _BALANCING_METHODS:
        checks.hold(
            "balancing",
            f"candidate balancing_method {balancing!r} is not a "
            "known load balancing method")
    elif balancing == "none":
        checks.reject(
            "balancing",
            "candidate declares no load balancing, so nothing "
            "pushes back when routing collapses onto a few "
            "experts")
    elif balancing == "aux_loss":
        coefficient = candidate.get("aux_loss_coefficient")
        if not _is_number(coefficient):
            checks.hold(
                "balancing",
                "candidate aux_loss_coefficient is missing")
        elif not (limits.min_aux_loss_coefficient <= coefficient
                  <= limits.max_aux_loss_coefficient):
            checks.reject(
                "balancing",
                f"candidate aux_loss_coefficient {coefficient} "
                f"sits outside "
                f"[{limits.min_aux_loss_coefficient}, "
                f"{limits.max_aux_loss_coefficient}]")
        else:
            checks.ok("balancing",
                      "auxiliary loss coefficient inside bounds")
    else:
        rate = candidate.get("bias_update_rate")
        if not _is_number(rate):
            checks.hold("balancing",
                        "candidate bias_update_rate is missing")
        elif not (0 < rate <= limits.max_bias_update_rate):
            checks.reject(
                "balancing",
                f"candidate bias_update_rate {rate} sits outside "
                f"(0, {limits.max_bias_update_rate}], so the "
                "router bias would chase batch noise or never "
                "move")
        else:
            checks.ok("balancing",
                      "aux free bias update rate inside bounds")

    capacity_factor = cand.get("capacity_factor")
    if capacity_factor is not None:
        if capacity_factor < limits.min_capacity_factor:
            checks.reject(
                "capacity",
                f"candidate capacity_factor {capacity_factor} is "
                f"below {limits.min_capacity_factor}, so capacity "
                "plans to drop tokens even at perfectly balanced "
                "load")
        elif capacity_factor > limits.max_capacity_factor:
            checks.reject(
                "capacity",
                f"candidate capacity_factor {capacity_factor} "
                f"exceeds the ceiling "
                f"{limits.max_capacity_factor}; the padding is "
                "paid on every batch")
        else:
            checks.ok(
                "capacity",
                f"capacity factor {capacity_factor} inside its "
                "band")
        padding = 1.0 - 1.0 / capacity_factor \
            if capacity_factor > 0 else None
        if padding is not None:
            summary["padding_fraction"] = round(padding, 6)
            if padding > limits.max_padding_fraction:
                checks.reject(
                    "capacity",
                    f"capacity padding fraction {padding:.4f} "
                    f"past the ceiling "
                    f"{limits.max_padding_fraction}; most expert "
                    "slots would run empty")
    reference_tokens = candidate.get("reference_batch_tokens")
    if not _is_int(reference_tokens) or reference_tokens <= 0:
        checks.hold(
            "capacity",
            "candidate reference_batch_tokens must be a positive "
            "integer, so the declared capacity has a batch size "
            "to be checked at")
        reference_tokens = None
    if None not in (capacity_factor, top_k, num_experts,
                    reference_tokens):
        expected_capacity = _expert_capacity(
            capacity_factor, top_k, reference_tokens, num_experts)
        summary["expert_capacity_at_reference"] = expected_capacity
        declared_capacity = candidate.get(
            "declared_expert_capacity")
        if not _is_int(declared_capacity):
            checks.hold(
                "capacity",
                "candidate declared_expert_capacity is missing")
        elif declared_capacity != expected_capacity:
            checks.reject(
                "capacity",
                f"candidate declared_expert_capacity "
                f"{declared_capacity} does not match the "
                f"arithmetic ({expected_capacity} at "
                f"{reference_tokens} reference tokens), so the "
                "drop rate in production is not the one priced")
        else:
            checks.ok(
                "capacity",
                f"declared expert capacity {declared_capacity} "
                "matches the arithmetic")
    params = cand.get("params_per_expert")
    hidden = cand.get("hidden_size")
    bytes_per_param = candidate.get("bytes_per_param")
    if not _is_number(bytes_per_param) or bytes_per_param <= 0:
        checks.hold(
            "arithmetic",
            "candidate bytes_per_param must be a positive number")
        bytes_per_param = None
    cand["bytes_per_param"] = bytes_per_param
    if None not in (num_experts, shared, params):
        total_parameters = (num_experts + shared) * params
        summary["total_expert_parameters"] = total_parameters
        declared_total = candidate.get(
            "declared_total_expert_parameters")
        if not _is_int(declared_total):
            checks.hold(
                "arithmetic",
                "candidate declared_total_expert_parameters is "
                "missing")
        elif declared_total != total_parameters:
            checks.reject(
                "arithmetic",
                f"candidate declared_total_expert_parameters "
                f"{declared_total} does not match "
                f"({num_experts} routed + {shared} shared) times "
                f"{params} parameters per expert "
                f"({total_parameters})")
        else:
            checks.ok("arithmetic",
                      "declared total expert parameters match")
    if None not in (shared, top_k, params):
        active_parameters = (shared + top_k) * params
        summary["active_parameters_per_token"] = active_parameters
        declared_active = candidate.get(
            "declared_active_parameters_per_token")
        if not _is_int(declared_active):
            checks.hold(
                "arithmetic",
                "candidate declared_active_parameters_per_token "
                "is missing")
        elif declared_active != active_parameters:
            checks.reject(
                "arithmetic",
                f"candidate "
                f"declared_active_parameters_per_token "
                f"{declared_active} does not match ({shared} "
                f"shared + top_k {top_k}) times {params} "
                f"({active_parameters})")
        else:
            checks.ok("arithmetic",
                      "declared active parameters match")
    if None not in (num_experts, shared, top_k) \
            and num_experts + shared > 0:
        active_fraction = (shared + top_k) / (num_experts + shared)
        summary["active_expert_fraction"] = round(active_fraction, 6)
        declared_fraction = candidate.get(
            "declared_active_expert_fraction")
        if not _is_number(declared_fraction):
            checks.hold(
                "arithmetic",
                "candidate declared_active_expert_fraction is "
                "missing")
        elif abs(declared_fraction - active_fraction) \
                > limits.declared_tolerance:
            checks.reject(
                "arithmetic",
                f"candidate declared_active_expert_fraction "
                f"{declared_fraction} does not recompute "
                f"({active_fraction:.6f})")
        else:
            checks.ok("arithmetic",
                      "declared active expert fraction recomputes")
        if active_fraction > limits.max_active_expert_fraction:
            checks.reject(
                "arithmetic",
                f"active expert fraction {active_fraction:.4f} "
                f"past the ceiling "
                f"{limits.max_active_expert_fraction}; the sparse "
                "model activates too much of itself per token")
    if None not in (top_k, hidden, bytes_per_param):
        payload = int(round(
            2 * top_k * hidden * bytes_per_param))
        summary["dispatch_combine_bytes_per_token"] = payload
        declared_payload = candidate.get(
            "declared_dispatch_combine_bytes_per_token")
        if not _is_int(declared_payload):
            checks.hold(
                "arithmetic",
                "candidate "
                "declared_dispatch_combine_bytes_per_token is "
                "missing")
        elif declared_payload != payload:
            checks.reject(
                "arithmetic",
                f"candidate "
                f"declared_dispatch_combine_bytes_per_token "
                f"{declared_payload} does not match two ways "
                f"times top_k {top_k} times hidden size {hidden} "
                f"times {bytes_per_param} bytes ({payload})")
        else:
            checks.ok("arithmetic",
                      "declared dispatch combine payload matches")
        ceiling = limits.max_dispatch_combine_bytes_per_token
        if ceiling is not None and payload > ceiling:
            checks.reject(
                "arithmetic",
                f"dispatch combine payload {payload} bytes per "
                f"token past the ceiling {ceiling}; routing "
                "traffic would crowd out the interconnect")


def _check_surfaces(surfaces: object, cand: dict,
                    limits: RoutingGateThresholds,
                    checks: _Checks, summary: dict) -> None:
    if surfaces is None:
        checks.hold("surfaces", "serving surfaces are missing")
        return
    if not isinstance(surfaces, (list, tuple)):
        checks.hold("surfaces", "serving surfaces must be a list")
        return
    names: list[str] = []
    fractions: list[float] = []
    for surface in surfaces:
        if not isinstance(surface, Mapping):
            checks.hold("surfaces",
                        "a serving surface is not an object")
            continue
        unknown = sorted(set(surface) - _SURFACE_FIELDS)
        name = _text(surface.get("name")) or "<unnamed>"
        if unknown:
            checks.hold(
                "surfaces",
                f"surface {name} has unknown fields: {unknown}")
        names.append(name)
        for field, expected in (
                ("environment", cand.get("environment")),
                ("model_digest", cand.get("model_digest")),
                ("tokenizer_digest", cand.get("tokenizer_digest"))):
            value = (_text(surface.get(field))
                     if field == "environment"
                     else _digest(surface.get(field)))
            if value is None:
                checks.hold(
                    "surfaces",
                    f"surface {name} {field} is missing")
            elif expected and value != expected:
                checks.reject(
                    "surfaces",
                    f"surface {name} disagrees with the candidate "
                    f"on {field}")
        supported = surface.get("supported_scoring_functions")
        if not isinstance(supported, (list, tuple)) or not all(
                isinstance(v, str) for v in supported):
            checks.hold(
                "surfaces",
                f"surface {name} supported_scoring_functions is "
                "missing")
        elif cand.get("scoring_function") \
                and cand["scoring_function"] not in {
                    v.strip().lower() for v in supported}:
            checks.reject(
                "surfaces",
                f"surface {name} does not support the candidate "
                f"scoring function {cand['scoring_function']!r}")
        max_top_k = surface.get("max_top_k_supported")
        if not _is_int(max_top_k):
            checks.hold(
                "surfaces",
                f"surface {name} max_top_k_supported is missing")
        elif cand.get("top_k") is not None \
                and max_top_k < cand["top_k"]:
            checks.reject(
                "surfaces",
                f"surface {name} supports top_k at most "
                f"{max_top_k}, below the candidate "
                f"{cand['top_k']}")
        degree = surface.get("expert_parallel_degree")
        if not _is_int(degree) or degree < 1:
            checks.hold(
                "surfaces",
                f"surface {name} expert_parallel_degree must be "
                "a positive integer")
            degree = None
        elif cand.get("num_experts") is not None \
                and cand["num_experts"] % degree != 0:
            checks.reject(
                "surfaces",
                f"surface {name} expert_parallel_degree {degree} "
                f"does not divide num_experts "
                f"{cand['num_experts']}, so the placement the "
                "memory estimate assumed cannot be built")
            degree = None
        device_memory = surface.get("device_memory_bytes")
        non_expert = surface.get("resident_non_expert_bytes")
        if not _is_int(device_memory) or device_memory <= 0 \
                or not _is_int(non_expert) or non_expert < 0:
            checks.hold(
                "surfaces",
                f"surface {name} device_memory_bytes and "
                "resident_non_expert_bytes are required")
        elif degree is not None and None not in (
                cand.get("num_experts"), cand.get("shared_experts"),
                cand.get("params_per_expert"),
                cand.get("bytes_per_param")):
            experts_per_device = (
                cand["num_experts"] // degree
                + cand["shared_experts"])
            expert_bytes = int(round(
                experts_per_device * cand["params_per_expert"]
                * cand["bytes_per_param"]))
            fraction = (expert_bytes + non_expert) / device_memory
            fractions.append(fraction)
            if fraction > limits.max_device_memory_fraction:
                checks.reject(
                    "surfaces",
                    f"surface {name} resident bytes fraction "
                    f"{fraction:.4f} past the ceiling "
                    f"{limits.max_device_memory_fraction} "
                    f"({experts_per_device} experts per device "
                    "counting replicated shared experts); no "
                    "headroom remains for activations and cache")
            else:
                checks.ok(
                    "surfaces",
                    f"surface {name} resident bytes fraction "
                    f"{fraction:.4f} inside the ceiling")
        resident_raw = surface.get("resident_config_digests")
        if resident_raw is not None:
            if not isinstance(resident_raw, (list, tuple)):
                checks.hold(
                    "surfaces",
                    f"surface {name} resident_config_digests must "
                    "be a list")
            elif cand.get("config_digest") and \
                    cand["config_digest"] in {
                        _digest(v) for v in resident_raw}:
                checks.reject(
                    "surfaces",
                    f"surface {name} already runs the candidate "
                    "routing configuration, so promotion would "
                    "ratify a change already serving")
    if fractions:
        summary["max_device_memory_fraction"] = round(
            max(fractions), 6)
    duplicates = [name for name, count in Counter(names).items()
                  if count > 1]
    if duplicates:
        checks.hold("surfaces",
                    f"duplicate surface names: {duplicates}")
    for required in limits.required_surfaces:
        if required not in names:
            checks.hold(
                "surfaces",
                f"required surface {required!r} is missing")


def _read_records(records: object, cand: dict, base: dict,
                  checks: _Checks) -> list[dict]:
    usable: list[dict] = []
    if records is None:
        checks.hold("records", "paired batch records are missing")
        return usable
    if not isinstance(records, (list, tuple)):
        checks.hold("records",
                    "paired batch records must be a list")
        return usable
    seen: set = set()
    ignored = 0
    for record in records:
        if not isinstance(record, Mapping):
            checks.hold("records",
                        "a paired batch record is not an object")
            continue
        unknown = sorted(set(record) - _RECORD_FIELDS)
        case_id = _text(record.get("case_id"))
        label = case_id or "<unnamed>"
        if unknown:
            checks.hold(
                "records",
                f"record {label} has unknown fields: {unknown}")
            continue
        if case_id is None:
            checks.hold("records",
                        "a paired batch record has no case_id")
            continue
        if case_id in seen:
            checks.hold("records",
                        f"duplicate case id {case_id!r}")
            continue
        seen.add(case_id)
        pinned = (
            _text(record.get("candidate_version"))
            == cand.get("version")
            and _text(record.get("baseline_version"))
            == base.get("version")
            and _text(record.get("environment"))
            == cand.get("environment"))
        if not pinned:
            ignored += 1
            continue
        digest_bad = False
        for field, expected in (
                ("candidate_digest", cand.get("config_digest")),
                ("baseline_digest", base.get("config_digest"))):
            if record.get(field) is not None:
                value = _digest(record.get(field))
                if value is None or (expected
                                     and value != expected):
                    checks.reject(
                        "records",
                        f"record {label} {field} does not match "
                        "the configuration being judged")
                    digest_bad = True
        if digest_bad:
            continue
        slice_name = _text(record.get("slice"))
        token_count = record.get("token_count")
        counts = record.get("expert_counts")
        dropped = record.get("dropped_assignments")
        if slice_name is None:
            checks.hold("records",
                        f"record {label} slice is missing")
            continue
        if not _is_int(token_count) or token_count <= 0:
            checks.hold(
                "records",
                f"record {label} token_count must be a positive "
                "integer")
            continue
        if not isinstance(counts, (list, tuple)) or not all(
                _is_int(v) for v in counts):
            checks.hold(
                "records",
                f"record {label} expert_counts must be a list "
                "of integers")
            continue
        if not _is_int(dropped) or dropped < 0:
            checks.hold(
                "records",
                f"record {label} dropped_assignments must be a "
                "non-negative integer")
            continue
        numeric = {}
        bad = False
        for field in ("candidate_score", "baseline_score",
                      "candidate_latency_ms",
                      "baseline_latency_ms"):
            value = record.get(field)
            if not _is_number(value):
                checks.hold(
                    "records",
                    f"record {label} {field} must be a number")
                bad = True
            else:
                numeric[field] = float(value)
        for field in ("candidate_output_tokens",
                      "baseline_output_tokens"):
            value = record.get(field)
            if not _is_int(value) or value < 0:
                checks.hold(
                    "records",
                    f"record {label} {field} must be a "
                    "non-negative integer")
                bad = True
            else:
                numeric[field] = value
        for field in ("candidate_success", "baseline_success"):
            value = record.get(field)
            if not isinstance(value, bool):
                checks.hold(
                    "records",
                    f"record {label} {field} must be true or "
                    "false")
                bad = True
            else:
                numeric[field] = value
        if bad:
            continue
        if not (0.0 <= numeric["candidate_score"] <= 1.0) \
                or not (0.0 <= numeric["baseline_score"] <= 1.0):
            checks.reject(
                "records",
                f"record {label} score sits outside [0, 1]")
            continue
        if numeric["candidate_latency_ms"] <= 0 \
                or numeric["baseline_latency_ms"] <= 0:
            checks.hold(
                "records",
                f"record {label} latencies must be positive")
            continue
        usable.append({
            "case_id": case_id,
            "slice": slice_name,
            "token_count": token_count,
            "expert_counts": [int(v) for v in counts],
            "dropped_assignments": dropped,
            **numeric,
        })
    if ignored:
        checks.hold(
            "records",
            f"{ignored} record(s) were not pinned to the "
            "candidate and incumbent versions in the candidate "
            "environment and were ignored")
    return usable


def _interval_check(checks: _Checks, name: str, values: list,
                    confidence: float, *, low_bound=None,
                    high_bound=None, summary: dict,
                    prefix: str) -> None:
    mean, low, high = _mean_ci(values, confidence)
    summary[f"{prefix}_mean"] = round(mean, 6)
    summary[f"{prefix}_ci_low"] = round(low, 6)
    summary[f"{prefix}_ci_high"] = round(high, 6)
    if low_bound is not None:
        if low >= low_bound:
            checks.ok(name, f"{name} interval [{low:.4f}, "
                            f"{high:.4f}] clears the bound "
                            f"{low_bound:.4f}")
        elif high < low_bound:
            checks.reject(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] sits "
                f"entirely below the bound {low_bound:.4f}")
        else:
            checks.hold(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] "
                f"straddles the bound {low_bound:.4f}; more "
                "batches decide it")
    if high_bound is not None:
        if high <= high_bound:
            checks.ok(name, f"{name} interval [{low:.4f}, "
                            f"{high:.4f}] within the bound "
                            f"{high_bound:.4f}")
        elif low > high_bound:
            checks.reject(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] sits "
                f"entirely past the bound {high_bound:.4f}")
        else:
            checks.hold(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] "
                f"straddles the bound {high_bound:.4f}; more "
                "batches decide it")


def _check_records(rows: list[dict], candidate: Mapping, cand: dict,
                   limits: RoutingGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    summary["records"] = len(rows)
    if len(rows) < limits.min_records:
        checks.hold(
            "records",
            f"{len(rows)} usable paired batch records is below "
            f"the minimum {limits.min_records}")
    if not rows:
        return
    num_experts = cand.get("num_experts")
    top_k = cand.get("top_k")
    capacity_factor = cand.get("capacity_factor")
    aggregate = [0] * num_experts if num_experts else []
    attempted_total = 0
    dropped_total = 0
    worst_batch_ratio = 0.0
    accounting_bad = 0
    for row in rows:
        counts = row["expert_counts"]
        if num_experts is not None and len(counts) != num_experts:
            checks.reject(
                "accounting",
                f"record {row['case_id']} expert_counts has "
                f"{len(counts)} entries against num_experts "
                f"{num_experts}, so the telemetry cannot "
                "describe this expert pool")
            accounting_bad += 1
            continue
        if any(v < 0 for v in counts):
            checks.reject(
                "accounting",
                f"record {row['case_id']} expert_counts holds a "
                "negative assignment count")
            accounting_bad += 1
            continue
        if top_k is None:
            continue
        attempted = row["token_count"] * top_k
        accepted = sum(counts)
        if accepted + row["dropped_assignments"] != attempted:
            checks.reject(
                "accounting",
                f"record {row['case_id']} accepted {accepted} "
                f"plus dropped {row['dropped_assignments']} "
                f"does not equal token_count "
                f"{row['token_count']} times top_k {top_k} "
                f"({attempted}); assignments are unaccounted for")
            accounting_bad += 1
            continue
        if capacity_factor is not None and num_experts:
            capacity = _expert_capacity(
                capacity_factor, top_k, row["token_count"],
                num_experts)
            if counts and max(counts) > capacity:
                checks.reject(
                    "accounting",
                    f"record {row['case_id']} hottest expert "
                    f"accepted {max(counts)} past the capacity "
                    f"{capacity} the declared factor implies at "
                    f"{row['token_count']} tokens")
                accounting_bad += 1
                continue
            if row["dropped_assignments"] > 0 and counts \
                    and max(counts) < capacity:
                checks.reject(
                    "accounting",
                    f"record {row['case_id']} dropped "
                    f"{row['dropped_assignments']} assignments "
                    f"with no expert at capacity {capacity}, "
                    "which a uniform per expert cap cannot "
                    "explain")
                accounting_bad += 1
                continue
        attempted_total += attempted
        dropped_total += row["dropped_assignments"]
        for index, value in enumerate(counts):
            aggregate[index] += value
        if counts and sum(counts) > 0:
            mean_count = sum(counts) / len(counts)
            worst_batch_ratio = max(
                worst_batch_ratio, max(counts) / mean_count)
    if accounting_bad:
        summary["accounting_rejected_records"] = accounting_bad
    if attempted_total > 0 and aggregate:
        accepted_total = sum(aggregate)
        mean_count = accepted_total / len(aggregate)
        imbalance = max(aggregate) / mean_count \
            if mean_count > 0 else float("inf")
        dropped_fraction = dropped_total / attempted_total
        shares = [v / accepted_total for v in aggregate] \
            if accepted_total > 0 else [0.0] * len(aggregate)
        entropy = -sum(p * math.log(p) for p in shares if p > 0)
        normalized_entropy = entropy / math.log(len(aggregate)) \
            if len(aggregate) > 1 else 1.0
        dead_fraction = sum(
            1 for v in aggregate if v == 0) / len(aggregate)
        summary["attempted_assignments"] = attempted_total
        summary["dropped_assignments"] = dropped_total
        summary["dropped_fraction"] = round(dropped_fraction, 6)
        summary["load_imbalance_ratio"] = round(imbalance, 6)
        summary["worst_batch_imbalance_ratio"] = round(
            worst_batch_ratio, 6)
        summary["normalized_entropy"] = round(
            normalized_entropy, 6)
        summary["dead_expert_fraction"] = round(dead_fraction, 6)
        summary["hottest_expert_share"] = round(max(shares), 6)
        summary["expert_assignment_totals"] = aggregate
        for field, recomputed, tolerance in (
                ("declared_dropped_fraction", dropped_fraction,
                 limits.declared_tolerance),
                ("declared_load_imbalance_ratio", imbalance,
                 limits.declared_ratio_tolerance),
                ("declared_normalized_entropy",
                 normalized_entropy, limits.declared_tolerance),
                ("declared_dead_expert_fraction", dead_fraction,
                 limits.declared_tolerance)):
            declared = candidate.get(field)
            if not _is_number(declared):
                checks.hold(
                    "declared",
                    f"candidate {field} is missing, so the "
                    "headline number cannot be checked")
            elif abs(declared - recomputed) > tolerance:
                checks.reject(
                    "declared",
                    f"candidate {field} {declared} does not "
                    f"recompute from the batch records "
                    f"({recomputed:.6f})")
            else:
                checks.ok("declared",
                          f"{field} recomputes from the records")
        if dropped_fraction > limits.max_dropped_fraction:
            checks.reject(
                "dropped",
                f"dropped assignment fraction "
                f"{dropped_fraction:.4f} past the ceiling "
                f"{limits.max_dropped_fraction}; those tokens "
                "lose the expert computation they were routed to")
        else:
            checks.ok(
                "dropped",
                f"dropped assignment fraction "
                f"{dropped_fraction:.4f} inside the ceiling")
        if imbalance > limits.max_load_imbalance_ratio:
            checks.reject(
                "load_balance",
                f"load imbalance ratio {imbalance:.4f} past the "
                f"ceiling {limits.max_load_imbalance_ratio}; the "
                "hottest expert carries far more than its share "
                "while resident capacity sits idle elsewhere")
        else:
            checks.ok(
                "load_balance",
                f"load imbalance ratio {imbalance:.4f} inside "
                "the ceiling")
        if worst_batch_ratio > limits.max_batch_imbalance_ratio:
            checks.reject(
                "load_balance",
                f"worst batch imbalance ratio "
                f"{worst_batch_ratio:.4f} past the ceiling "
                f"{limits.max_batch_imbalance_ratio}; one batch "
                "shape collapses even if the aggregate balances")
        else:
            checks.ok(
                "load_balance",
                f"worst batch imbalance ratio "
                f"{worst_batch_ratio:.4f} inside the ceiling")
        if normalized_entropy < limits.min_normalized_entropy:
            checks.reject(
                "load_balance",
                f"normalized assignment entropy "
                f"{normalized_entropy:.4f} below the floor "
                f"{limits.min_normalized_entropy}; routing "
                "concentrates on a subset of the expert pool")
        else:
            checks.ok(
                "load_balance",
                f"normalized assignment entropy "
                f"{normalized_entropy:.4f} clears the floor")
        if dead_fraction > limits.max_dead_expert_fraction:
            checks.reject(
                "load_balance",
                f"dead expert fraction {dead_fraction:.4f} past "
                f"the ceiling {limits.max_dead_expert_fraction}; "
                "those experts are resident in memory and never "
                "used")
        else:
            checks.ok(
                "load_balance",
                f"dead expert fraction {dead_fraction:.4f} "
                "inside the ceiling")

    quality = [r["candidate_score"] - r["baseline_score"]
               for r in rows]
    _interval_check(
        checks, "quality", quality, limits.confidence,
        low_bound=-limits.quality_margin, summary=summary,
        prefix="quality_delta")
    summary["candidate_score_mean"] = round(
        sum(r["candidate_score"] for r in rows) / len(rows), 6)
    summary["baseline_score_mean"] = round(
        sum(r["baseline_score"] for r in rows) / len(rows), 6)
    slices: dict[str, list[dict]] = {}
    for row in rows:
        slices.setdefault(row["slice"], []).append(row)
    summary["slices"] = {
        name: len(group) for name, group in sorted(slices.items())}
    for name in limits.required_slices:
        if name not in slices:
            checks.hold(
                "slice_quality",
                f"required slice {name!r} has no pinned records; "
                "a missing slice cannot hide behind the average")
    for name, group in sorted(slices.items()):
        if len(group) < limits.min_slice_records:
            checks.hold(
                "slice_quality",
                f"slice {name!r} has {len(group)} records, below "
                f"the slice minimum {limits.min_slice_records}; "
                "it passes unjudged or not at all")
            continue
        diffs = [r["candidate_score"] - r["baseline_score"]
                 for r in group]
        mean, low, high = _mean_ci(diffs, limits.confidence)
        bound = -limits.slice_quality_margin
        if low >= bound:
            checks.ok(
                "slice_quality",
                f"slice {name!r} quality interval [{low:.4f}, "
                f"{high:.4f}] clears the bound {bound:.4f}")
        elif high < bound:
            checks.reject(
                "slice_quality",
                f"slice {name!r} quality interval [{low:.4f}, "
                f"{high:.4f}] sits entirely below the bound "
                f"{bound:.4f}; the average hid a collapsing slice")
        else:
            checks.hold(
                "slice_quality",
                f"slice {name!r} quality interval [{low:.4f}, "
                f"{high:.4f}] straddles the bound {bound:.4f}")
    latency_ratios = [
        r["candidate_latency_ms"] / r["baseline_latency_ms"]
        for r in rows]
    _interval_check(
        checks, "latency_ratio", latency_ratios, limits.confidence,
        high_bound=limits.max_latency_ratio, summary=summary,
        prefix="latency_ratio")
    p95 = _percentile(
        [r["candidate_latency_ms"] for r in rows], 0.95)
    summary["candidate_p95_latency_ms"] = round(p95, 3)
    summary["baseline_p95_latency_ms"] = round(
        _percentile([r["baseline_latency_ms"] for r in rows], 0.95),
        3)
    if limits.max_p95_latency_ms is not None:
        if p95 > limits.max_p95_latency_ms:
            checks.reject(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms exceeds the "
                f"budget {limits.max_p95_latency_ms} ms even if "
                "the mean ratio looks fine")
        else:
            checks.ok(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms within the "
                f"budget {limits.max_p95_latency_ms} ms")
    token_ratios = [
        r["candidate_output_tokens"] / r["baseline_output_tokens"]
        for r in rows if r["baseline_output_tokens"] > 0]
    if len(token_ratios) < len(rows):
        checks.hold(
            "output_tokens",
            "some pinned records have zero baseline output "
            "tokens; the output length ratio cannot be judged "
            "on them")
    if token_ratios:
        mean, low, high = _mean_ci(token_ratios, limits.confidence)
        summary["output_token_ratio_mean"] = round(mean, 6)
        summary["output_token_ratio_ci_low"] = round(low, 6)
        summary["output_token_ratio_ci_high"] = round(high, 6)
        if low >= limits.output_token_ratio_low \
                and high <= limits.output_token_ratio_high:
            checks.ok(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] inside the band")
        elif high < limits.output_token_ratio_low \
                or low > limits.output_token_ratio_high:
            checks.reject(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] sits outside the band "
                f"[{limits.output_token_ratio_low}, "
                f"{limits.output_token_ratio_high}]")
        else:
            checks.hold(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] straddles the band edge")
    error_deltas = [
        float((0 if r["candidate_success"] else 1)
              - (0 if r["baseline_success"] else 1))
        for r in rows]
    _interval_check(
        checks, "error_rate", error_deltas, limits.confidence,
        high_bound=limits.max_error_rate_delta, summary=summary,
        prefix="error_rate_delta")


def evaluate_routing_promotion(
        candidate: Mapping | None = None,
        baseline: Mapping | None = None,
        surfaces: Sequence[Mapping] | None = None,
        records: Sequence[Mapping] | None = None,
        evaluated_at: str | None = None,
        thresholds: RoutingGateThresholds | Mapping | None = None,
) -> dict:
    """Judge a candidate routing configuration against the incumbent.

    Returns a report dict with ``verdict`` (promote, hold, or
    reject), ``reasons`` naming every hold and reject, per check
    rows, and a ``summary`` with the recomputed capacity and
    parameter arithmetic, aggregate assignment distribution,
    dropped fraction, imbalance and entropy measures, and paired
    outcome intervals when records were usable.
    """
    if thresholds is None:
        limits = RoutingGateThresholds()
    elif isinstance(thresholds, Mapping):
        limits = RoutingGateThresholds.from_dict(thresholds)
    else:
        limits = thresholds
    checks = _Checks()
    summary: dict = {}
    cand_raw = candidate if isinstance(candidate, Mapping) else {}
    cand = _read_side(candidate, "candidate", _CANDIDATE_FIELDS,
                      checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS,
                      checks)
    _check_identity(cand, base, limits, checks)
    _check_shape(cand_raw, cand, limits, checks, summary)
    _check_surfaces(surfaces, cand, limits, checks, summary)

    rollback = _digest(cand_raw.get("rollback_config_digest"))
    if rollback is None:
        checks.hold("rollback",
                    "candidate rollback_config_digest is missing")
    elif base.get("config_digest") \
            and rollback != base["config_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback configuration is not the incumbent "
            "configuration the evidence compares against")
    elif base.get("config_digest"):
        checks.ok("rollback",
                  "rollback configuration is the incumbent")

    rows = _read_records(records, cand, base, checks)
    _check_records(rows, cand_raw, cand, limits, checks, summary)

    evaluated = _parse_time(evaluated_at)
    measured = _parse_time(cand_raw.get("measured_at"))
    if evaluated is None:
        checks.hold("recency", "evaluated_at is missing or not "
                               "an ISO 8601 time")
    if measured is None:
        checks.hold("recency",
                    "candidate measured_at is missing")
    if evaluated is not None and measured is not None:
        age_days = (evaluated - measured).total_seconds() / 86400
        summary["measurement_age_days"] = round(age_days, 3)
        if age_days < 0:
            checks.hold("recency",
                        "candidate measured_at is in the future")
        elif age_days > limits.max_measurement_age_days:
            checks.hold(
                "recency",
                f"measurement is {age_days:.1f} days old, past "
                f"the maximum {limits.max_measurement_age_days}")
        else:
            checks.ok(
                "recency",
                f"measurement is {age_days:.1f} days old, inside "
                "the maximum age")
    summary["candidate"] = {
        key: cand.get(key) for key in
        ("name", "version", "environment", "num_experts", "top_k",
         "capacity_factor", "scoring_function")}
    summary["baseline"] = {
        key: base.get(key) for key in
        ("name", "version", "top_k", "capacity_factor",
         "scoring_function")}
    statuses = {row["status"] for row in checks.rows}
    if "reject" in statuses:
        verdict = "reject"
    elif "hold" in statuses:
        verdict = "hold"
    else:
        verdict = "promote"
    reasons = [row["reason"] for row in checks.rows
               if row["status"] != "pass"]
    return {
        "verdict": verdict,
        "reasons": reasons,
        "checks": checks.rows,
        "summary": summary,
        "thresholds": limits.to_dict(),
    }


def format_routing_gate(report: Mapping) -> str:
    """Render a routing gate report as plain text lines."""
    summary = report.get("summary", {})
    lines = [f"routing gate: {report.get('verdict', 'unknown')}"]
    cand = summary.get("candidate", {})
    base = summary.get("baseline", {})
    if cand.get("name"):
        lines.append(
            f"  candidate: {cand.get('name')} "
            f"{cand.get('version')} (top_k {cand.get('top_k')} "
            f"of {cand.get('num_experts')} experts, capacity "
            f"factor {cand.get('capacity_factor')}, "
            f"{cand.get('scoring_function')}) vs baseline "
            f"{base.get('name')} {base.get('version')} (top_k "
            f"{base.get('top_k')}, capacity factor "
            f"{base.get('capacity_factor')})")
    for key, label in (
            ("expert_capacity_at_reference",
             "expert capacity at reference batch"),
            ("active_expert_fraction", "active expert fraction"),
            ("dispatch_combine_bytes_per_token",
             "dispatch combine bytes per token"),
            ("dropped_fraction", "dropped assignment fraction"),
            ("load_imbalance_ratio", "load imbalance ratio"),
            ("worst_batch_imbalance_ratio",
             "worst batch imbalance ratio"),
            ("normalized_entropy", "normalized assignment entropy"),
            ("dead_expert_fraction", "dead expert fraction"),
            ("quality_delta_mean", "quality delta mean"),
            ("latency_ratio_mean", "latency ratio mean"),
            ("candidate_p95_latency_ms",
             "candidate p95 latency ms"),
            ("output_token_ratio_mean", "output token ratio mean"),
            ("error_rate_delta_mean", "error rate delta mean"),
            ("records", "pinned batch records")):
        if summary.get(key) is not None:
            lines.append(f"  {label}: {summary[key]}")
    for row in report.get("checks", []):
        if row["status"] != "pass":
            lines.append(
                f"  [{row['status']}] {row['check']}: "
                f"{row['reason']}")
    return "\n".join(lines)
