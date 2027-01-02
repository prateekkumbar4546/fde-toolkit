"""Continuous batching scheduler promotion gate.

A scheduler configuration change looks like three numbers in a
serving config: how many sequences may run at once, how many
tokens one step may process, and what fraction of GPU memory the
engine may claim. Each number can quietly stop describing the
deployment. The batched token budget may sit below the sequence
cap, so a decode step cannot give every running sequence its one
token and the advertised concurrency is never reached. Without
chunked prefill, the budget may sit below the longest prompt, so
that prompt can never be prefilled in one step. With chunked
prefill, the prefill chunk may eat the whole budget, so running
sequences stall behind every long prompt. The memory fraction
may leave nothing for the KV cache once weights and activation
reserve are subtracted, or the declared KV capacity may not be
the capacity that arithmetic implies, so admission is planned
against blocks that do not exist. The sequence cap times a
typical sequence length may overcommit the usable cache many
times over, so the engine spends its life preempting instead of
decoding. Swap preemption may be configured with less swap space
than one full length sequence needs. Priority scheduling without
aging may starve low priority traffic forever. And the throughput
gain in a launch note may not match the paired records, because
peak running sequences cannot exceed the sequence cap, peak
batched tokens cannot exceed the token budget, resident KV tokens
cannot exceed the usable cache, and queue wait cannot exceed
time to first token. None of these raise an error at load time;
the deployment just serves slower, preempts, or starves a slice
while the config claims a speedup.

This module judges whether a candidate continuous batching
scheduler configuration may replace the incumbent configuration
for the same model. The caller supplies the candidate identity,
the incumbent identity, the serving surfaces that will run the
configuration, and paired records: the same cases run under each
configuration, with a score, a latency, an output token count,
and a success flag per side, plus the candidate scheduler
measurements (prompt tokens, peak running sequences, peak
batched tokens in one step, peak resident KV tokens and blocks,
preemption count, time to first token and queue wait per side,
and system throughput per side). The verdict is promote only
when every check passes:

- Identity: candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, environment, and
  maximum model length, and their configuration digests must
  differ. A disagreement is reject, not a warning: scheduler
  evidence measured under other weights or another context
  length says nothing about this deployment.
- Step arithmetic: the batched token budget must cover one
  decode token for every sequence the cap admits. Without
  chunked prefill, the budget must cover the longest declared
  prompt, because a prompt that does not fit in one step is
  never prefilled. With chunked prefill, the prefill chunk cap
  must leave room in the budget for one decode token per
  running sequence, because prefill must not stall decode. The
  longest prompt plus the longest output must fit the maximum
  model length, or admitted requests are truncated by
  construction. The block size must be a power of two no larger
  than the maximum model length.
- KV capacity arithmetic: the memory fraction times total GPU
  memory, minus model weights and activation reserve, divided
  by the KV bytes per token, is the cache capacity in tokens.
  A non-positive remainder rejects, because there is no cache.
  The declared capacity must match the recomputed capacity
  within a stated tolerance, and the declared block count must
  be exactly the whole blocks that capacity holds, because
  admission planned against invented blocks preempts. The
  usable capacity after the watermark must hold at least a
  stated fraction of the sequence cap at full length, and the
  sequence cap times the declared p95 sequence length must not
  overcommit usable capacity past a stated ratio. The memory
  fraction must sit under a stated ceiling, and the watermark
  under its own, because both reserve memory the records never
  see.
- Preemption and fairness configuration: the preemption mode
  must be named and known; swap preemption requires swap space
  for at least one full length sequence. The scheduling policy
  must be named and known; priority scheduling requires an
  aging bound under a stated ceiling, because priority without
  aging is starvation with a config name.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, model digest, and tokenizer digest,
  must state that it supports continuous batching, must accept
  the candidate sequence cap and batched token budget within
  its stated maxima, must list the candidate block size as
  supported, and must carry at least the GPU memory the
  capacity arithmetic assumed. A candidate configuration
  already resident on a surface rejects. Required surfaces can
  be named so a missing surface cannot hide.
- Paired evidence: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  configuration digests checked when present; a digest
  disagreement is reject, because it exercised a different
  configuration than the one being judged. Records of another
  version or environment are reported and ignored. Duplicate
  case ids hold.
- Scheduler accounting: peak running sequences cannot exceed
  the sequence cap, peak batched tokens cannot exceed the token
  budget, prompt plus output cannot exceed the maximum model
  length, peak resident KV tokens cannot exceed usable
  capacity, resident blocks cannot exceed the block count, the
  resident blocks must hold the resident tokens, and they
  cannot exceed one partial block per running sequence past
  the packed count. Queue wait cannot exceed time to first
  token, and time to first token cannot exceed total latency.
  A declared throughput gain must match the mean throughput
  ratio in the records within a stated tolerance.
- Throughput, latency, quality, and output: the per record
  throughput ratio is judged by a confidence interval against a
  stated floor above one by default, because a scheduler change
  that does not raise throughput has no reason to promote. The
  paired latency ratio, time to first token ratio, and queue
  wait ratio intervals must sit at or below stated ceilings,
  with optional absolute p95 budgets, and the per slice latency
  ratio must clear its own ceiling so one slice cannot be
  starved to buy the average. The preemption count per record
  interval must sit at or below its ceiling. The paired score
  difference is judged against a non-inferiority margin,
  overall and per slice; correct scheduling should keep quality
  near identical, so a collapse means preemption or chunking is
  corrupting output. The paired output token ratio interval
  must sit inside a band, and the paired error rate difference
  interval must sit at or below its margin.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time; stale or future
  dated evidence holds. The recorded rollback configuration
  must be the incumbent configuration, so promotion never
  strands the deployment without the configuration the evidence
  compares against.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it, because a starved slice should not wait for a
missing surface list before anyone hears about it.

The gate cannot prove the serving stack enforced the declared
caps rather than merely recording them, that the KV bytes per
token describe the attention layout actually loaded, that peak
measurements were sampled at the true peak, or that the eval
slices and load shape cover production traffic. Capacity is
judged as declared arithmetic over declared bytes; the gate
does not know what else shares the GPU. Scores are judged as
supplied on a zero to one scale. Set the margins and minimums
before looking at the records: adding cases until an interval
passes spends the confidence the interval claims.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_POLICIES = {"fcfs", "priority"}
_PREEMPTION_MODES = {"recompute", "swap"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "max_num_seqs", "max_num_batched_tokens", "max_model_len",
    "max_prompt_tokens", "max_output_tokens", "block_size_tokens",
    "chunked_prefill", "max_prefill_tokens_per_step",
    "scheduling_policy", "priority_aging_seconds",
    "preemption_mode", "swap_space_bytes",
    "gpu_memory_utilization", "gpu_total_bytes",
    "model_weights_bytes", "activation_reserve_bytes",
    "kv_bytes_per_token", "declared_kv_capacity_tokens",
    "declared_num_gpu_blocks", "watermark_fraction",
    "p95_sequence_tokens", "declared_throughput_gain_fraction",
    "measured_at", "rollback_config_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "max_num_seqs", "max_num_batched_tokens", "max_model_len",
    "block_size_tokens",
}
_SURFACE_FIELDS = {
    "name", "environment", "model_digest", "tokenizer_digest",
    "supports_continuous_batching", "max_num_seqs_supported",
    "max_num_batched_tokens_supported", "supported_block_sizes",
    "gpu_memory_bytes", "resident_config_digests",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "baseline_score", "candidate_score", "baseline_latency_ms",
    "candidate_latency_ms", "baseline_output_tokens",
    "candidate_output_tokens", "baseline_success",
    "candidate_success", "prompt_tokens", "peak_running_seqs",
    "peak_batched_tokens", "peak_kv_resident_tokens",
    "peak_kv_blocks", "preemptions", "baseline_ttft_ms",
    "candidate_ttft_ms", "baseline_queue_wait_ms",
    "candidate_queue_wait_ms",
    "baseline_throughput_tokens_per_second",
    "candidate_throughput_tokens_per_second",
}


@dataclass(frozen=True)
class SchedulerGateThresholds:
    """Thresholds for ``evaluate_scheduler_promotion``.

    Defaults are starting points, not standards. Margins and
    minimums should be set before looking at the records.
    """

    min_records: int = 30
    min_slice_records: int = 10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    min_throughput_ratio: float = 1.05
    throughput_gain_tolerance: float = 0.05
    max_latency_ratio: float = 1.05
    slice_max_latency_ratio: float = 1.10
    max_ttft_ratio: float = 1.0
    max_queue_wait_ratio: float = 1.0
    max_p95_latency_ms: float | None = None
    max_p95_ttft_ms: float | None = None
    max_preemptions_per_record: float = 0.10
    max_gpu_memory_utilization: float = 0.95
    max_watermark_fraction: float = 0.10
    capacity_tolerance_fraction: float = 0.01
    min_guaranteed_full_length_fraction: float = 0.05
    max_overcommit_ratio: float = 2.0
    max_priority_aging_seconds: float = 300.0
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
            (self.min_throughput_ratio > 0,
             "min_throughput_ratio must be positive"),
            (0 <= self.throughput_gain_tolerance <= 1,
             "throughput_gain_tolerance must sit in [0, 1]"),
            (self.max_latency_ratio > 0,
             "max_latency_ratio must be positive"),
            (self.slice_max_latency_ratio > 0,
             "slice_max_latency_ratio must be positive"),
            (self.max_ttft_ratio > 0,
             "max_ttft_ratio must be positive"),
            (self.max_queue_wait_ratio > 0,
             "max_queue_wait_ratio must be positive"),
            (self.max_p95_latency_ms is None
             or self.max_p95_latency_ms > 0,
             "max_p95_latency_ms must be positive"),
            (self.max_p95_ttft_ms is None
             or self.max_p95_ttft_ms > 0,
             "max_p95_ttft_ms must be positive"),
            (self.max_preemptions_per_record >= 0,
             "max_preemptions_per_record must not be negative"),
            (0 < self.max_gpu_memory_utilization <= 1,
             "max_gpu_memory_utilization must sit in (0, 1]"),
            (0 <= self.max_watermark_fraction < 1,
             "max_watermark_fraction must sit in [0, 1)"),
            (0 <= self.capacity_tolerance_fraction <= 1,
             "capacity_tolerance_fraction must sit in [0, 1]"),
            (0 <= self.min_guaranteed_full_length_fraction <= 1,
             "min_guaranteed_full_length_fraction must sit "
             "in [0, 1]"),
            (self.max_overcommit_ratio > 0,
             "max_overcommit_ratio must be positive"),
            (self.max_priority_aging_seconds > 0,
             "max_priority_aging_seconds must be positive"),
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
    def from_dict(cls, data: Mapping) -> "SchedulerGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown scheduler gate thresholds: "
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
                  "config_digest"):
        side[field] = _digest(record.get(field))
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 "
                "digest")
    for field in ("max_num_seqs", "max_num_batched_tokens",
                  "max_model_len", "block_size_tokens"):
        side[field] = _positive_int(record, field, label, checks)
    return side


def _read_candidate(record: object, checks: _Checks) -> dict:
    cand = _read_side(record, "candidate", _CANDIDATE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return cand
    for field in ("max_prompt_tokens", "max_output_tokens",
                  "gpu_total_bytes", "model_weights_bytes",
                  "activation_reserve_bytes", "kv_bytes_per_token",
                  "declared_kv_capacity_tokens",
                  "declared_num_gpu_blocks", "p95_sequence_tokens"):
        cand[field] = _positive_int(record, field, "candidate",
                                    checks)
    chunked = record.get("chunked_prefill")
    cand["chunked_prefill"] = (
        chunked if isinstance(chunked, bool) else None)
    if cand["chunked_prefill"] is None:
        checks.hold(
            "candidate",
            "candidate chunked_prefill must state whether long "
            "prompts are prefilled in chunks")
    chunk = record.get("max_prefill_tokens_per_step")
    cand["max_prefill_tokens_per_step"] = (
        chunk if _is_int(chunk) and chunk > 0 else None)
    if cand["chunked_prefill"] \
            and cand["max_prefill_tokens_per_step"] is None:
        checks.hold(
            "candidate",
            "chunked prefill is on but "
            "max_prefill_tokens_per_step is missing; decode "
            "starvation cannot be judged")
    policy = _text(record.get("scheduling_policy"))
    cand["scheduling_policy"] = policy.lower() if policy else None
    if cand["scheduling_policy"] is None:
        checks.hold(
            "candidate",
            "candidate scheduling_policy is missing; the gate "
            "must know how waiting requests are ordered")
    elif cand["scheduling_policy"] not in _POLICIES:
        checks.hold(
            "candidate",
            f"candidate scheduling_policy "
            f"{cand['scheduling_policy']!r} is not known; use "
            "fcfs or priority")
    aging = record.get("priority_aging_seconds")
    cand["priority_aging_seconds"] = (
        float(aging) if _is_number(aging) and aging > 0 else None)
    if cand["scheduling_policy"] == "priority" \
            and cand["priority_aging_seconds"] is None:
        checks.hold(
            "candidate",
            "priority scheduling without a stated "
            "priority_aging_seconds; starvation cannot be "
            "judged")
    mode = _text(record.get("preemption_mode"))
    cand["preemption_mode"] = mode.lower() if mode else None
    if cand["preemption_mode"] is None:
        checks.hold(
            "candidate",
            "candidate preemption_mode is missing; the gate "
            "must know what happens when the cache fills")
    elif cand["preemption_mode"] not in _PREEMPTION_MODES:
        checks.hold(
            "candidate",
            f"candidate preemption_mode "
            f"{cand['preemption_mode']!r} is not known; use "
            "recompute or swap")
    swap = record.get("swap_space_bytes")
    cand["swap_space_bytes"] = (
        swap if _is_int(swap) and swap >= 0 else None)
    if cand["preemption_mode"] == "swap" \
            and cand["swap_space_bytes"] is None:
        checks.hold(
            "candidate",
            "swap preemption without a stated swap_space_bytes; "
            "the swap cannot be judged")
    util = record.get("gpu_memory_utilization")
    cand["gpu_memory_utilization"] = (
        float(util) if _is_number(util) and 0 < util <= 1
        else None)
    if cand["gpu_memory_utilization"] is None:
        checks.hold(
            "candidate",
            "candidate gpu_memory_utilization must sit in (0, 1]")
    watermark = record.get("watermark_fraction")
    cand["watermark_fraction"] = (
        float(watermark)
        if _is_number(watermark) and 0 <= watermark < 1 else None)
    if cand["watermark_fraction"] is None:
        checks.hold(
            "candidate",
            "candidate watermark_fraction must sit in [0, 1); "
            "usable capacity cannot be judged without it")
    declared = record.get("declared_throughput_gain_fraction")
    cand["declared_throughput_gain_fraction"] = (
        float(declared) if _is_number(declared) else None)
    if declared is not None \
            and cand["declared_throughput_gain_fraction"] is None:
        checks.hold(
            "candidate",
            "declared_throughput_gain_fraction must be a number")
    cand["measured_at"] = _parse_time(record.get("measured_at"))
    if cand["measured_at"] is None:
        checks.hold(
            "candidate",
            "candidate measured_at is missing or not ISO 8601")
    rollback = record.get("rollback_config_digest")
    cand["rollback_config_digest"] = _digest(rollback)
    if rollback is None:
        checks.hold(
            "rollback",
            "no rollback configuration recorded; promotion "
            "would strand the deployment without the incumbent "
            "to return to")
    elif cand["rollback_config_digest"] is None:
        checks.hold(
            "rollback",
            "rollback_config_digest is not a SHA-256 digest")
    return cand


def _check_identity(cand: dict, base: dict,
                    thresholds: SchedulerGateThresholds,
                    checks: _Checks) -> None:
    for field in ("model_name", "model_version", "model_digest",
                  "tokenizer_digest", "environment",
                  "max_model_len"):
        left, right = cand.get(field), base.get(field)
        if left is not None and right is not None and left != right:
            checks.reject(
                "identity",
                f"candidate and incumbent disagree on {field}: "
                f"{left!r} vs {right!r}; the scheduler evidence "
                "was measured under a different deployment than "
                "it would serve")
    if cand.get("config_digest") and base.get("config_digest") \
            and cand["config_digest"] == base["config_digest"]:
        checks.reject(
            "identity",
            "candidate and incumbent config digests are "
            "identical; there is no new configuration to promote")
    if cand.get("name") and cand.get("version") \
            and cand["name"] == base.get("name") \
            and cand["version"] == base.get("version"):
        checks.reject(
            "identity",
            "candidate carries the incumbent name and version; "
            "two different configurations under one version "
            "string cannot be told apart in serving or in "
            "records")
    if thresholds.required_environment is not None \
            and cand.get("environment") is not None \
            and cand["environment"] \
            != thresholds.required_environment:
        checks.reject(
            "environment",
            f"candidate environment {cand['environment']!r} is "
            f"not the required "
            f"{thresholds.required_environment!r}")
    rollback = cand.get("rollback_config_digest")
    if rollback and base.get("config_digest") \
            and rollback != base["config_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback configuration is not the "
            "incumbent configuration; promotion would not return "
            "to the configuration the evidence compares against")


def _check_configuration(cand: dict,
                         thresholds: SchedulerGateThresholds,
                         checks: _Checks, summary: dict) -> None:
    seqs = cand.get("max_num_seqs")
    budget = cand.get("max_num_batched_tokens")
    model_len = cand.get("max_model_len")
    block = cand.get("block_size_tokens")
    if seqs and budget and budget < seqs:
        checks.reject(
            "step_arithmetic",
            f"batched token budget {budget} sits below the "
            f"sequence cap {seqs}; a decode step cannot give "
            "every running sequence its one token, so the "
            "advertised concurrency is never reached")
    if block and (block & (block - 1)) != 0:
        checks.reject(
            "block_size",
            f"block size {block} is not a power of two; block "
            "accounting in serving stacks assumes it is")
    if block and model_len and block > model_len:
        checks.reject(
            "block_size",
            f"block size {block} exceeds the maximum model "
            f"length {model_len}; one sequence cannot fill one "
            "block")
    prompt = cand.get("max_prompt_tokens")
    output = cand.get("max_output_tokens")
    if prompt and output and model_len \
            and prompt + output > model_len:
        checks.reject(
            "context_fit",
            f"longest prompt {prompt} plus longest output "
            f"{output} exceeds the maximum model length "
            f"{model_len}; admitted requests are truncated by "
            "construction")
    if cand.get("chunked_prefill") is False and prompt and budget \
            and budget < prompt:
        checks.reject(
            "prefill_fit",
            f"chunked prefill is off and the batched token "
            f"budget {budget} sits below the longest prompt "
            f"{prompt}; that prompt can never be prefilled in "
            "one step")
    chunk = cand.get("max_prefill_tokens_per_step")
    if cand.get("chunked_prefill") and chunk and budget and seqs:
        if chunk > budget - seqs:
            checks.reject(
                "prefill_chunk",
                f"prefill chunk cap {chunk} leaves "
                f"{budget - chunk} tokens of the {budget} token "
                f"budget for decode, below one token for each "
                f"of {seqs} running sequences; long prompts "
                "stall decode")
        else:
            checks.ok(
                "prefill_chunk",
                f"prefill chunk cap {chunk} leaves "
                f"{budget - chunk} decode tokens in a "
                f"{budget} token step")
        if prompt:
            summary["prefill_steps_for_longest_prompt"] = -(
                -prompt // chunk)
    util = cand.get("gpu_memory_utilization")
    if util is not None \
            and util > thresholds.max_gpu_memory_utilization:
        checks.reject(
            "memory_utilization",
            f"gpu_memory_utilization {util} exceeds the ceiling "
            f"{thresholds.max_gpu_memory_utilization}; the "
            "engine would claim memory other work on the GPU "
            "needs")
    watermark = cand.get("watermark_fraction")
    if watermark is not None \
            and watermark > thresholds.max_watermark_fraction:
        checks.reject(
            "watermark",
            f"watermark fraction {watermark} exceeds the "
            f"ceiling {thresholds.max_watermark_fraction}; that "
            "share of the cache is reserved away from admission")
    total = cand.get("gpu_total_bytes")
    weights = cand.get("model_weights_bytes")
    reserve = cand.get("activation_reserve_bytes")
    per_token = cand.get("kv_bytes_per_token")
    capacity = None
    usable = None
    blocks = None
    if None not in (util, total, weights, reserve, per_token):
        budget_bytes = util * total - weights - reserve
        if budget_bytes <= 0:
            checks.reject(
                "kv_capacity",
                "memory fraction times total GPU memory minus "
                "weights and activation reserve leaves nothing "
                "for the KV cache; there is no cache to admit "
                "into")
        else:
            capacity = int(budget_bytes // per_token)
            summary["recomputed_kv_capacity_tokens"] = capacity
            declared = cand.get("declared_kv_capacity_tokens")
            if declared and abs(declared - capacity) \
                    > thresholds.capacity_tolerance_fraction \
                    * capacity:
                checks.reject(
                    "kv_capacity",
                    f"declared KV capacity {declared} tokens "
                    f"does not match the {capacity} tokens the "
                    "memory arithmetic implies within the "
                    "tolerance "
                    f"{thresholds.capacity_tolerance_fraction}; "
                    "admission would be planned against blocks "
                    "that do not exist")
            if block:
                blocks = capacity // block
                summary["recomputed_num_gpu_blocks"] = blocks
                declared_blocks = cand.get(
                    "declared_num_gpu_blocks")
                if declared_blocks is not None \
                        and declared_blocks != blocks:
                    checks.reject(
                        "kv_capacity",
                        f"declared block count "
                        f"{declared_blocks} is not the {blocks} "
                        f"whole {block} token blocks the "
                        f"{capacity} token capacity holds")
            if watermark is not None:
                usable = int(capacity * (1 - watermark))
                if block:
                    usable = (usable // block) * block
                summary["usable_kv_capacity_tokens"] = usable
    cand["_capacity_tokens"] = capacity
    cand["_usable_capacity_tokens"] = usable
    cand["_num_blocks"] = blocks
    if usable is not None and model_len and seqs:
        guaranteed = usable // model_len
        summary["guaranteed_full_length_seqs"] = guaranteed
        fraction = guaranteed / seqs
        summary["guaranteed_full_length_fraction"] = round(
            fraction, 6)
        if fraction \
                < thresholds.min_guaranteed_full_length_fraction:
            checks.reject(
                "admission_guarantee",
                f"usable capacity {usable} tokens holds "
                f"{guaranteed} full length sequences, "
                f"{fraction:.3f} of the {seqs} sequence cap, "
                "below the guaranteed fraction "
                f"{thresholds.min_guaranteed_full_length_fraction}"
                "; the cap advertises concurrency the cache "
                "cannot back")
        p95 = cand.get("p95_sequence_tokens")
        if p95:
            overcommit = seqs * p95 / usable if usable else None
            if overcommit is not None:
                summary["overcommit_ratio"] = round(overcommit, 6)
                if overcommit > thresholds.max_overcommit_ratio:
                    checks.reject(
                        "overcommit",
                        f"sequence cap {seqs} times p95 sequence "
                        f"length {p95} overcommits usable "
                        f"capacity {usable} tokens by "
                        f"{overcommit:.2f} times, past the "
                        f"ceiling "
                        f"{thresholds.max_overcommit_ratio}; the "
                        "engine would spend its life preempting")
                else:
                    checks.ok(
                        "overcommit",
                        f"overcommit ratio {overcommit:.3f} "
                        "inside its ceiling")
    if cand.get("preemption_mode") == "swap":
        swap = cand.get("swap_space_bytes")
        if swap is not None and model_len and per_token:
            needed = model_len * per_token
            summary["swap_bytes_for_one_full_length_seq"] = needed
            if swap < needed:
                checks.reject(
                    "preemption",
                    f"swap space {swap} bytes cannot hold one "
                    f"full length sequence of {model_len} tokens "
                    f"at {per_token} KV bytes per token "
                    f"({needed} bytes); swap preemption would "
                    "fail when it is needed")
    if cand.get("scheduling_policy") == "priority":
        aging = cand.get("priority_aging_seconds")
        if aging is not None \
                and aging > thresholds.max_priority_aging_seconds:
            checks.reject(
                "fairness",
                f"priority aging bound {aging} seconds exceeds "
                f"the ceiling "
                f"{thresholds.max_priority_aging_seconds}; low "
                "priority traffic can starve that long behind "
                "new arrivals")


def _check_surfaces(surfaces: object, cand: dict,
                    thresholds: SchedulerGateThresholds,
                    checks: _Checks, summary: dict) -> None:
    if surfaces is None:
        checks.hold(
            "surfaces",
            "no serving surfaces declared; promotion cannot be "
            "checked against the surfaces that must run the "
            "configuration")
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
                    f"on {field}; it would run the configuration "
                    "for a different deployment than the one "
                    "promoted")
        supports = surface.get("supports_continuous_batching")
        if not isinstance(supports, bool):
            checks.hold(
                "surfaces",
                f"surface {name} must state whether it supports "
                "continuous batching")
        elif not supports:
            checks.reject(
                "surfaces",
                f"surface {name} does not support continuous "
                "batching; promotion would leave it on the "
                "incumbent schedule")
        for field, cand_field in (
                ("max_num_seqs_supported", "max_num_seqs"),
                ("max_num_batched_tokens_supported",
                 "max_num_batched_tokens")):
            cap = surface.get(field)
            if not (_is_int(cap) and cap > 0):
                checks.hold(
                    "surfaces",
                    f"surface {name} {field} must be a positive "
                    "integer")
            elif cand.get(cand_field) and cand[cand_field] > cap:
                checks.reject(
                    "surfaces",
                    f"surface {name} supports {field} up to "
                    f"{cap}, below the candidate "
                    f"{cand[cand_field]}")
        block_sizes = surface.get("supported_block_sizes")
        if not isinstance(block_sizes, Sequence) \
                or isinstance(block_sizes, (str, bytes)) \
                or not block_sizes:
            checks.hold(
                "surfaces",
                f"surface {name} supported_block_sizes must be "
                "a non-empty list")
        elif cand.get("block_size_tokens") \
                and cand["block_size_tokens"] not in block_sizes:
            checks.reject(
                "surfaces",
                f"surface {name} does not support block size "
                f"{cand['block_size_tokens']}; it supports "
                f"{list(block_sizes)}")
        gpu = surface.get("gpu_memory_bytes")
        if not (_is_int(gpu) and gpu > 0):
            checks.hold(
                "surfaces",
                f"surface {name} gpu_memory_bytes must be a "
                "positive integer")
        elif cand.get("gpu_total_bytes") \
                and gpu < cand["gpu_total_bytes"]:
            checks.reject(
                "surfaces",
                f"surface {name} carries {gpu} GPU bytes, below "
                f"the {cand['gpu_total_bytes']} bytes the "
                "capacity arithmetic assumed; its cache would "
                "be smaller than declared")
        resident = surface.get("resident_config_digests")
        if resident is not None:
            if not isinstance(resident, Sequence) \
                    or isinstance(resident, (str, bytes)):
                checks.hold(
                    "surfaces",
                    f"surface {name} resident_config_digests "
                    "must be a list")
            elif cand.get("config_digest") in [
                    _digest(item) for item in resident]:
                checks.reject(
                    "surfaces",
                    f"surface {name} already runs the candidate "
                    "configuration; the swap being judged has "
                    "already happened there")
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
            "no paired records supplied; the configuration "
            "cannot be judged without evidence")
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
            elif raw is not None and side.get("config_digest") \
                    and _digest(raw) != side["config_digest"]:
                checks.reject(
                    "records",
                    f"record {case_id} {field} disagrees with "
                    "the declared configuration; it exercised a "
                    "different configuration than the one being "
                    "judged")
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
                      "baseline_ttft_ms", "candidate_ttft_ms",
                      "baseline_throughput_tokens_per_second",
                      "candidate_throughput_tokens_per_second"):
            raw = record.get(field)
            if _is_number(raw) and raw > 0:
                row[field] = float(raw)
            else:
                valid = False
        for field in ("baseline_queue_wait_ms",
                      "candidate_queue_wait_ms"):
            raw = record.get(field)
            if _is_number(raw) and raw >= 0:
                row[field] = float(raw)
            else:
                valid = False
        for field in ("baseline_output_tokens",
                      "candidate_output_tokens", "prompt_tokens",
                      "peak_running_seqs", "peak_batched_tokens",
                      "peak_kv_resident_tokens", "peak_kv_blocks"):
            raw = record.get(field)
            if _is_int(raw) and raw > 0:
                row[field] = raw
            else:
                valid = False
        raw = record.get("preemptions")
        if _is_int(raw) and raw >= 0:
            row["preemptions"] = raw
        else:
            valid = False
        for field in ("baseline_success", "candidate_success"):
            raw = record.get(field)
            if isinstance(raw, bool):
                row[field] = raw
            else:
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


def _check_accounting(rows: list[dict], cand: dict,
                      thresholds: SchedulerGateThresholds,
                      checks: _Checks, summary: dict) -> None:
    seqs = cand.get("max_num_seqs")
    budget = cand.get("max_num_batched_tokens")
    model_len = cand.get("max_model_len")
    block = cand.get("block_size_tokens")
    usable = cand.get("_usable_capacity_tokens")
    blocks = cand.get("_num_blocks")
    problems = 0
    for row in rows:
        case = row["case_id"]

        def fail(reason: str) -> None:
            nonlocal problems
            problems += 1
            if problems <= 5:
                checks.reject("scheduler_accounting", reason)

        if seqs and row["peak_running_seqs"] > seqs:
            fail(f"record {case} peaks at "
                 f"{row['peak_running_seqs']} running sequences, "
                 f"past the sequence cap {seqs}; the records "
                 "cannot describe this configuration")
        if budget and row["peak_batched_tokens"] > budget:
            fail(f"record {case} peaks at "
                 f"{row['peak_batched_tokens']} batched tokens "
                 f"in one step, past the token budget {budget}")
        if model_len and row["prompt_tokens"] \
                + row["candidate_output_tokens"] > model_len:
            fail(f"record {case} prompt plus output exceeds "
                 f"the maximum model length {model_len}")
        if usable is not None \
                and row["peak_kv_resident_tokens"] > usable:
            fail(f"record {case} peaks at "
                 f"{row['peak_kv_resident_tokens']} resident KV "
                 f"tokens, past the usable capacity {usable} "
                 "tokens")
        if blocks is not None and row["peak_kv_blocks"] > blocks:
            fail(f"record {case} peaks at "
                 f"{row['peak_kv_blocks']} resident blocks, "
                 f"past the {blocks} blocks the capacity holds")
        if block and row["peak_kv_blocks"] * block \
                < row["peak_kv_resident_tokens"]:
            fail(f"record {case} resident blocks hold "
                 f"{row['peak_kv_blocks'] * block} tokens, below "
                 f"its {row['peak_kv_resident_tokens']} resident "
                 "KV tokens; the blocks cannot hold the state")
        if block:
            packed = -(-row["peak_kv_resident_tokens"] // block)
            if row["peak_kv_blocks"] \
                    > packed + row["peak_running_seqs"]:
                fail(f"record {case} holds "
                     f"{row['peak_kv_blocks']} blocks for "
                     f"{row['peak_kv_resident_tokens']} resident "
                     f"tokens across "
                     f"{row['peak_running_seqs']} sequences; "
                     "fragmentation past one partial block per "
                     "sequence cannot describe the cache")
        if row["candidate_queue_wait_ms"] \
                > row["candidate_ttft_ms"]:
            fail(f"record {case} queue wait "
                 f"{row['candidate_queue_wait_ms']} ms exceeds "
                 f"its time to first token "
                 f"{row['candidate_ttft_ms']} ms; the request "
                 "waited longer than it took to answer")
        if row["candidate_ttft_ms"] > row["candidate_latency_ms"]:
            fail(f"record {case} time to first token exceeds "
                 "its total latency")
    if problems > 5:
        checks.reject(
            "scheduler_accounting",
            f"{problems} scheduler accounting violations in "
            "total; only the first five are named")
    if rows:
        ratios = [
            r["candidate_throughput_tokens_per_second"]
            / r["baseline_throughput_tokens_per_second"]
            for r in rows]
        mean_ratio = sum(ratios) / len(ratios)
        summary["mean_throughput_ratio"] = round(mean_ratio, 6)
        summary["total_preemptions"] = sum(
            r["preemptions"] for r in rows)
        summary["peak_running_seqs"] = max(
            r["peak_running_seqs"] for r in rows)
        summary["peak_kv_resident_tokens"] = max(
            r["peak_kv_resident_tokens"] for r in rows)
        declared = cand.get("declared_throughput_gain_fraction")
        if declared is not None and abs(
                declared - (mean_ratio - 1)) \
                > thresholds.throughput_gain_tolerance:
            checks.reject(
                "declared_throughput_gain",
                f"declared throughput gain {declared} does not "
                f"match the gain {mean_ratio - 1:.6f} implied "
                "by the records within the tolerance "
                f"{thresholds.throughput_gain_tolerance}")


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
                   thresholds: SchedulerGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if len(rows) < thresholds.min_records:
        checks.hold(
            "records",
            f"{len(rows)} pinned paired records, below the "
            f"minimum {thresholds.min_records}; a verdict would "
            "rest on too few cases")
        return
    _interval_check(
        checks, "throughput_ratio",
        [r["candidate_throughput_tokens_per_second"]
         / r["baseline_throughput_tokens_per_second"]
         for r in rows],
        thresholds.confidence,
        floor=thresholds.min_throughput_ratio,
        summary=summary, key="throughput_ratio")
    _interval_check(
        checks, "latency_ratio",
        [r["candidate_latency_ms"] / r["baseline_latency_ms"]
         for r in rows],
        thresholds.confidence,
        ceiling=thresholds.max_latency_ratio,
        summary=summary, key="latency_ratio")
    _interval_check(
        checks, "ttft_ratio",
        [r["candidate_ttft_ms"] / r["baseline_ttft_ms"]
         for r in rows],
        thresholds.confidence,
        ceiling=thresholds.max_ttft_ratio,
        summary=summary, key="ttft_ratio")
    queue_rows = [r for r in rows
                  if r["baseline_queue_wait_ms"] > 0]
    if queue_rows:
        _interval_check(
            checks, "queue_wait_ratio",
            [r["candidate_queue_wait_ms"]
             / r["baseline_queue_wait_ms"] for r in queue_rows],
            thresholds.confidence,
            ceiling=thresholds.max_queue_wait_ratio,
            summary=summary, key="queue_wait_ratio")
    else:
        checks.hold(
            "queue_wait_ratio",
            "no record has a positive incumbent queue wait; "
            "queueing cannot be judged")
    _interval_check(
        checks, "preemptions_per_record",
        [float(r["preemptions"]) for r in rows],
        thresholds.confidence,
        ceiling=thresholds.max_preemptions_per_record,
        summary=summary, key="preemptions_per_record")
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
                checks, f"slice_latency_ratio:{name}",
                [r["candidate_latency_ms"]
                 / r["baseline_latency_ms"] for r in group],
                thresholds.confidence,
                ceiling=thresholds.slice_max_latency_ratio,
                summary=summary,
                key=f"slice_latency_ratio:{name}")
    p95 = _percentile([r["candidate_latency_ms"] for r in rows],
                      0.95)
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
    p95_ttft = _percentile(
        [r["candidate_ttft_ms"] for r in rows], 0.95)
    summary["candidate_p95_ttft_ms"] = round(p95_ttft, 4)
    if thresholds.max_p95_ttft_ms is not None:
        if p95_ttft > thresholds.max_p95_ttft_ms:
            checks.reject(
                "p95_ttft",
                f"candidate p95 time to first token "
                f"{p95_ttft:.1f} ms exceeds the budget "
                f"{thresholds.max_p95_ttft_ms} ms")
        else:
            checks.ok(
                "p95_ttft",
                f"candidate p95 time to first token "
                f"{p95_ttft:.1f} ms inside the budget "
                f"{thresholds.max_p95_ttft_ms} ms")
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


def evaluate_scheduler_promotion(candidate: object = None,
                                 baseline: object = None,
                                 surfaces: object = None,
                                 records: object = None,
                                 evaluated_at: object = None,
                                 thresholds: object = None) -> dict:
    """Judge whether a candidate scheduler config may replace the incumbent.

    Returns a report dict with verdict promote, hold, or reject,
    a checks list naming every pass, hold, and reject, and a
    summary of the measured quantities. Missing or malformed
    evidence holds; measured disagreements reject, and a reject
    still reports next to any holds.
    """
    if thresholds is None:
        limits = SchedulerGateThresholds()
    elif isinstance(thresholds, SchedulerGateThresholds):
        limits = thresholds
    elif isinstance(thresholds, Mapping):
        limits = SchedulerGateThresholds.from_dict(thresholds)
    else:
        raise ValueError("thresholds must be a mapping or "
                         "SchedulerGateThresholds")
    checks = _Checks()
    summary: dict = {}
    cand = _read_candidate(candidate, checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS, checks)
    _check_identity(cand, base, limits, checks)
    _check_configuration(cand, limits, checks, summary)
    _check_surfaces(surfaces, cand, limits, checks, summary)
    rows = _read_records(records, cand, base, checks, summary)
    _check_accounting(rows, cand, limits, checks, summary)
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
            "max_num_seqs": cand.get("max_num_seqs"),
            "max_num_batched_tokens": cand.get(
                "max_num_batched_tokens"),
            "scheduling_policy": cand.get("scheduling_policy"),
            "preemption_mode": cand.get("preemption_mode"),
        },
        "baseline": {
            "name": base.get("name"),
            "version": base.get("version"),
            "max_num_seqs": base.get("max_num_seqs"),
            "max_num_batched_tokens": base.get(
                "max_num_batched_tokens"),
        },
        "summary": summary,
        "checks": checks.rows,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_scheduler_gate(report: Mapping) -> str:
    """Render a scheduler gate report as plain text lines."""
    lines = [f"scheduler gate: {report.get('verdict', 'unknown')}"]
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    lines.append(
        f"candidate {candidate.get('name')} "
        f"{candidate.get('version')} seqs "
        f"{candidate.get('max_num_seqs')} batched tokens "
        f"{candidate.get('max_num_batched_tokens')} "
        f"{candidate.get('scheduling_policy')} "
        f"{candidate.get('preemption_mode')} preemption over "
        f"incumbent {baseline.get('name')} "
        f"{baseline.get('version')} seqs "
        f"{baseline.get('max_num_seqs')} batched tokens "
        f"{baseline.get('max_num_batched_tokens')}")
    summary = report.get("summary") or {}
    for key in ("records", "ignored_records", "surfaces",
                "recomputed_kv_capacity_tokens",
                "recomputed_num_gpu_blocks",
                "usable_kv_capacity_tokens",
                "guaranteed_full_length_seqs",
                "overcommit_ratio", "mean_throughput_ratio",
                "total_preemptions", "peak_running_seqs",
                "candidate_p95_latency_ms",
                "candidate_p95_ttft_ms",
                "measurement_age_days"):
        if key in summary:
            lines.append(f"{key}: {summary[key]}")
    for key in ("throughput_ratio", "latency_ratio", "ttft_ratio",
                 "queue_wait_ratio", "preemptions_per_record",
                 "quality_delta", "output_token_ratio",
                 "error_rate_delta"):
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
