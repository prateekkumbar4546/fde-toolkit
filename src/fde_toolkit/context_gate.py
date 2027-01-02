"""Long context extension promotion gate.

Raising the advertised context window is a config change with
quiet failure modes. A scaling factor that does not match the
extension it claims to support leaves positions past the trained
range encoded by a rule nobody evaluated. A needle test that
only probes the first half of the window promotes a window whose
far end was never measured, and retrieval usually degrades with
position before it fails outright. The KV cache grows linearly
with the window, so a window that fits one sequence can evict
or refuse the concurrency the surface was sized for. A sliding
window smaller than the advertised context means early tokens
fall out of attention while the launch note still claims the
full span, and a silent truncation policy turns an overlong
prompt into a shorter prompt with the middle missing instead of
an error the caller can see. Short prompt quality can also
regress under the new position scaling even when long prompt
retrieval looks fine, which a long only eval never sees. None
of these raise an error at load time; the model serves, the
window reads larger in the config, and answers lose the far
context they were sold on.

This module judges whether a candidate long context
configuration may replace the incumbent configuration for the
same model. The caller supplies the candidate identity, the
incumbent identity, the serving surfaces that will run the
configuration, and measured records pinned to both versions:
short records inside the incumbent window with paired scores,
and long records past the incumbent window with a candidate
score and the position of the material the answer depends on.
The verdict is promote only when every check passes:

- Identity: candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, environment, and the
  architecture the cache arithmetic depends on (layer count,
  KV head count, head dimension, original trained context),
  with different configuration digests and versions.
- Extension shape: the candidate window must exceed both the
  incumbent window and the original trained context, inside a
  stated extension factor ceiling. The scaling method must be
  known (linear, dynamic NTK, or YaRN) and the declared
  scaling factor must match the extension factor, candidate
  window over original context. The declared effective RoPE
  theta must recompute from the method: unchanged for linear
  and YaRN, scaled by the factor to the power head dimension
  over head dimension minus two for dynamic NTK. A YaRN
  candidate must also declare the attention factor
  0.1 times the natural log of the scaling factor plus one.
  The head dimension must be even, since rotary positions pair
  dimensions. A sliding window below the advertised context
  rejects unless the caller explicitly allows it, and an
  overflow policy that silently truncates instead of rejecting
  the prompt rejects.
- Cache arithmetic: declared KV bytes per token must equal
  two (key and value) times layers times KV heads times head
  dimension times bytes per element, and declared KV bytes at
  the candidate window must equal that times the window. The
  declared extension factor must recompute. A headline number
  the arithmetic does not support rejects, whatever its value.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, model digest, and tokenizer
  digest, must support the candidate scaling method and the
  full candidate window, and must hold the planned concurrent
  sequences at the full window, padded up to its KV block
  size, plus resident non cache bytes inside a headroom
  fraction of device memory. A candidate configuration already
  resident on a surface rejects.
- Record accounting: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  configuration digests checked when present. A record is
  short when its prompt fits the incumbent window and long
  when it does not. A prompt past the candidate window, prompt
  plus output past the window either side claims, an answer
  position outside the prompt, or a baseline score on a long
  record the incumbent window cannot hold rejects, because
  those records cannot describe the run they claim. Duplicate
  case ids hold.
- Long context evidence: long records must reach a stated
  fraction of the candidate window, must cover every position
  bucket past the incumbent window with a stated minimum per
  bucket, and the candidate score on long records overall and
  in the worst bucket must clear stated floors by interval.
  The score drop from the first long bucket to the last must
  stay inside a stated degradation bound, so a window that
  only works near its near end does not promote. Declared long
  score mean, worst bucket score, maximum prompt, and position
  coverage must recompute from the records.
- Short context regression: paired quality overall and per
  slice, latency ratio, output token ratio, and error rate
  delta on short records are judged by interval against stated
  margins, so position scaling that damages ordinary prompts
  does not promote on long prompt evidence alone.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time, and the recorded
  rollback configuration must be the incumbent configuration.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it.

The gate cannot prove the scores came from the declared model
rather than a simulator, that the long records probe material
as hard as production documents, that every layer attends over
the full span when a sliding window is allowed, or that the
measured prompts cover production traffic. Position buckets are
prompt length bands; a record whose answer material sits early
in a long prompt does not prove retrieval from the far end, so
the answer position is checked for validity and reported, and
callers should place material across the prompt. The cache
arithmetic counts one key and one value vector per layer and KV
head; stacks that share cache across layers or quantize it
further should declare the bytes per element that matches what
they store. Set the floors and ceilings before looking at the
records.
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
_SCALING_METHODS = {"linear", "dynamic_ntk", "yarn"}
_OVERFLOW_POLICIES = {"reject", "truncate_head", "truncate_middle",
                      "truncate_tail"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "num_layers", "num_kv_heads", "head_dim",
    "original_context_tokens", "max_context_tokens",
    "scaling_method", "scaling_factor", "rope_theta",
    "declared_effective_rope_theta", "declared_attention_factor",
    "sliding_window_tokens", "overflow_policy",
    "kv_bytes_per_element", "declared_extension_factor",
    "declared_kv_bytes_per_token",
    "declared_kv_bytes_at_max_context",
    "declared_long_score_mean", "declared_worst_bucket_score",
    "declared_max_prompt_tokens",
    "declared_position_coverage_fraction",
    "measured_at", "rollback_config_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest",
    "num_layers", "num_kv_heads", "head_dim",
    "original_context_tokens", "max_context_tokens",
    "scaling_method", "scaling_factor", "rope_theta",
}
_SURFACE_FIELDS = {
    "name", "environment", "model_digest", "tokenizer_digest",
    "supported_scaling_methods", "max_context_supported",
    "kv_block_size_tokens", "concurrent_sequences",
    "device_memory_bytes", "resident_non_kv_bytes",
    "resident_config_digests",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "prompt_tokens", "answer_position_tokens",
    "candidate_score", "baseline_score", "candidate_latency_ms",
    "baseline_latency_ms", "candidate_output_tokens",
    "baseline_output_tokens", "candidate_success",
    "baseline_success",
}


@dataclass(frozen=True)
class ContextGateThresholds:
    """Thresholds for ``evaluate_context_promotion``.

    Defaults are starting points, not standards. Floors and
    ceilings should be set before looking at the records.
    """

    min_records: int = 60
    min_short_records: int = 30
    min_long_records: int = 30
    min_slice_records: int = 10
    num_position_buckets: int = 4
    min_bucket_records: int = 5
    max_extension_factor: float = 8.0
    min_context_coverage_fraction: float = 0.95
    min_long_score: float = 0.80
    min_bucket_score: float = 0.75
    max_position_degradation: float = 0.10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 1.10
    max_p95_latency_ms: float | None = None
    output_token_ratio_low: float = 0.90
    output_token_ratio_high: float = 1.10
    max_error_rate_delta: float = 0.01
    declared_tolerance: float = 0.002
    declared_relative_tolerance: float = 0.01
    max_device_memory_fraction: float = 0.95
    allow_sliding_window_below_max: bool = False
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
            (self.min_short_records >= 1,
             "min_short_records must be at least 1"),
            (self.min_long_records >= 1,
             "min_long_records must be at least 1"),
            (self.min_slice_records >= 1,
             "min_slice_records must be at least 1"),
            (self.num_position_buckets >= 2,
             "num_position_buckets must be at least 2"),
            (self.min_bucket_records >= 1,
             "min_bucket_records must be at least 1"),
            (self.max_extension_factor > 1,
             "max_extension_factor must exceed 1"),
            (0 < self.min_context_coverage_fraction <= 1,
             "min_context_coverage_fraction must sit in (0, 1]"),
            (0 <= self.min_long_score <= 1,
             "min_long_score must sit in [0, 1]"),
            (0 <= self.min_bucket_score <= 1,
             "min_bucket_score must sit in [0, 1]"),
            (self.max_position_degradation >= 0,
             "max_position_degradation must not be negative"),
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
            (self.declared_relative_tolerance >= 0,
             "declared_relative_tolerance must not be negative"),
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
    def from_dict(cls, data: Mapping) -> "ContextGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown context gate thresholds: {sorted(unknown)}")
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
    for field in ("num_layers", "num_kv_heads", "head_dim",
                  "original_context_tokens", "max_context_tokens"):
        raw = record.get(field)
        side[field] = raw if _is_int(raw) and raw > 0 else None
        if side[field] is None:
            checks.hold(
                label, f"{label} {field} must be a positive integer")
    for field in ("scaling_factor", "rope_theta"):
        raw = record.get(field)
        side[field] = float(raw) if _is_number(raw) else None
        if side[field] is None:
            checks.hold(label, f"{label} {field} is missing")
    method = _text(record.get("scaling_method"))
    side["scaling_method"] = method.lower() if method else None
    if side["scaling_method"] is None:
        checks.hold(label, f"{label} scaling_method is missing")
    elif side["scaling_method"] not in _SCALING_METHODS \
            and side["scaling_method"] != "none":
        checks.hold(
            label,
            f"{label} scaling_method {side['scaling_method']!r} "
            "is not a known position scaling method")
        side["scaling_method"] = None
    return side


def _check_identity(cand: dict, base: dict,
                    limits: ContextGateThresholds,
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
    for field in ("num_layers", "num_kv_heads", "head_dim",
                  "original_context_tokens"):
        if cand.get(field) is not None \
                and base.get(field) is not None:
            if cand[field] != base[field]:
                checks.reject(
                    "identity",
                    f"candidate and baseline disagree on {field}: "
                    f"{cand[field]} against {base[field]}, so the "
                    "evidence describes a different model shape")
            else:
                checks.ok("identity", f"{field} agrees")
    if cand.get("rope_theta") is not None \
            and base.get("rope_theta") is not None:
        if cand["rope_theta"] != base["rope_theta"]:
            checks.reject(
                "identity",
                "candidate and baseline disagree on the original "
                f"rope_theta: {cand['rope_theta']} against "
                f"{base['rope_theta']}")
        else:
            checks.ok("identity", "rope_theta agrees")
    if cand.get("name") and base.get("name") \
            and cand["name"] != base["name"]:
        checks.reject(
            "identity",
            "candidate and baseline name different context "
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


def _check_shape(candidate: Mapping, cand: dict, base: dict,
                 limits: ContextGateThresholds,
                 checks: _Checks, summary: dict) -> None:
    """Extension shape and declared arithmetic, before records."""
    original = cand.get("original_context_tokens")
    window = cand.get("max_context_tokens")
    base_window = base.get("max_context_tokens")
    extension = None
    if original and window:
        extension = window / original
        summary["extension_factor"] = round(extension, 6)
        if window <= original:
            checks.reject(
                "extension",
                f"candidate max_context_tokens {window} does not "
                f"exceed the original trained context {original}, "
                "so there is no extension to promote")
        elif extension > limits.max_extension_factor:
            checks.reject(
                "extension",
                f"extension factor {extension:.4f} past the "
                f"ceiling {limits.max_extension_factor}; positions "
                "that far past training need their own evidence "
                "bar, set before the records")
        else:
            checks.ok(
                "extension",
                f"candidate window {window} extends the original "
                f"{original} by {extension:.4f} times")
        declared = candidate.get("declared_extension_factor")
        if not _is_number(declared):
            checks.hold(
                "arithmetic",
                "candidate declared_extension_factor is missing")
        elif abs(declared - extension) > max(
                limits.declared_tolerance,
                limits.declared_relative_tolerance * extension):
            checks.reject(
                "arithmetic",
                f"candidate declared_extension_factor {declared} "
                f"does not recompute ({extension:.6f})")
        else:
            checks.ok("arithmetic",
                      "declared extension factor recomputes")
    if window and base_window:
        if window <= base_window:
            checks.reject(
                "extension",
                f"candidate window {window} does not exceed the "
                f"incumbent window {base_window}, so promotion "
                "would not widen the context anyone can use")
        else:
            checks.ok(
                "extension",
                f"candidate window {window} exceeds the incumbent "
                f"{base_window}")
    head_dim = cand.get("head_dim")
    if head_dim is not None and head_dim % 2 != 0:
        checks.reject(
            "extension",
            f"candidate head_dim {head_dim} is odd, so rotary "
            "positions cannot pair its dimensions")
    method = cand.get("scaling_method")
    if method == "none":
        checks.reject(
            "scaling",
            "candidate declares no position scaling, so positions "
            "past the trained context are encoded by a rule "
            "nobody evaluated")
        method = None
    factor = cand.get("scaling_factor")
    if factor is not None and extension is not None:
        if abs(factor - extension) > max(
                limits.declared_tolerance,
                limits.declared_relative_tolerance * extension):
            checks.reject(
                "scaling",
                f"candidate scaling_factor {factor} does not "
                f"match the extension factor {extension:.6f}, so "
                "the far end of the window is encoded by a "
                "different rule than the one declared")
        else:
            checks.ok("scaling",
                      "scaling factor matches the extension")
    theta = cand.get("rope_theta")
    if theta is not None and theta <= 0:
        checks.reject("scaling",
                      "candidate rope_theta must be positive")
        theta = None
    if method and factor and theta and head_dim \
            and head_dim > 2:
        if method == "dynamic_ntk":
            expected_theta = theta * factor ** (
                head_dim / (head_dim - 2))
        else:
            expected_theta = theta
        summary["effective_rope_theta"] = round(expected_theta, 6)
        declared_theta = candidate.get(
            "declared_effective_rope_theta")
        if not _is_number(declared_theta):
            checks.hold(
                "scaling",
                "candidate declared_effective_rope_theta is "
                "missing, so the position rule cannot be checked")
        elif abs(declared_theta - expected_theta) > max(
                limits.declared_tolerance,
                limits.declared_relative_tolerance
                * expected_theta):
            checks.reject(
                "scaling",
                f"candidate declared_effective_rope_theta "
                f"{declared_theta} does not recompute for "
                f"{method} scaling ({expected_theta:.6f})")
        else:
            checks.ok("scaling",
                      "declared effective rope theta recomputes")
    if method == "yarn" and factor and factor > 1:
        expected_attention = 0.1 * math.log(factor) + 1.0
        summary["attention_factor"] = round(expected_attention, 6)
        declared_attention = candidate.get(
            "declared_attention_factor")
        if not _is_number(declared_attention):
            checks.hold(
                "scaling",
                "candidate declared_attention_factor is missing "
                "for YaRN scaling")
        elif abs(declared_attention - expected_attention) \
                > limits.declared_tolerance:
            checks.reject(
                "scaling",
                f"candidate declared_attention_factor "
                f"{declared_attention} does not recompute "
                f"({expected_attention:.6f} for a scaling "
                f"factor of {factor})")
        else:
            checks.ok("scaling",
                      "declared attention factor recomputes")
    sliding = candidate.get("sliding_window_tokens")
    if sliding is not None:
        if not _is_int(sliding) or sliding <= 0:
            checks.hold(
                "extension",
                "candidate sliding_window_tokens must be a "
                "positive integer when declared")
        elif window and sliding < window:
            if limits.allow_sliding_window_below_max:
                checks.ok(
                    "extension",
                    f"sliding window {sliding} below the "
                    f"advertised {window}, allowed by the caller; "
                    "early tokens leave attention on sliding "
                    "layers")
            else:
                checks.reject(
                    "extension",
                    f"candidate sliding_window_tokens {sliding} "
                    f"sits below the advertised context {window}, "
                    "so early tokens fall out of attention while "
                    "the window still claims the full span")
        else:
            checks.ok("extension",
                      "sliding window covers the advertised "
                      "context")
    overflow = _text(candidate.get("overflow_policy"))
    overflow = overflow.lower() if overflow else None
    if overflow is None:
        checks.hold("overflow",
                    "candidate overflow_policy is missing")
    elif overflow not in _OVERFLOW_POLICIES:
        checks.hold(
            "overflow",
            f"candidate overflow_policy {overflow!r} is not a "
            "known policy")
    elif overflow != "reject":
        checks.reject(
            "overflow",
            f"candidate overflow_policy {overflow!r} silently "
            "shortens an overlong prompt instead of rejecting "
            "it, so material the caller sent can vanish without "
            "an error")
    else:
        checks.ok("overflow",
                  "overlong prompts reject instead of truncating")

    bytes_per_element = candidate.get("kv_bytes_per_element")
    if not _is_number(bytes_per_element) \
            or bytes_per_element <= 0:
        checks.hold(
            "arithmetic",
            "candidate kv_bytes_per_element must be a positive "
            "number")
        bytes_per_element = None
    cand["kv_bytes_per_element"] = bytes_per_element
    layers = cand.get("num_layers")
    kv_heads = cand.get("num_kv_heads")
    if None not in (layers, kv_heads, head_dim,
                    bytes_per_element):
        per_token = int(round(
            2 * layers * kv_heads * head_dim
            * bytes_per_element))
        summary["kv_bytes_per_token"] = per_token
        cand["kv_bytes_per_token"] = per_token
        declared_per_token = candidate.get(
            "declared_kv_bytes_per_token")
        if not _is_int(declared_per_token):
            checks.hold(
                "arithmetic",
                "candidate declared_kv_bytes_per_token is missing")
        elif declared_per_token != per_token:
            checks.reject(
                "arithmetic",
                f"candidate declared_kv_bytes_per_token "
                f"{declared_per_token} does not match two times "
                f"{layers} layers times {kv_heads} KV heads "
                f"times head dimension {head_dim} times "
                f"{bytes_per_element} bytes ({per_token})")
        else:
            checks.ok("arithmetic",
                      "declared KV bytes per token match")
        if window:
            at_max = per_token * window
            summary["kv_bytes_at_max_context"] = at_max
            declared_at_max = candidate.get(
                "declared_kv_bytes_at_max_context")
            if not _is_int(declared_at_max):
                checks.hold(
                    "arithmetic",
                    "candidate declared_kv_bytes_at_max_context "
                    "is missing")
            elif declared_at_max != at_max:
                checks.reject(
                    "arithmetic",
                    f"candidate "
                    f"declared_kv_bytes_at_max_context "
                    f"{declared_at_max} does not match "
                    f"{per_token} bytes per token times the "
                    f"{window} token window ({at_max})")
            else:
                checks.ok("arithmetic",
                          "declared KV bytes at the window match")


def _check_surfaces(surfaces: object, cand: dict,
                    limits: ContextGateThresholds,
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
        supported = surface.get("supported_scaling_methods")
        if not isinstance(supported, (list, tuple)) or not all(
                isinstance(v, str) for v in supported):
            checks.hold(
                "surfaces",
                f"surface {name} supported_scaling_methods is "
                "missing")
        elif cand.get("scaling_method") \
                and cand["scaling_method"] not in {
                    v.strip().lower() for v in supported}:
            checks.reject(
                "surfaces",
                f"surface {name} does not support the candidate "
                f"scaling method {cand['scaling_method']!r}")
        max_supported = surface.get("max_context_supported")
        if not _is_int(max_supported):
            checks.hold(
                "surfaces",
                f"surface {name} max_context_supported is missing")
        elif cand.get("max_context_tokens") is not None \
                and max_supported < cand["max_context_tokens"]:
            checks.reject(
                "surfaces",
                f"surface {name} supports context at most "
                f"{max_supported}, below the candidate window "
                f"{cand['max_context_tokens']}")
        block = surface.get("kv_block_size_tokens")
        concurrent = surface.get("concurrent_sequences")
        device_memory = surface.get("device_memory_bytes")
        non_kv = surface.get("resident_non_kv_bytes")
        if not _is_int(block) or block < 1 \
                or not _is_int(concurrent) or concurrent < 1 \
                or not _is_int(device_memory) \
                or device_memory <= 0 \
                or not _is_int(non_kv) or non_kv < 0:
            checks.hold(
                "surfaces",
                f"surface {name} kv_block_size_tokens, "
                "concurrent_sequences, device_memory_bytes, and "
                "resident_non_kv_bytes are required")
        elif cand.get("kv_bytes_per_token") is not None \
                and cand.get("max_context_tokens"):
            window = cand["max_context_tokens"]
            padded = math.ceil(window / block) * block
            cache_bytes = (concurrent * padded
                           * cand["kv_bytes_per_token"])
            fraction = (cache_bytes + non_kv) / device_memory
            fractions.append(fraction)
            if fraction > limits.max_device_memory_fraction:
                checks.reject(
                    "surfaces",
                    f"surface {name} resident bytes fraction "
                    f"{fraction:.4f} past the ceiling "
                    f"{limits.max_device_memory_fraction} "
                    f"({concurrent} concurrent sequences at the "
                    f"full {window} token window, padded to "
                    f"{padded}); the window fits one sequence "
                    "and refuses the planned concurrency")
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
                    "context configuration, so promotion would "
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
        checks.hold("records", "measured records are missing")
        return usable
    if not isinstance(records, (list, tuple)):
        checks.hold("records", "measured records must be a list")
        return usable
    seen: set = set()
    ignored = 0
    window = cand.get("max_context_tokens")
    base_window = base.get("max_context_tokens")
    for record in records:
        if not isinstance(record, Mapping):
            checks.hold("records",
                        "a measured record is not an object")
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
                        "a measured record has no case_id")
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
        prompt = record.get("prompt_tokens")
        position = record.get("answer_position_tokens")
        if slice_name is None:
            checks.hold("records",
                        f"record {label} slice is missing")
            continue
        if not _is_int(prompt) or prompt <= 0:
            checks.hold(
                "records",
                f"record {label} prompt_tokens must be a "
                "positive integer")
            continue
        if not _is_int(position) or position < 0:
            checks.hold(
                "records",
                f"record {label} answer_position_tokens must be "
                "a non-negative integer")
            continue
        long_record = bool(base_window and prompt > base_window)
        numeric = {}
        bad = False
        required = ["candidate_score", "candidate_latency_ms",
                    "candidate_output_tokens",
                    "candidate_success"]
        if not long_record:
            required += ["baseline_score", "baseline_latency_ms",
                         "baseline_output_tokens",
                         "baseline_success"]
        for field in required:
            value = record.get(field)
            if field.endswith("_score") \
                    or field.endswith("_latency_ms"):
                if not _is_number(value):
                    checks.hold(
                        "records",
                        f"record {label} {field} must be a number")
                    bad = True
                else:
                    numeric[field] = float(value)
            elif field.endswith("_output_tokens"):
                if not _is_int(value) or value < 0:
                    checks.hold(
                        "records",
                        f"record {label} {field} must be a "
                        "non-negative integer")
                    bad = True
                else:
                    numeric[field] = value
            else:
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
        if not (0.0 <= numeric["candidate_score"] <= 1.0) or (
                "baseline_score" in numeric
                and not (0.0 <= numeric["baseline_score"] <= 1.0)):
            checks.reject(
                "records",
                f"record {label} score sits outside [0, 1]")
            continue
        if numeric["candidate_latency_ms"] <= 0 or (
                "baseline_latency_ms" in numeric
                and numeric["baseline_latency_ms"] <= 0):
            checks.hold(
                "records",
                f"record {label} latencies must be positive")
            continue
        impossible = False
        if window and prompt > window:
            checks.reject(
                "accounting",
                f"record {label} prompt_tokens {prompt} past "
                f"the candidate window {window}, so the record "
                "cannot describe a run inside the window it "
                "claims")
            impossible = True
        if window and prompt + numeric[
                "candidate_output_tokens"] > window:
            checks.reject(
                "accounting",
                f"record {label} prompt plus candidate output "
                f"past the candidate window {window}")
            impossible = True
        if position >= prompt:
            checks.reject(
                "accounting",
                f"record {label} answer_position_tokens "
                f"{position} sits outside its {prompt} token "
                "prompt")
            impossible = True
        if long_record and any(
                record.get(field) is not None for field in (
                    "baseline_score", "baseline_latency_ms",
                    "baseline_output_tokens",
                    "baseline_success")):
            checks.reject(
                "accounting",
                f"record {label} carries baseline measurements "
                f"on a {prompt} token prompt the incumbent "
                f"window {base_window} cannot hold, so the "
                "paired comparison is invented")
            impossible = True
        if not long_record and base_window and prompt + numeric[
                "baseline_output_tokens"] > base_window:
            checks.reject(
                "accounting",
                f"record {label} prompt plus baseline output "
                f"past the incumbent window {base_window}")
            impossible = True
        if impossible:
            continue
        usable.append({
            "case_id": case_id,
            "slice": slice_name,
            "prompt_tokens": prompt,
            "answer_position_tokens": position,
            "long": long_record,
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
                "records decide it")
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
                "records decide it")


def _check_records(rows: list[dict], candidate: Mapping, cand: dict,
                   base: dict, limits: ContextGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    summary["records"] = len(rows)
    short = [r for r in rows if not r["long"]]
    long_rows = [r for r in rows if r["long"]]
    summary["short_records"] = len(short)
    summary["long_records"] = len(long_rows)
    if len(rows) < limits.min_records:
        checks.hold(
            "records",
            f"{len(rows)} usable records is below the minimum "
            f"{limits.min_records}")
    if len(short) < limits.min_short_records:
        checks.hold(
            "records",
            f"{len(short)} short records inside the incumbent "
            f"window is below the minimum "
            f"{limits.min_short_records}; short prompt regression "
            "would pass unjudged")
    if len(long_rows) < limits.min_long_records:
        checks.hold(
            "records",
            f"{len(long_rows)} long records past the incumbent "
            f"window is below the minimum "
            f"{limits.min_long_records}; the extension itself "
            "would pass unjudged")
    window = cand.get("max_context_tokens")
    base_window = base.get("max_context_tokens")
    if long_rows and window:
        max_prompt = max(r["prompt_tokens"] for r in rows)
        coverage = max_prompt / window
        summary["max_prompt_tokens"] = max_prompt
        summary["position_coverage_fraction"] = round(coverage, 6)
        summary["max_answer_position_tokens"] = max(
            r["answer_position_tokens"] for r in long_rows)
        if coverage < limits.min_context_coverage_fraction:
            checks.hold(
                "coverage",
                f"the longest measured prompt reaches "
                f"{coverage:.4f} of the candidate window, below "
                f"the coverage floor "
                f"{limits.min_context_coverage_fraction}; the far "
                "end of the window was never measured")
        else:
            checks.ok(
                "coverage",
                f"measured prompts reach {coverage:.4f} of the "
                "candidate window")
        buckets: dict[int, list[dict]] = {}
        for row in long_rows:
            index = min(
                limits.num_position_buckets - 1,
                row["prompt_tokens"]
                * limits.num_position_buckets // window)
            buckets.setdefault(index, []).append(row)
        first_long_bucket = None
        if base_window:
            first_long_bucket = min(
                limits.num_position_buckets - 1,
                base_window * limits.num_position_buckets
                // window)
        bucket_means = {}
        for index in sorted(buckets):
            group = buckets[index]
            mean = sum(r["candidate_score"] for r in group) \
                / len(group)
            bucket_means[index] = mean
        summary["position_buckets"] = {
            str(index): {
                "records": len(buckets[index]),
                "score_mean": round(bucket_means[index], 6),
            }
            for index in sorted(buckets)
        }
        if first_long_bucket is not None:
            for index in range(first_long_bucket,
                               limits.num_position_buckets):
                count = len(buckets.get(index, []))
                if count < limits.min_bucket_records:
                    checks.hold(
                        "coverage",
                        f"position bucket {index} of "
                        f"{limits.num_position_buckets} has "
                        f"{count} long records, below the bucket "
                        f"minimum {limits.min_bucket_records}; "
                        "that stretch of the window passes "
                        "unjudged")
        long_scores = [r["candidate_score"] for r in long_rows]
        _interval_check(
            checks, "long_score", long_scores, limits.confidence,
            low_bound=limits.min_long_score, summary=summary,
            prefix="long_score")
        if bucket_means:
            worst_index = min(bucket_means,
                              key=lambda i: bucket_means[i])
            worst_mean = bucket_means[worst_index]
            summary["worst_bucket"] = worst_index
            summary["worst_bucket_score"] = round(worst_mean, 6)
            worst_scores = [r["candidate_score"]
                            for r in buckets[worst_index]]
            if len(worst_scores) >= 2:
                _, low, high = _mean_ci(
                    worst_scores, limits.confidence)
            else:
                low = high = worst_mean
            if low >= limits.min_bucket_score:
                checks.ok(
                    "bucket_score",
                    f"worst position bucket {worst_index} score "
                    f"interval [{low:.4f}, {high:.4f}] clears "
                    f"the floor {limits.min_bucket_score}")
            elif high < limits.min_bucket_score:
                checks.reject(
                    "bucket_score",
                    f"worst position bucket {worst_index} score "
                    f"interval [{low:.4f}, {high:.4f}] sits "
                    f"entirely below the floor "
                    f"{limits.min_bucket_score}; that stretch of "
                    "the window does not retrieve")
            else:
                checks.hold(
                    "bucket_score",
                    f"worst position bucket {worst_index} score "
                    f"interval [{low:.4f}, {high:.4f}] straddles "
                    f"the floor {limits.min_bucket_score}; more "
                    "records decide it")
            ordered = sorted(bucket_means)
            if len(ordered) >= 2:
                degradation = (bucket_means[ordered[0]]
                               - bucket_means[ordered[-1]])
                summary["position_degradation"] = round(
                    degradation, 6)
                if degradation \
                        > limits.max_position_degradation:
                    checks.reject(
                        "degradation",
                        f"score falls {degradation:.4f} from "
                        f"position bucket {ordered[0]} to bucket "
                        f"{ordered[-1]}, past the bound "
                        f"{limits.max_position_degradation}; the "
                        "window works near its near end and fades "
                        "toward the far end")
                else:
                    checks.ok(
                        "degradation",
                        f"position degradation {degradation:.4f} "
                        "inside the bound")
        for field, recomputed in (
                ("declared_long_score_mean",
                 sum(long_scores) / len(long_scores)),
                ("declared_worst_bucket_score",
                 summary.get("worst_bucket_score")),
                ("declared_position_coverage_fraction", coverage)):
            if recomputed is None:
                continue
            declared = candidate.get(field)
            if not _is_number(declared):
                checks.hold(
                    "declared",
                    f"candidate {field} is missing, so the "
                    "headline number cannot be checked")
            elif abs(declared - recomputed) \
                    > limits.declared_tolerance:
                checks.reject(
                    "declared",
                    f"candidate {field} {declared} does not "
                    f"recompute from the records "
                    f"({recomputed:.6f})")
            else:
                checks.ok("declared",
                          f"{field} recomputes from the records")
        declared_max = candidate.get("declared_max_prompt_tokens")
        if not _is_int(declared_max):
            checks.hold(
                "declared",
                "candidate declared_max_prompt_tokens is missing")
        elif declared_max != max_prompt:
            checks.reject(
                "declared",
                f"candidate declared_max_prompt_tokens "
                f"{declared_max} does not match the longest "
                f"measured prompt ({max_prompt})")
        else:
            checks.ok("declared",
                      "declared maximum prompt recomputes")
        p95_long = _percentile(
            [r["candidate_latency_ms"] for r in long_rows], 0.95)
        summary["long_p95_latency_ms"] = round(p95_long, 3)
        if limits.max_p95_latency_ms is not None:
            if p95_long > limits.max_p95_latency_ms:
                checks.reject(
                    "p95_latency",
                    f"long record p95 latency {p95_long:.1f} ms "
                    f"exceeds the budget "
                    f"{limits.max_p95_latency_ms} ms")
            else:
                checks.ok(
                    "p95_latency",
                    f"long record p95 latency {p95_long:.1f} ms "
                    "within the budget")

    if not short:
        return
    quality = [r["candidate_score"] - r["baseline_score"]
               for r in short]
    _interval_check(
        checks, "quality", quality, limits.confidence,
        low_bound=-limits.quality_margin, summary=summary,
        prefix="quality_delta")
    summary["candidate_short_score_mean"] = round(
        sum(r["candidate_score"] for r in short) / len(short), 6)
    summary["baseline_short_score_mean"] = round(
        sum(r["baseline_score"] for r in short) / len(short), 6)
    slices: dict[str, list[dict]] = {}
    for row in short:
        slices.setdefault(row["slice"], []).append(row)
    summary["slices"] = {
        name: len(group) for name, group in sorted(slices.items())}
    for name in limits.required_slices:
        if name not in slices:
            checks.hold(
                "slice_quality",
                f"required slice {name!r} has no short records; "
                "a missing slice cannot hide behind the average")
    for name, group in sorted(slices.items()):
        if len(group) < limits.min_slice_records:
            checks.hold(
                "slice_quality",
                f"slice {name!r} has {len(group)} short records, "
                f"below the slice minimum "
                f"{limits.min_slice_records}; it passes unjudged "
                "or not at all")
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
        for r in short]
    _interval_check(
        checks, "latency_ratio", latency_ratios, limits.confidence,
        high_bound=limits.max_latency_ratio, summary=summary,
        prefix="latency_ratio")
    summary["candidate_short_p95_latency_ms"] = round(
        _percentile(
            [r["candidate_latency_ms"] for r in short], 0.95), 3)
    token_ratios = [
        r["candidate_output_tokens"] / r["baseline_output_tokens"]
        for r in short if r["baseline_output_tokens"] > 0]
    if len(token_ratios) < len(short):
        checks.hold(
            "output_tokens",
            "some short records have zero baseline output "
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
        for r in short]
    _interval_check(
        checks, "error_rate", error_deltas, limits.confidence,
        high_bound=limits.max_error_rate_delta, summary=summary,
        prefix="error_rate_delta")


def evaluate_context_promotion(
        candidate: Mapping | None = None,
        baseline: Mapping | None = None,
        surfaces: Sequence[Mapping] | None = None,
        records: Sequence[Mapping] | None = None,
        evaluated_at: str | None = None,
        thresholds: ContextGateThresholds | Mapping | None = None,
) -> dict:
    """Judge a candidate long context configuration.

    Returns a report dict with ``verdict`` (promote, hold, or
    reject), ``reasons`` naming every hold and reject, per check
    rows, and a ``summary`` with the recomputed extension and
    cache arithmetic, position bucket scores, long score and
    degradation measures, and short record paired outcome
    intervals when records were usable.
    """
    if thresholds is None:
        limits = ContextGateThresholds()
    elif isinstance(thresholds, Mapping):
        limits = ContextGateThresholds.from_dict(thresholds)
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
    _check_shape(cand_raw, cand, base, limits, checks, summary)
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
    _check_records(rows, cand_raw, cand, base, limits, checks,
                   summary)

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
        ("name", "version", "environment", "max_context_tokens",
         "original_context_tokens", "scaling_method",
         "scaling_factor")}
    summary["baseline"] = {
        key: base.get(key) for key in
        ("name", "version", "max_context_tokens",
         "scaling_method", "scaling_factor")}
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


def format_context_gate(report: Mapping) -> str:
    """Render a context gate report as plain text lines."""
    summary = report.get("summary", {})
    lines = [f"context gate: {report.get('verdict', 'unknown')}"]
    cand = summary.get("candidate", {})
    base = summary.get("baseline", {})
    if cand.get("name"):
        lines.append(
            f"  candidate: {cand.get('name')} "
            f"{cand.get('version')} (window "
            f"{cand.get('max_context_tokens')} from original "
            f"{cand.get('original_context_tokens')}, "
            f"{cand.get('scaling_method')} scaling "
            f"{cand.get('scaling_factor')}) vs baseline "
            f"{base.get('name')} {base.get('version')} (window "
            f"{base.get('max_context_tokens')})")
    for key, label in (
            ("extension_factor", "extension factor"),
            ("kv_bytes_per_token", "KV bytes per token"),
            ("kv_bytes_at_max_context",
             "KV bytes at the candidate window"),
            ("position_coverage_fraction",
             "position coverage fraction"),
            ("long_score_mean", "long score mean"),
            ("worst_bucket_score", "worst bucket score"),
            ("position_degradation", "position degradation"),
            ("quality_delta_mean", "short quality delta mean"),
            ("latency_ratio_mean", "short latency ratio mean"),
            ("long_p95_latency_ms", "long p95 latency ms"),
            ("output_token_ratio_mean", "output token ratio mean"),
            ("error_rate_delta_mean", "error rate delta mean"),
            ("short_records", "short records"),
            ("long_records", "long records")):
        if summary.get(key) is not None:
            lines.append(f"  {label}: {summary[key]}")
    for row in report.get("checks", []):
        if row["status"] != "pass":
            lines.append(
                f"  [{row['status']}] {row['check']}: "
                f"{row['reason']}")
    return "\n".join(lines)
