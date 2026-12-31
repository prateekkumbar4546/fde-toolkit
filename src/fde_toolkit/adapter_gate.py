"""Adapter promotion gate for a LoRA style adapter.

An adapter looks like the safest possible model change: the base
weights do not move, the file is small, and rolling back is a
config flip. Each of those comforts hides a failure. The adapter
may have been trained against a different base model revision or
tokenizer than the one serving, so it loads cleanly and steers
weights it never saw. The rank may exceed the maximum rank the
serving stack was started with, so the adapter is refused, or
worse, silently not applied, at request time. The alpha and rank
may imply a scaling factor far from the one the training run
used, because a config was copied from another adapter. The
declared trainable parameter count may not match the bytes in
the file, or may be a large fraction of the base model, so the
small adapter is neither small nor an adapter. The training set
may contain the eval cases, so the quality number is memorized.
Quality may hold on average while one slice collapses, the
unmerged adapter may add latency on every token, and every
serving surface may already hold as many resident adapters as
its memory budget allows, so promoting this one evicts another
tenant. None of these raise an error at training time; the
deployment just serves worse, or serves the base model while
reporting the adapter version.

This module judges whether a candidate adapter may replace the
incumbent adapter on the same base model. The caller supplies
the candidate identity, the incumbent identity, the serving
surfaces that will load it, and paired records: the same cases
run with each adapter, with a score, a latency, an output token
count, and a success flag per side. The verdict is promote only
when every check passes:

- Identity: candidate and incumbent must agree on base model
  name, version, and digest, tokenizer digest, base parameter
  count, and environment, and their adapter digests must
  differ. A disagreement is reject, not a warning: an adapter
  trained on other weights says nothing about this deployment.
  A candidate marked merged is reject here, because a merged
  artifact is a checkpoint, not an adapter, and rank, slot,
  and surface checks would be judging a file that no longer
  exists in that form.
- Configuration arithmetic: rank and alpha must be positive,
  the scaling mode must be named (standard alpha over rank, or
  rank stabilized alpha over the square root of rank), and a
  declared scale must match the scale the stated alpha, rank,
  and mode imply. The effective scale must sit under a stated
  ceiling. Target modules must be named from the known module
  vocabulary with no duplicates, dropout must sit in [0, 1),
  and the bias mode must be a known one. An unknown module
  name holds, because the gate cannot tell a typo from a
  custom module, and a typo trains nothing.
- Size arithmetic: the declared adapter bytes must sit within
  a stated band around trainable parameter count times bytes
  per parameter at the stated precision. Far below that floor
  the file cannot hold the stated parameters; far above it
  something else is in the file. The trainable fraction of
  the base model must sit under a stated ceiling, because an
  adapter carrying a fifth of the base parameters has given
  up the property that made it cheap to serve and roll back.
- Training provenance: the training dataset must be named by
  digest, disjoint from the eval dataset digest, and its
  record ids, when the eval cases are known, must not overlap
  them. Overlap is reject: the quality evidence was in the
  training signal. Missing provenance holds.
- Serving surfaces: every declared surface must agree with
  the candidate on environment, base model digest, and
  tokenizer digest, must accept the candidate rank within its
  stated maximum rank, and must have room for the candidate:
  a free adapter slot, or the incumbent resident so the
  candidate takes its slot, and resident adapter bytes after
  the swap inside the stated memory budget. A surface that
  cannot load the adapter is reject, because promotion would
  leave that surface on the incumbent, or on the bare base
  model, while the version string says otherwise. Required
  surfaces can be named so a missing surface cannot hide.
- Paired evidence: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  adapter digests checked when present; a record whose digest
  disagrees is reject, because it exercised a different
  adapter than the one being judged. Records of another
  version or environment are reported and ignored. Duplicate
  case ids hold.
- Quality, latency, and output: the paired score difference
  is judged by a confidence interval against a non-inferiority
  margin, overall and per slice. The paired latency ratio
  interval must sit at or below a ceiling, since an unmerged
  adapter pays its overhead on every token, with an optional
  absolute p95 budget. The paired output token ratio interval
  must sit inside a band, and the paired error rate difference
  interval must sit at or below its margin.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time; stale or future
  dated evidence holds. The recorded rollback adapter must be
  the incumbent adapter, so promotion never strands the
  deployment without the adapter the evidence compares
  against.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every
hold next to it, because training leakage should not wait for a
missing surface list before anyone hears about it.

The gate cannot prove the adapter file contains the weights
its digest names, that the target modules exist in the base
architecture beyond being known names, that the paired records
ran with the adapter actually applied rather than silently
skipped, or that the eval slices cover production traffic.
Scores are judged as supplied on a zero to one scale. The
trainable parameter count is checked against the file size
and the base size, not recomputed from the architecture,
because layer widths are not supplied; a count that is wrong
in a way that keeps both ratios plausible will pass. Set the
margins and minimums before looking at the records: adding
cases until an interval passes spends the confidence the
interval claims.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_ADAPTER_TYPES = {"lora", "dora"}
_SCALING_MODES = {"standard", "rslora"}
_BIAS_MODES = {"none", "all", "lora_only"}
_PRECISION_BITS = {
    "fp32": 32, "float32": 32, "fp16": 16, "float16": 16,
    "bf16": 16, "bfloat16": 16,
}
_KNOWN_MODULES = {
    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
    "gate_proj", "up_proj", "down_proj", "fc1", "fc2",
    "c_attn", "c_proj", "c_fc", "query", "key", "value",
    "dense", "lm_head", "embed_tokens", "wte", "wpe",
    "in_proj", "qkv_proj", "gate_up_proj", "shared_expert",
}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "base_model_name",
    "base_model_version", "base_model_digest", "tokenizer_digest",
    "base_parameter_count", "adapter_digest", "adapter_type",
    "merged", "rank", "alpha", "scaling_mode", "declared_scale",
    "target_modules", "dropout", "bias", "precision", "bits",
    "trainable_parameter_count", "adapter_bytes",
    "training_dataset_digest", "training_record_ids",
    "eval_dataset_digest", "measured_at", "rollback_adapter_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "base_model_name",
    "base_model_version", "base_model_digest", "tokenizer_digest",
    "base_parameter_count", "adapter_digest", "adapter_type",
    "rank", "alpha", "scaling_mode", "target_modules",
    "precision", "bits", "trainable_parameter_count",
    "adapter_bytes",
}
_SURFACE_FIELDS = {
    "name", "environment", "base_model_digest", "tokenizer_digest",
    "max_rank", "adapter_slots", "resident_adapter_digests",
    "resident_adapter_bytes", "adapter_memory_budget_bytes",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "baseline_score", "candidate_score", "baseline_latency_ms",
    "candidate_latency_ms", "baseline_output_tokens",
    "candidate_output_tokens", "baseline_success",
    "candidate_success",
}


@dataclass(frozen=True)
class AdapterGateThresholds:
    """Thresholds for ``evaluate_adapter_promotion``.

    Defaults are starting points, not standards. Margins and
    minimums should be set before looking at the records.
    """

    min_records: int = 30
    min_slice_records: int = 10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 1.10
    max_p95_latency_ms: float | None = None
    max_trainable_fraction: float = 0.05
    max_effective_scale: float = 8.0
    min_declared_to_theoretical_ratio: float = 0.75
    max_declared_to_theoretical_ratio: float = 1.4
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
            (0 < self.max_trainable_fraction <= 1,
             "max_trainable_fraction must sit in (0, 1]"),
            (self.max_effective_scale > 0,
             "max_effective_scale must be positive"),
            (0 < self.min_declared_to_theoretical_ratio
             <= self.max_declared_to_theoretical_ratio,
             "declared size band is empty"),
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
    def from_dict(cls, data: Mapping) -> "AdapterGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown adapter gate thresholds: {sorted(unknown)}")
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
    for field in ("name", "version", "environment", "base_model_name",
                  "base_model_version"):
        side[field] = _text(record.get(field))
        if side[field] is None:
            checks.hold(label, f"{label} {field} is missing")
    for field in ("base_model_digest", "tokenizer_digest",
                  "adapter_digest"):
        side[field] = _digest(record.get(field))
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 digest")
    for field in ("base_parameter_count",
                  "trainable_parameter_count", "adapter_bytes"):
        raw = record.get(field)
        side[field] = raw if _is_int(raw) and raw > 0 else None
        if side[field] is None:
            checks.hold(
                label, f"{label} {field} must be a positive integer")
    adapter_type = _text(record.get("adapter_type"))
    side["adapter_type"] = adapter_type.lower() if adapter_type else None
    if side["adapter_type"] is None:
        checks.hold(label, f"{label} adapter_type is missing")
    elif side["adapter_type"] not in _ADAPTER_TYPES:
        checks.hold(
            label,
            f"{label} adapter_type {side['adapter_type']!r} is not "
            "known; this gate judges lora and dora adapters")
    rank = record.get("rank")
    side["rank"] = rank if _is_int(rank) and rank > 0 else None
    if side["rank"] is None:
        checks.hold(label, f"{label} rank must be a positive integer")
    alpha = record.get("alpha")
    side["alpha"] = float(alpha) if _is_number(alpha) and alpha > 0 \
        else None
    if side["alpha"] is None:
        checks.hold(label, f"{label} alpha must be a positive number")
    mode = _text(record.get("scaling_mode"))
    side["scaling_mode"] = mode.lower() if mode else None
    if side["scaling_mode"] is None:
        checks.hold(
            label,
            f"{label} scaling_mode is missing; alpha over rank and "
            "alpha over square root of rank are different adapters")
    elif side["scaling_mode"] not in _SCALING_MODES:
        checks.hold(
            label,
            f"{label} scaling_mode {side['scaling_mode']!r} is not "
            "known; use standard or rslora")
    modules = record.get("target_modules")
    side["target_modules"] = None
    if not isinstance(modules, (list, tuple)) or not modules:
        checks.hold(
            label, f"{label} target_modules must be a non-empty list")
    elif not all(_text(m) for m in modules):
        checks.hold(
            label, f"{label} target_modules must all be names")
    else:
        names = [str(m).strip() for m in modules]
        side["target_modules"] = names
        if len(set(names)) != len(names):
            checks.hold(
                label,
                f"{label} target_modules has duplicates: {names}")
        unknown_modules = sorted(set(names) - _KNOWN_MODULES)
        if unknown_modules:
            checks.hold(
                label,
                f"{label} target_modules names modules this gate "
                f"does not know: {unknown_modules}; a typo trains "
                "nothing and a custom module cannot be verified")
    precision = _text(record.get("precision"))
    side["precision"] = precision.lower() if precision else None
    if side["precision"] is None:
        checks.hold(label, f"{label} precision is missing")
    elif side["precision"] not in _PRECISION_BITS:
        checks.hold(
            label,
            f"{label} precision {side['precision']!r} is not known")
    bits = record.get("bits")
    if bits is None and side["precision"] in _PRECISION_BITS:
        bits = _PRECISION_BITS[side["precision"]]
    side["bits"] = bits if _is_int(bits) and bits > 0 else None
    if side["bits"] is None:
        checks.hold(label, f"{label} bits cannot be determined")
    elif side["precision"] in _PRECISION_BITS \
            and _PRECISION_BITS[side["precision"]] != side["bits"]:
        checks.reject(
            "precision_bits",
            f"{label} precision {side['precision']} implies "
            f"{_PRECISION_BITS[side['precision']]} bits but the "
            f"{label} states {side['bits']}")
    return side


def _effective_scale(side: dict) -> float | None:
    if side.get("rank") and side.get("alpha") \
            and side.get("scaling_mode") in _SCALING_MODES:
        if side["scaling_mode"] == "rslora":
            return side["alpha"] / math.sqrt(side["rank"])
        return side["alpha"] / side["rank"]
    return None


def _read_candidate(record: object, checks: _Checks) -> dict:
    cand = _read_side(record, "candidate", _CANDIDATE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return cand
    merged = record.get("merged")
    cand["merged"] = merged if isinstance(merged, bool) else None
    if cand["merged"] is None:
        checks.hold(
            "candidate",
            "candidate merged flag is missing; the gate must know "
            "whether the artifact is still an adapter")
    elif cand["merged"]:
        checks.reject(
            "merged",
            "candidate is merged into the base weights; that is a "
            "checkpoint, not an adapter, and rank, slot, and "
            "surface checks do not describe it")
    declared = record.get("declared_scale")
    cand["declared_scale"] = (
        float(declared) if _is_number(declared) and declared > 0
        else None)
    if declared is not None and cand["declared_scale"] is None:
        checks.hold(
            "candidate", "declared_scale must be a positive number")
    dropout = record.get("dropout")
    cand["dropout"] = float(dropout) if _is_number(dropout) else None
    if cand["dropout"] is None:
        checks.hold("candidate", "candidate dropout is missing")
    elif not 0 <= cand["dropout"] < 1:
        checks.reject(
            "dropout",
            f"candidate dropout {cand['dropout']} sits outside "
            "[0, 1); the training configuration is not the one "
            "that produced a usable adapter")
    bias = _text(record.get("bias"))
    cand["bias"] = bias.lower() if bias else None
    if cand["bias"] is None:
        checks.hold("candidate", "candidate bias mode is missing")
    elif cand["bias"] not in _BIAS_MODES:
        checks.hold(
            "candidate",
            f"candidate bias mode {cand['bias']!r} is not known; "
            "use none, all, or lora_only")
    cand["training_dataset_digest"] = _digest(
        record.get("training_dataset_digest"))
    if cand["training_dataset_digest"] is None:
        checks.hold(
            "training",
            "training_dataset_digest is missing or not a SHA-256 "
            "digest; provenance cannot be checked")
    cand["eval_dataset_digest"] = _digest(
        record.get("eval_dataset_digest"))
    if record.get("eval_dataset_digest") is not None \
            and cand["eval_dataset_digest"] is None:
        checks.hold(
            "candidate",
            "eval_dataset_digest is not a SHA-256 digest")
    training_ids = record.get("training_record_ids")
    cand["training_record_ids"] = None
    if not isinstance(training_ids, (list, tuple)) \
            or not training_ids:
        checks.hold(
            "training",
            "training_record_ids must be a non-empty list so "
            "overlap with the eval cases can be checked")
    elif not all(_text(item) for item in training_ids):
        checks.hold(
            "training", "training_record_ids must all be ids")
    else:
        cand["training_record_ids"] = [
            str(item).strip() for item in training_ids]
    cand["measured_at"] = _parse_time(record.get("measured_at"))
    if cand["measured_at"] is None:
        checks.hold(
            "candidate",
            "candidate measured_at is missing or not ISO 8601")
    rollback = record.get("rollback_adapter_digest")
    cand["rollback_adapter_digest"] = _digest(rollback)
    if rollback is None:
        checks.hold(
            "rollback",
            "no rollback adapter recorded; promotion would strand "
            "the deployment without the incumbent to return to")
    elif cand["rollback_adapter_digest"] is None:
        checks.hold(
            "rollback",
            "rollback_adapter_digest is not a SHA-256 digest")
    return cand


def _check_identity(cand: dict, base: dict,
                    thresholds: AdapterGateThresholds,
                    checks: _Checks) -> None:
    for field in ("base_model_name", "base_model_version",
                  "base_model_digest", "tokenizer_digest",
                  "base_parameter_count", "environment"):
        left, right = cand.get(field), base.get(field)
        if left is not None and right is not None and left != right:
            checks.reject(
                "identity",
                f"candidate and incumbent disagree on {field}: "
                f"{left!r} vs {right!r}; the adapter was trained "
                "against different weights than it would steer")
    if cand.get("adapter_digest") and base.get("adapter_digest") \
            and cand["adapter_digest"] == base["adapter_digest"]:
        checks.reject(
            "identity",
            "candidate and incumbent adapter digests are identical; "
            "there is no new adapter to promote")
    if cand.get("name") and cand.get("version") \
            and cand["name"] == base.get("name") \
            and cand["version"] == base.get("version"):
        checks.reject(
            "identity",
            "candidate carries the incumbent name and version; "
            "two different adapters under one version string "
            "cannot be told apart in serving or in records")
    if thresholds.required_environment is not None \
            and cand.get("environment") is not None \
            and cand["environment"] != thresholds.required_environment:
        checks.reject(
            "environment",
            f"candidate environment {cand['environment']!r} is not "
            f"the required {thresholds.required_environment!r}")
    rollback = cand.get("rollback_adapter_digest")
    if rollback and base.get("adapter_digest") \
            and rollback != base["adapter_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback adapter is not the incumbent "
            "adapter; promotion would not return to the adapter "
            "the evidence compares against")


def _check_config_and_size(cand: dict, base: dict,
                           thresholds: AdapterGateThresholds,
                           checks: _Checks, summary: dict) -> None:
    scale = _effective_scale(cand)
    if scale is not None:
        summary["effective_scale"] = round(scale, 6)
        declared = cand.get("declared_scale")
        if declared is not None and abs(declared - scale) \
                > 0.01 * max(scale, declared):
            checks.reject(
                "scale",
                f"declared scale {declared} does not match alpha "
                f"{cand['alpha']} and rank {cand['rank']} under "
                f"{cand['scaling_mode']} scaling, which imply "
                f"{scale:.4f}; the config was copied from another "
                "adapter or the training run used another scale")
        elif scale > thresholds.max_effective_scale:
            checks.reject(
                "scale",
                f"effective scale {scale:.4f} exceeds the ceiling "
                f"{thresholds.max_effective_scale}; the adapter "
                "update would dominate the base weights it steers")
        else:
            checks.ok(
                "scale",
                f"effective scale {scale:.4f} from alpha "
                f"{cand['alpha']} and rank {cand['rank']} under "
                f"{cand['scaling_mode']} scaling")
    base_scale = _effective_scale(base)
    if base_scale is not None:
        summary["baseline_effective_scale"] = round(base_scale, 6)
    if cand.get("trainable_parameter_count") and cand.get("bits") \
            and cand.get("adapter_bytes"):
        theoretical = cand["trainable_parameter_count"] \
            * cand["bits"] / 8
        ratio = cand["adapter_bytes"] / theoretical
        summary["declared_to_theoretical_ratio"] = round(ratio, 4)
        summary["theoretical_adapter_bytes"] = int(theoretical)
        if ratio < thresholds.min_declared_to_theoretical_ratio:
            checks.reject(
                "size_arithmetic",
                f"declared adapter bytes are {ratio:.2f} of "
                "trainable parameters times bits over eight; the "
                "file cannot hold the stated parameters")
        elif ratio > thresholds.max_declared_to_theoretical_ratio:
            checks.reject(
                "size_arithmetic",
                f"declared adapter bytes are {ratio:.2f} of "
                "trainable parameters times bits over eight; "
                "something beyond the adapter weights is in the "
                "file")
        else:
            checks.ok(
                "size_arithmetic",
                f"declared size is {ratio:.2f} of the theoretical "
                "size at the stated precision")
    if cand.get("trainable_parameter_count") \
            and cand.get("base_parameter_count"):
        fraction = cand["trainable_parameter_count"] \
            / cand["base_parameter_count"]
        summary["trainable_fraction"] = round(fraction, 6)
        if fraction > thresholds.max_trainable_fraction:
            checks.reject(
                "trainable_fraction",
                f"trainable parameters are {fraction:.4f} of the "
                f"base model, past the ceiling "
                f"{thresholds.max_trainable_fraction}; this is not "
                "the small, cheap to roll back artifact an adapter "
                "promotion assumes")
        else:
            checks.ok(
                "trainable_fraction",
                f"trainable parameters are {fraction:.4f} of the "
                "base model")


def _check_training(cand: dict, eval_case_ids: set,
                    checks: _Checks) -> None:
    training = cand.get("training_dataset_digest")
    evaluation = cand.get("eval_dataset_digest")
    if training and evaluation and training == evaluation:
        checks.reject(
            "training_leakage",
            "training dataset digest equals the eval dataset "
            "digest; the quality evidence was in the training "
            "signal")
    training_ids = cand.get("training_record_ids")
    if training_ids:
        overlap = sorted(set(training_ids) & eval_case_ids)
        if overlap:
            checks.reject(
                "training_leakage",
                f"training record ids overlap the eval cases: "
                f"{overlap[:5]}; the quality evidence was in the "
                "training signal")
        elif eval_case_ids:
            checks.ok(
                "training_leakage",
                "training record ids are disjoint from the eval "
                "cases")


def _check_surfaces(surfaces: object, cand: dict, base: dict,
                    thresholds: AdapterGateThresholds,
                    checks: _Checks, summary: dict) -> None:
    if not isinstance(surfaces, (list, tuple)) or not surfaces:
        checks.hold(
            "surfaces",
            "no serving surfaces declared; promotion cannot be "
            "checked against the places the adapter must load")
        return
    names: list[str] = []
    for index, raw in enumerate(surfaces):
        label = f"surface {index + 1}"
        if not isinstance(raw, Mapping):
            checks.hold("surfaces", f"{label} is not an object")
            continue
        unknown = sorted(set(raw) - _SURFACE_FIELDS)
        if unknown:
            checks.hold(
                "surfaces", f"{label} has unknown fields: {unknown}")
        name = _text(raw.get("name"))
        if name is None:
            checks.hold("surfaces", f"{label} name is missing")
            continue
        label = f"surface {name}"
        names.append(name)
        environment = _text(raw.get("environment"))
        if environment is None:
            checks.hold("surfaces", f"{label} environment is missing")
        elif cand.get("environment") \
                and environment != cand["environment"]:
            checks.reject(
                "surfaces",
                f"{label} environment {environment!r} is not the "
                f"candidate environment {cand['environment']!r}")
        for field in ("base_model_digest", "tokenizer_digest"):
            digest = _digest(raw.get(field))
            if digest is None:
                checks.hold(
                    "surfaces",
                    f"{label} {field} is missing or not a SHA-256 "
                    "digest")
            elif cand.get(field) and digest != cand[field]:
                checks.reject(
                    "surfaces",
                    f"{label} disagrees with the candidate on "
                    f"{field}; that surface would load the adapter "
                    "onto different weights or tokens")
        max_rank = raw.get("max_rank")
        max_rank = max_rank if _is_int(max_rank) and max_rank > 0 \
            else None
        if max_rank is None:
            checks.hold(
                "surfaces",
                f"{label} max_rank must be a positive integer; the "
                "serving stack limit is part of the promotion")
        elif cand.get("rank") and cand["rank"] > max_rank:
            checks.reject(
                "surfaces",
                f"{label} accepts rank up to {max_rank} but the "
                f"candidate rank is {cand['rank']}; that surface "
                "would refuse the adapter or serve without it")
        slots = raw.get("adapter_slots")
        slots = slots if _is_int(slots) and slots > 0 else None
        if slots is None:
            checks.hold(
                "surfaces",
                f"{label} adapter_slots must be a positive integer")
        resident_raw = raw.get("resident_adapter_digests")
        resident: list[str] | None = None
        if not isinstance(resident_raw, (list, tuple)):
            checks.hold(
                "surfaces",
                f"{label} resident_adapter_digests must be a list")
        elif not all(_digest(item) for item in resident_raw):
            checks.hold(
                "surfaces",
                f"{label} resident_adapter_digests must all be "
                "SHA-256 digests")
        else:
            resident = [_digest(item) for item in resident_raw]
            if len(set(resident)) != len(resident):
                checks.hold(
                    "surfaces",
                    f"{label} resident_adapter_digests has "
                    "duplicates")
        resident_bytes = raw.get("resident_adapter_bytes")
        resident_bytes = resident_bytes if _is_int(resident_bytes) \
            and resident_bytes >= 0 else None
        if resident_bytes is None:
            checks.hold(
                "surfaces",
                f"{label} resident_adapter_bytes must be a "
                "non-negative integer")
        budget = raw.get("adapter_memory_budget_bytes")
        budget = budget if _is_int(budget) and budget > 0 else None
        if budget is None:
            checks.hold(
                "surfaces",
                f"{label} adapter_memory_budget_bytes must be a "
                "positive integer")
        if resident is not None and cand.get("adapter_digest") \
                and cand["adapter_digest"] in resident:
            checks.reject(
                "surfaces",
                f"{label} already holds the candidate adapter "
                "resident; promotion there is not the change the "
                "evidence describes")
        incumbent_resident = bool(
            resident is not None and base.get("adapter_digest")
            and base["adapter_digest"] in resident)
        if slots is not None and resident is not None:
            if len(resident) > slots:
                checks.reject(
                    "surfaces",
                    f"{label} holds {len(resident)} resident "
                    f"adapters in {slots} slots; the surface is "
                    "already over its stated capacity")
            elif not incumbent_resident and len(resident) >= slots:
                checks.reject(
                    "surfaces",
                    f"{label} has no free adapter slot and does not "
                    "hold the incumbent, so the candidate has "
                    "nowhere to load without evicting another "
                    "adapter")
        if resident_bytes is not None and budget is not None \
                and cand.get("adapter_bytes"):
            after = resident_bytes + cand["adapter_bytes"]
            if incumbent_resident and base.get("adapter_bytes"):
                after -= base["adapter_bytes"]
            if after > budget:
                checks.reject(
                    "surfaces",
                    f"{label} resident adapter bytes after the swap "
                    f"would be {after}, past the budget {budget}; "
                    "promoting this adapter evicts or starves "
                    "another resident adapter")
    if len(set(names)) != len(names):
        checks.hold("surfaces", "surface names are duplicated")
    summary["surfaces"] = len(names)
    for required in thresholds.required_surfaces:
        if required not in names:
            checks.hold(
                "surfaces",
                f"required surface {required!r} is not declared")


def _read_records(records: object, cand: dict, base: dict,
                  checks: _Checks, summary: dict) -> list[dict]:
    rows: list[dict] = []
    if not isinstance(records, (list, tuple)) or not records:
        checks.hold("records", "paired records are missing")
        return rows
    seen: set[str] = set()
    ignored = 0
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            checks.hold("records", f"record {index + 1} is not an object")
            continue
        unknown = sorted(set(raw) - _RECORD_FIELDS)
        if unknown:
            checks.hold(
                "records",
                f"record {index + 1} has unknown fields: {unknown}")
            continue
        case_id = _text(raw.get("case_id"))
        slice_name = _text(raw.get("slice"))
        if case_id is None or slice_name is None:
            checks.hold(
                "records",
                f"record {index + 1} needs a case_id and a slice")
            continue
        if case_id in seen:
            checks.hold(
                "records", f"duplicate case id {case_id!r}")
            continue
        seen.add(case_id)
        if raw.get("candidate_version") != cand.get("version") \
                or raw.get("baseline_version") != base.get("version") \
                or raw.get("environment") != cand.get("environment"):
            ignored += 1
            continue
        digest_ok = True
        for field, side in (("candidate_digest", cand),
                            ("baseline_digest", base)):
            if raw.get(field) is not None:
                digest = _digest(raw.get(field))
                if digest is None:
                    checks.hold(
                        "records",
                        f"record {case_id} {field} is not a SHA-256 "
                        "digest")
                    digest_ok = False
                elif side.get("adapter_digest") \
                        and digest != side["adapter_digest"]:
                    checks.reject(
                        "records",
                        f"record {case_id} {field} disagrees with "
                        "the identity being judged; it exercised a "
                        "different adapter")
                    digest_ok = False
        if not digest_ok:
            continue
        numeric = {}
        valid = True
        for field in ("baseline_score", "candidate_score"):
            value = raw.get(field)
            if not _is_number(value) or not 0 <= value <= 1:
                valid = False
            else:
                numeric[field] = float(value)
        for field in ("baseline_latency_ms", "candidate_latency_ms"):
            value = raw.get(field)
            if not _is_number(value) or value <= 0:
                valid = False
            else:
                numeric[field] = float(value)
        for field in ("baseline_output_tokens",
                      "candidate_output_tokens"):
            value = raw.get(field)
            if not _is_int(value) or value <= 0:
                valid = False
            else:
                numeric[field] = value
        for field in ("baseline_success", "candidate_success"):
            value = raw.get(field)
            if not isinstance(value, bool):
                valid = False
            else:
                numeric[field] = value
        if not valid:
            checks.hold(
                "records",
                f"record {case_id} has malformed score, latency, "
                "token, or success values")
            continue
        rows.append({"case_id": case_id, "slice": slice_name,
                     **numeric})
    summary["records"] = len(rows)
    summary["ignored_records"] = ignored
    if ignored:
        checks.hold(
            "records",
            f"{ignored} records were pinned to another version or "
            "environment and do not count as evidence")
    return rows


def _interval_check(checks: _Checks, name: str, values: list,
                    confidence: float, *, floor: float | None = None,
                    ceiling: float | None = None,
                    summary: dict, key: str) -> None:
    mean, low, high = _mean_ci(values, confidence)
    summary[key] = {
        "mean": round(mean, 6), "low": round(low, 6),
        "high": round(high, 6), "n": len(values),
    }
    if floor is not None and high < floor:
        checks.reject(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] sits below "
            f"the floor {floor}")
    elif ceiling is not None and low > ceiling:
        checks.reject(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] sits above "
            f"the ceiling {ceiling}")
    elif (floor is not None and low < floor) \
            or (ceiling is not None and high > ceiling):
        checks.hold(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] straddles "
            "its bound; more paired cases are needed instead of "
            "a guess")
    else:
        checks.ok(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] clears its "
            "bound")


def _check_records(rows: list[dict],
                   thresholds: AdapterGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if len(rows) < thresholds.min_records:
        checks.hold(
            "records",
            f"{len(rows)} pinned paired records, below the "
            f"minimum {thresholds.min_records}; a verdict would "
            "rest on too few cases")
        return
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
                f"slice {name!r} has {len(group)} records, below "
                f"the slice minimum {thresholds.min_slice_records}; "
                "it would pass unjudged")
        else:
            _interval_check(
                checks, f"slice_quality:{name}",
                [r["candidate_score"] - r["baseline_score"]
                 for r in group],
                thresholds.confidence,
                floor=-thresholds.slice_quality_margin,
                summary=summary, key=f"slice_quality_delta:{name}")
    _interval_check(
        checks, "latency_ratio",
        [r["candidate_latency_ms"] / r["baseline_latency_ms"]
         for r in rows],
        thresholds.confidence, ceiling=thresholds.max_latency_ratio,
        summary=summary, key="latency_ratio")
    p95 = _percentile([r["candidate_latency_ms"] for r in rows], 0.95)
    summary["candidate_p95_latency_ms"] = round(p95, 4)
    if thresholds.max_p95_latency_ms is not None:
        if p95 > thresholds.max_p95_latency_ms:
            checks.reject(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms exceeds the "
                f"budget {thresholds.max_p95_latency_ms} ms")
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


def evaluate_adapter_promotion(candidate: object = None,
                               baseline: object = None,
                               surfaces: object = None,
                               records: object = None,
                               evaluated_at: object = None,
                               thresholds: object = None) -> dict:
    """Judge whether a candidate adapter may replace the incumbent.

    Returns a report dict with verdict promote, hold, or reject,
    a checks list naming every pass, hold, and reject, and a
    summary of the measured quantities. Missing or malformed
    evidence holds; measured disagreements reject, and a reject
    still reports next to any holds.
    """
    if thresholds is None:
        limits = AdapterGateThresholds()
    elif isinstance(thresholds, AdapterGateThresholds):
        limits = thresholds
    elif isinstance(thresholds, Mapping):
        limits = AdapterGateThresholds.from_dict(thresholds)
    else:
        raise ValueError("thresholds must be a mapping or "
                         "AdapterGateThresholds")
    checks = _Checks()
    summary: dict = {}
    cand = _read_candidate(candidate, checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS, checks)
    _check_identity(cand, base, limits, checks)
    _check_config_and_size(cand, base, limits, checks, summary)
    _check_surfaces(surfaces, cand, base, limits, checks, summary)
    rows = _read_records(records, cand, base, checks, summary)
    _check_training(cand, {row["case_id"] for row in rows}, checks)
    _check_records(rows, limits, checks, summary)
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
            "name": cand.get("name"), "version": cand.get("version"),
            "environment": cand.get("environment"),
            "adapter_type": cand.get("adapter_type"),
            "rank": cand.get("rank"),
        },
        "baseline": {
            "name": base.get("name"), "version": base.get("version"),
            "rank": base.get("rank"),
        },
        "summary": summary,
        "checks": checks.rows,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_adapter_gate(report: Mapping) -> str:
    """Render an adapter gate report as plain text lines."""
    lines = [f"adapter gate: {report.get('verdict', 'unknown')}"]
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    lines.append(
        f"candidate {candidate.get('name')} "
        f"{candidate.get('version')} rank {candidate.get('rank')} "
        f"over incumbent {baseline.get('name')} "
        f"{baseline.get('version')} rank {baseline.get('rank')}")
    summary = report.get("summary") or {}
    for key in ("records", "ignored_records", "surfaces",
                "effective_scale", "trainable_fraction",
                "declared_to_theoretical_ratio",
                "candidate_p95_latency_ms", "measurement_age_days"):
        if key in summary:
            lines.append(f"{key}: {summary[key]}")
    for key in ("quality_delta", "latency_ratio",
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
