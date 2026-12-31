"""Quantization promotion gate for a compressed model artifact.

A quantized artifact is usually sold on two numbers: smaller and
faster. Both can be true while the deployment gets worse. The
artifact may come from a different base model or tokenizer than
the baseline it replaces, so the comparison measures a model
swap, not compression. The declared size may not match the
stated bit width and parameter count, so the saving is a label,
not bytes. Calibration may have run on the eval set itself, so
the quality number is memorized, or on too few samples to set
scales for the layers that matter. Quality may hold on average
while one slice collapses, latency may improve on average while
the p95 regresses, output may get longer so the token bill eats
the latency win, and peak memory may still exceed the device
once activations and the KV cache are counted. None of these
raise an error at load time; the model just serves worse.

This module judges whether a quantized candidate may replace
its full precision baseline. The caller supplies the candidate
identity, the baseline identity, and paired records: the same
cases run on both artifacts, with a score, a latency, an output
token count, and a success flag per side. The verdict is
promote only when every check passes:

- Identity: candidate and baseline must agree on base model
  name, version, and digest, tokenizer digest, parameter count,
  and environment, and their artifact digests must differ. A
  disagreement is reject, not a warning: a comparison across
  different weights says nothing about quantization. The
  candidate bit width must be below the baseline precision, and
  a named method must match the stated bit width where the
  method name carries one (an int8 method at 4 bits is a label
  error). Sub-8-bit weight quantization must state its group
  size, because the scales are part of the artifact.
- Size arithmetic: the declared candidate weight bytes must sit
  within a stated band around parameter_count times bits over
  eight. Far below that floor the artifact cannot hold the
  stated weights at the stated width; far above it the overhead
  has eaten the compression. The realized compression ratio
  against the baseline weight bytes must clear a floor, and
  peak memory on both sides must exceed the weight bytes it
  claims to hold, because activations and cache are not free.
  The peak memory ratio must clear a ceiling, and when the
  device memory is declared the candidate peak must fit inside
  a stated fraction of it, leaving headroom rather than
  planning to fill the device exactly.
- Calibration: methods that set scales from data must name a
  calibration dataset digest and a sample count at or above a
  floor; too few samples holds for a proper calibration run.
  Calibration that shares a digest with the eval set, or shares
  record ids with the paired eval cases, is reject: the
  quality evidence was in the training signal for the scales.
  Dynamic int8 is exempt, since it computes scales at runtime
  and has no calibration set to leak.
- Paired evidence: only records pinned to the candidate and
  baseline versions in the candidate environment count, with
  artifact digests checked when present; a record whose digest
  disagrees is reject, because it exercised a different
  artifact than the one being judged. Records of another
  version or environment are reported and ignored, so a staging
  run cannot vouch for production. Duplicate case ids hold.
- Quality: the paired score difference (candidate minus
  baseline) is judged by a confidence interval against a
  non-inferiority margin, overall and per slice. The whole
  interval above the margin passes, entirely below it rejects,
  and straddling it holds for more cases. A slice thinner than
  the slice minimum holds rather than passing unjudged, and
  required slices can be named so a missing slice cannot hide.
- Latency and output: the paired latency ratio interval must
  sit at or below a ceiling, the candidate p95 latency must
  clear an optional absolute budget, and the paired output
  token ratio interval must sit inside a band, because a
  candidate that answers at twice the length has not saved the
  latency it claims. The paired error rate difference interval
  must sit at or below its margin.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time; stale evidence
  holds, and a future dated measurement holds because the
  clocks disagree. The recorded rollback artifact must be the
  baseline artifact, so promotion never strands the deployment
  without the full precision weights to return to.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every
hold next to it, because calibration leakage should not wait
for a missing group size field before anyone hears about it.

The gate cannot prove the paired records ran on the hardware
the memory numbers describe, that the eval slices cover the
traffic production sends, or that the calibration set resembles
production inputs beyond not overlapping the eval set. Scores
are judged as supplied on a zero to one scale; a perplexity or
an unbounded metric must be transformed by the caller, and the
gate cannot tell a meaningful score from a flattering one.
Repeatedly adding cases until an interval passes and then
stopping spends the confidence the interval claims, the same
peeking caveat as the other interval gates: set the margins
and the minimums before looking at the records.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_METHOD_BITS = {
    "gptq": None, "awq": None, "nf4": 4, "fp8": 8,
    "int8_dynamic": 8, "int8_static": 8, "int4_weight_only": 4,
    "int8_weight_only": 8, "smoothquant": 8, "custom": None,
}
_CALIBRATION_EXEMPT = {"int8_dynamic"}
_PRECISION_BITS = {
    "fp32": 32, "float32": 32, "fp16": 16, "float16": 16,
    "bf16": 16, "bfloat16": 16, "fp8": 8, "int8": 8,
}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "base_model_name",
    "base_model_version", "base_model_digest", "tokenizer_digest",
    "artifact_digest", "method", "bits", "group_size", "scheme",
    "parameter_count", "weight_bytes", "peak_memory_bytes",
    "device_memory_bytes", "calibration_dataset_digest",
    "calibration_sample_count", "calibration_record_ids",
    "eval_dataset_digest", "measured_at", "rollback_artifact_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "base_model_name",
    "base_model_version", "base_model_digest", "tokenizer_digest",
    "artifact_digest", "precision", "bits", "parameter_count",
    "weight_bytes", "peak_memory_bytes",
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
class QuantizationGateThresholds:
    """Thresholds for ``evaluate_quantization_promotion``.

    Defaults are starting points, not standards. Margins and
    minimums should be set before looking at the records.
    """

    min_records: int = 30
    min_slice_records: int = 10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 1.05
    max_p95_latency_ms: float | None = None
    min_compression_ratio: float = 1.5
    max_memory_ratio: float = 0.8
    max_device_memory_fraction: float = 0.9
    min_calibration_samples: int = 128
    output_token_ratio_low: float = 0.9
    output_token_ratio_high: float = 1.1
    max_error_rate_delta: float = 0.01
    min_declared_to_theoretical_ratio: float = 0.75
    max_declared_to_theoretical_ratio: float = 1.4
    confidence: float = 0.95
    max_measurement_age_days: float = 30.0
    required_environment: str | None = None
    required_slices: tuple = ()

    def __post_init__(self) -> None:
        if isinstance(self.required_slices, (list, tuple)):
            object.__setattr__(
                self, "required_slices", tuple(self.required_slices))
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
            (self.min_compression_ratio > 0,
             "min_compression_ratio must be positive"),
            (0 < self.max_memory_ratio,
             "max_memory_ratio must be positive"),
            (0 < self.max_device_memory_fraction <= 1,
             "max_device_memory_fraction must sit in (0, 1]"),
            (self.min_calibration_samples >= 0,
             "min_calibration_samples must not be negative"),
            (0 < self.output_token_ratio_low
             <= self.output_token_ratio_high,
             "output token ratio band is empty"),
            (0 <= self.max_error_rate_delta <= 1,
             "max_error_rate_delta must sit in [0, 1]"),
            (0 < self.min_declared_to_theoretical_ratio
             <= self.max_declared_to_theoretical_ratio,
             "declared size band is empty"),
            (0 < self.confidence < 1,
             "confidence must sit in (0, 1)"),
            (self.max_measurement_age_days >= 0,
             "max_measurement_age_days must not be negative"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @classmethod
    def from_dict(cls, data: Mapping) -> "QuantizationGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown quantization gate thresholds: {sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_slices"] = list(self.required_slices)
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
                  "artifact_digest"):
        raw = record.get(field)
        side[field] = _digest(raw)
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 digest")
    for field in ("parameter_count", "weight_bytes",
                  "peak_memory_bytes"):
        raw = record.get(field)
        side[field] = raw if _is_int(raw) and raw > 0 else None
        if side[field] is None:
            checks.hold(
                label, f"{label} {field} must be a positive integer")
    return side


def _read_candidate(record: object, checks: _Checks) -> dict:
    cand = _read_side(record, "candidate", _CANDIDATE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return cand
    method = _text(record.get("method"))
    cand["method"] = method.lower() if method else None
    if cand["method"] is None:
        checks.hold("candidate", "candidate method is missing")
    elif cand["method"] not in _METHOD_BITS:
        checks.hold(
            "candidate",
            f"candidate method {cand['method']!r} is not a known "
            "quantization method; use custom with stated bits")
    bits = record.get("bits")
    cand["bits"] = bits if _is_int(bits) and bits in (2, 3, 4, 5, 6, 8) \
        else None
    if cand["bits"] is None:
        checks.hold(
            "candidate",
            "candidate bits must be one of 2, 3, 4, 5, 6, 8")
    elif cand["method"] in _METHOD_BITS:
        implied = _METHOD_BITS[cand["method"]]
        if implied is not None and implied != cand["bits"]:
            checks.reject(
                "method_bits",
                f"method {cand['method']} implies {implied} bits but "
                f"the candidate states {cand['bits']}")
    group = record.get("group_size")
    cand["group_size"] = group if _is_int(group) and group > 0 else None
    if group is not None and cand["group_size"] is None:
        checks.hold("candidate", "group_size must be a positive integer")
    elif cand["bits"] is not None and cand["bits"] < 8 \
            and cand["group_size"] is None:
        checks.hold(
            "candidate",
            "sub-8-bit candidate must state its group_size; the "
            "scales are part of the artifact")
    scheme = _text(record.get("scheme"))
    cand["scheme"] = scheme.lower() if scheme else None
    device = record.get("device_memory_bytes")
    cand["device_memory_bytes"] = (
        device if _is_int(device) and device > 0 else None)
    if device is not None and cand["device_memory_bytes"] is None:
        checks.hold(
            "candidate", "device_memory_bytes must be a positive integer")
    cand["eval_dataset_digest"] = _digest(
        record.get("eval_dataset_digest"))
    if record.get("eval_dataset_digest") is not None \
            and cand["eval_dataset_digest"] is None:
        checks.hold(
            "candidate",
            "eval_dataset_digest is not a SHA-256 digest")
    cand["measured_at"] = _parse_time(record.get("measured_at"))
    if cand["measured_at"] is None:
        checks.hold(
            "candidate",
            "candidate measured_at is missing or not ISO 8601")
    rollback = record.get("rollback_artifact_digest")
    cand["rollback_artifact_digest"] = _digest(rollback)
    if rollback is None:
        checks.hold(
            "rollback",
            "no rollback artifact recorded; promotion would strand "
            "the deployment without the baseline weights")
    elif cand["rollback_artifact_digest"] is None:
        checks.hold(
            "rollback",
            "rollback_artifact_digest is not a SHA-256 digest")
    return cand


def _read_baseline(record: object, checks: _Checks) -> dict:
    base = _read_side(record, "baseline", _BASELINE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return base
    precision = _text(record.get("precision"))
    base["precision"] = precision.lower() if precision else None
    if base["precision"] is None:
        checks.hold("baseline", "baseline precision is missing")
    elif base["precision"] not in _PRECISION_BITS:
        checks.hold(
            "baseline",
            f"baseline precision {base['precision']!r} is not known")
    bits = record.get("bits")
    if bits is None and base["precision"] in _PRECISION_BITS:
        bits = _PRECISION_BITS[base["precision"]]
    base["bits"] = bits if _is_int(bits) and bits > 0 else None
    if base["bits"] is None:
        checks.hold("baseline", "baseline bits cannot be determined")
    elif base["precision"] in _PRECISION_BITS \
            and _PRECISION_BITS[base["precision"]] != base["bits"]:
        checks.reject(
            "baseline_bits",
            f"baseline precision {base['precision']} implies "
            f"{_PRECISION_BITS[base['precision']]} bits but the "
            f"baseline states {base['bits']}")
    return base


def _check_identity(cand: dict, base: dict,
                    thresholds: QuantizationGateThresholds,
                    checks: _Checks) -> None:
    for field in ("base_model_name", "base_model_version",
                  "base_model_digest", "tokenizer_digest",
                  "parameter_count", "environment"):
        left, right = cand.get(field), base.get(field)
        if left is not None and right is not None and left != right:
            checks.reject(
                "identity",
                f"candidate and baseline disagree on {field}: "
                f"{left!r} vs {right!r}; the comparison would "
                "measure a model swap, not quantization")
    if cand.get("artifact_digest") and base.get("artifact_digest") \
            and cand["artifact_digest"] == base["artifact_digest"]:
        checks.reject(
            "identity",
            "candidate and baseline artifact digests are identical; "
            "there is no quantized artifact to promote")
    if cand.get("bits") and base.get("bits") \
            and cand["bits"] >= base["bits"]:
        checks.reject(
            "bits",
            f"candidate bits {cand['bits']} are not below baseline "
            f"bits {base['bits']}; nothing was compressed")
    if thresholds.required_environment is not None \
            and cand.get("environment") is not None \
            and cand["environment"] != thresholds.required_environment:
        checks.reject(
            "environment",
            f"candidate environment {cand['environment']!r} is not "
            f"the required {thresholds.required_environment!r}")
    rollback = cand.get("rollback_artifact_digest")
    if rollback and base.get("artifact_digest") \
            and rollback != base["artifact_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback artifact is not the baseline "
            "artifact; promotion would not return to the weights "
            "the evidence compares against")


def _check_size(cand: dict, base: dict,
                thresholds: QuantizationGateThresholds,
                checks: _Checks, summary: dict) -> None:
    if cand.get("parameter_count") and cand.get("bits") \
            and cand.get("weight_bytes"):
        theoretical = cand["parameter_count"] * cand["bits"] / 8
        ratio = cand["weight_bytes"] / theoretical
        summary["declared_to_theoretical_ratio"] = round(ratio, 4)
        summary["theoretical_weight_bytes"] = int(theoretical)
        if ratio < thresholds.min_declared_to_theoretical_ratio:
            checks.reject(
                "size_arithmetic",
                f"declared weight bytes are {ratio:.2f} of "
                "parameter_count times bits over eight; the artifact "
                "cannot hold the stated weights at the stated width")
        elif ratio > thresholds.max_declared_to_theoretical_ratio:
            checks.reject(
                "size_arithmetic",
                f"declared weight bytes are {ratio:.2f} of "
                "parameter_count times bits over eight; overhead "
                "has eaten the compression the bit width promises")
        else:
            checks.ok(
                "size_arithmetic",
                f"declared size is {ratio:.2f} of the theoretical "
                "size at the stated bit width")
    if cand.get("weight_bytes") and base.get("weight_bytes"):
        compression = base["weight_bytes"] / cand["weight_bytes"]
        summary["compression_ratio"] = round(compression, 4)
        if compression < thresholds.min_compression_ratio:
            checks.reject(
                "compression",
                f"compression ratio {compression:.2f} is below the "
                f"floor {thresholds.min_compression_ratio}; the "
                "saving does not justify a new artifact")
        else:
            checks.ok(
                "compression",
                f"compression ratio {compression:.2f} clears the "
                f"floor {thresholds.min_compression_ratio}")
    for label, side in (("candidate", cand), ("baseline", base)):
        if side.get("peak_memory_bytes") and side.get("weight_bytes") \
                and side["peak_memory_bytes"] <= side["weight_bytes"]:
            checks.reject(
                "peak_memory",
                f"{label} peak memory does not exceed its weight "
                "bytes; activations and cache are not free, so the "
                "measurement cannot describe serving this artifact")
    if cand.get("peak_memory_bytes") and base.get("peak_memory_bytes"):
        ratio = cand["peak_memory_bytes"] / base["peak_memory_bytes"]
        summary["peak_memory_ratio"] = round(ratio, 4)
        if ratio > thresholds.max_memory_ratio:
            checks.reject(
                "peak_memory",
                f"peak memory ratio {ratio:.2f} exceeds the "
                f"ceiling {thresholds.max_memory_ratio}; the "
                "weights shrank but serving memory did not")
        else:
            checks.ok(
                "peak_memory",
                f"peak memory ratio {ratio:.2f} within the ceiling "
                f"{thresholds.max_memory_ratio}")
    if cand.get("device_memory_bytes") and cand.get("peak_memory_bytes"):
        fraction = (cand["peak_memory_bytes"]
                    / cand["device_memory_bytes"])
        summary["device_memory_fraction"] = round(fraction, 4)
        if fraction > thresholds.max_device_memory_fraction:
            checks.reject(
                "device_memory",
                f"candidate peak memory fills {fraction:.2f} of "
                "the device, past the headroom fraction "
                f"{thresholds.max_device_memory_fraction}")
        else:
            checks.ok(
                "device_memory",
                f"candidate peak memory fills {fraction:.2f} of "
                "the device, inside the headroom fraction")


def _check_calibration(record: object, cand: dict, eval_case_ids: set,
                       thresholds: QuantizationGateThresholds,
                       checks: _Checks, summary: dict) -> None:
    if cand.get("method") in _CALIBRATION_EXEMPT:
        checks.ok(
            "calibration",
            f"method {cand['method']} sets scales at runtime and "
            "needs no calibration set")
        return
    if not isinstance(record, Mapping):
        return
    digest = _digest(record.get("calibration_dataset_digest"))
    if digest is None:
        checks.hold(
            "calibration",
            "calibration_dataset_digest is missing or not a "
            "SHA-256 digest; the scales came from somewhere "
            "unnamed")
    elif cand.get("eval_dataset_digest") \
            and digest == cand["eval_dataset_digest"]:
        checks.reject(
            "calibration",
            "calibration dataset digest equals the eval dataset "
            "digest; the quality evidence set the scales it is "
            "judged by")
    samples = record.get("calibration_sample_count")
    summary["calibration_sample_count"] = (
        samples if _is_int(samples) else None)
    if not _is_int(samples) or samples < 0:
        checks.hold(
            "calibration",
            "calibration_sample_count is missing or malformed")
    elif samples < thresholds.min_calibration_samples:
        checks.hold(
            "calibration",
            f"calibration used {samples} samples, below the floor "
            f"{thresholds.min_calibration_samples}; too few to set "
            "scales for the layers that matter")
    elif digest is not None:
        checks.ok(
            "calibration",
            f"calibration named by digest over {samples} samples")
    ids = record.get("calibration_record_ids")
    if ids is not None:
        if not isinstance(ids, (list, tuple)) \
                or not all(isinstance(item, str) for item in ids):
            checks.hold(
                "calibration",
                "calibration_record_ids must be a list of strings")
        else:
            overlap = sorted(set(ids) & eval_case_ids)
            summary["calibration_eval_overlap"] = len(overlap)
            if overlap:
                checks.reject(
                    "calibration",
                    f"calibration records overlap {len(overlap)} "
                    f"eval cases (first: {overlap[0]}); those "
                    "scores are memorized, not measured")


def _read_records(records: object, cand: dict, base: dict,
                  checks: _Checks, summary: dict) -> list[dict]:
    rows: list[dict] = []
    if records is None:
        checks.hold("records", "no paired records supplied")
        summary["n_records"] = 0
        summary["n_pinned_records"] = 0
        summary["n_ignored_records"] = 0
        return rows
    if not isinstance(records, Sequence) \
            or isinstance(records, (str, bytes)):
        checks.hold("records", "records must be a list")
        summary["n_records"] = 0
        summary["n_pinned_records"] = 0
        summary["n_ignored_records"] = 0
        return rows
    summary["n_records"] = len(records)
    ignored = 0
    seen: set = set()
    duplicates: set = set()
    malformed = 0
    for record in records:
        if not isinstance(record, Mapping):
            malformed += 1
            continue
        if set(record) - _RECORD_FIELDS:
            malformed += 1
            continue
        case_id = _text(record.get("case_id"))
        if case_id is None:
            malformed += 1
            continue
        if case_id in seen:
            duplicates.add(case_id)
        seen.add(case_id)
        pinned = (
            _text(record.get("candidate_version")) == cand.get("version")
            and _text(record.get("baseline_version"))
            == base.get("version")
            and _text(record.get("environment"))
            == cand.get("environment")
            and cand.get("version") is not None)
        if not pinned:
            ignored += 1
            continue
        for field, side in (("candidate_digest", cand),
                            ("baseline_digest", base)):
            raw = record.get(field)
            if raw is not None:
                parsed = _digest(raw)
                if parsed is None:
                    malformed += 1
                elif side.get("artifact_digest") \
                        and parsed != side["artifact_digest"]:
                    checks.reject(
                        "records",
                        f"record {case_id} {field} disagrees with "
                        "the identity; it exercised a different "
                        "artifact than the one being judged")
        row = {"case_id": case_id,
               "slice": _text(record.get("slice")) or "unsliced"}
        valid = True
        for field in ("baseline_score", "candidate_score"):
            value = record.get(field)
            if _is_number(value) and 0 <= value <= 1:
                row[field] = float(value)
            else:
                valid = False
        for field in ("baseline_latency_ms", "candidate_latency_ms"):
            value = record.get(field)
            if _is_number(value) and value > 0:
                row[field] = float(value)
            else:
                valid = False
        for field in ("baseline_output_tokens",
                      "candidate_output_tokens"):
            value = record.get(field)
            if _is_int(value) and value >= 0:
                row[field] = value
            else:
                valid = False
        for field in ("baseline_success", "candidate_success"):
            value = record.get(field)
            if isinstance(value, bool):
                row[field] = value
            else:
                valid = False
        if valid:
            rows.append(row)
        else:
            malformed += 1
    summary["n_pinned_records"] = len(rows)
    summary["n_ignored_records"] = ignored
    if duplicates:
        checks.hold(
            "records",
            f"duplicate case ids: {sorted(duplicates)[:5]}; one "
            "case counted twice spends confidence it did not earn")
    if malformed:
        checks.hold(
            "records",
            f"{malformed} records are malformed or carry unknown "
            "fields and cannot be judged")
    if ignored:
        checks.ok(
            "records",
            f"{ignored} records of another version or environment "
            "ignored; only pinned records count")
    return rows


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
            checks.ok(name, f"{name} interval [{low:.4f}, {high:.4f}] "
                            f"clears the bound {low_bound:.4f}")
        elif high < low_bound:
            checks.reject(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] sits "
                f"entirely below the bound {low_bound:.4f}")
        else:
            checks.hold(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] straddles "
                f"the bound {low_bound:.4f}; more cases decide it")
    if high_bound is not None:
        if high <= high_bound:
            checks.ok(name, f"{name} interval [{low:.4f}, {high:.4f}] "
                            f"within the bound {high_bound:.4f}")
        elif low > high_bound:
            checks.reject(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] sits "
                f"entirely past the bound {high_bound:.4f}")
        else:
            checks.hold(
                name,
                f"{name} interval [{low:.4f}, {high:.4f}] straddles "
                f"the bound {high_bound:.4f}; more cases decide it")


def _check_records(rows: list[dict],
                   thresholds: QuantizationGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if len(rows) < thresholds.min_records:
        checks.hold(
            "records",
            f"{len(rows)} pinned records, below the minimum "
            f"{thresholds.min_records}; a verdict would rest on "
            "too little evidence")
        if not rows:
            return
    quality = [r["candidate_score"] - r["baseline_score"] for r in rows]
    _interval_check(
        checks, "quality", quality, thresholds.confidence,
        low_bound=-thresholds.quality_margin, summary=summary,
        prefix="quality_delta")
    summary["baseline_score_mean"] = round(
        sum(r["baseline_score"] for r in rows) / len(rows), 6)
    summary["candidate_score_mean"] = round(
        sum(r["candidate_score"] for r in rows) / len(rows), 6)
    slices: dict[str, list[dict]] = {}
    for row in rows:
        slices.setdefault(row["slice"], []).append(row)
    summary["slices"] = {
        name: len(group) for name, group in sorted(slices.items())}
    for name in thresholds.required_slices:
        if name not in slices:
            checks.hold(
                "slice_quality",
                f"required slice {name!r} has no pinned records; "
                "a missing slice cannot hide behind the average")
    for name, group in sorted(slices.items()):
        if len(group) < thresholds.min_slice_records:
            checks.hold(
                "slice_quality",
                f"slice {name!r} has {len(group)} records, below "
                f"the slice minimum {thresholds.min_slice_records}; "
                "it passes unjudged or not at all")
            continue
        diffs = [r["candidate_score"] - r["baseline_score"]
                 for r in group]
        mean, low, high = _mean_ci(diffs, thresholds.confidence)
        bound = -thresholds.slice_quality_margin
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
    latency_ratios = [r["candidate_latency_ms"] / r["baseline_latency_ms"]
                      for r in rows]
    _interval_check(
        checks, "latency_ratio", latency_ratios, thresholds.confidence,
        high_bound=thresholds.max_latency_ratio, summary=summary,
        prefix="latency_ratio")
    p95 = _percentile([r["candidate_latency_ms"] for r in rows], 0.95)
    summary["candidate_p95_latency_ms"] = round(p95, 3)
    summary["baseline_p95_latency_ms"] = round(
        _percentile([r["baseline_latency_ms"] for r in rows], 0.95), 3)
    if thresholds.max_p95_latency_ms is not None:
        if p95 > thresholds.max_p95_latency_ms:
            checks.reject(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms exceeds the "
                f"budget {thresholds.max_p95_latency_ms} ms even "
                "if the mean ratio looks fine")
        else:
            checks.ok(
                "p95_latency",
                f"candidate p95 latency {p95:.1f} ms within the "
                f"budget {thresholds.max_p95_latency_ms} ms")
    token_ratios = [
        r["candidate_output_tokens"] / r["baseline_output_tokens"]
        for r in rows if r["baseline_output_tokens"] > 0]
    if len(token_ratios) < len(rows):
        checks.hold(
            "output_tokens",
            "some pinned records have zero baseline output tokens; "
            "the output length ratio cannot be judged on them")
    if token_ratios:
        mean, low, high = _mean_ci(token_ratios, thresholds.confidence)
        summary["output_token_ratio_mean"] = round(mean, 6)
        summary["output_token_ratio_ci_low"] = round(low, 6)
        summary["output_token_ratio_ci_high"] = round(high, 6)
        if low >= thresholds.output_token_ratio_low \
                and high <= thresholds.output_token_ratio_high:
            checks.ok(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] inside the band")
        elif high < thresholds.output_token_ratio_low \
                or low > thresholds.output_token_ratio_high:
            checks.reject(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] sits outside the band "
                f"[{thresholds.output_token_ratio_low}, "
                f"{thresholds.output_token_ratio_high}]; answer "
                "length changed enough to eat the saving or "
                "truncate the answer")
        else:
            checks.hold(
                "output_tokens",
                f"output token ratio interval [{low:.4f}, "
                f"{high:.4f}] straddles the band edge")
    error_deltas = [
        (0 if r["candidate_success"] else 1)
        - (0 if r["baseline_success"] else 1) for r in rows]
    _interval_check(
        checks, "error_rate", [float(v) for v in error_deltas],
        thresholds.confidence,
        high_bound=thresholds.max_error_rate_delta, summary=summary,
        prefix="error_rate_delta")


def evaluate_quantization_promotion(
        candidate: object = None, baseline: object = None,
        records: object = None, thresholds: object = None,
        evaluated_at: object = None) -> dict:
    """Judge whether a quantized candidate may replace its baseline.

    Returns a report dict with verdict promote, hold, or reject,
    the reasons list, per-check rows, a summary of the measured
    quantities, and the effective thresholds.
    """
    if thresholds is None:
        effective = QuantizationGateThresholds()
    elif isinstance(thresholds, QuantizationGateThresholds):
        effective = thresholds
    elif isinstance(thresholds, Mapping):
        effective = QuantizationGateThresholds.from_dict(thresholds)
    else:
        raise ValueError("thresholds must be a mapping or "
                         "QuantizationGateThresholds")
    checks = _Checks()
    summary: dict = {}
    cand = _read_candidate(candidate, checks)
    base = _read_baseline(baseline, checks)
    _check_identity(cand, base, effective, checks)
    _check_size(cand, base, effective, checks, summary)
    rows = _read_records(records, cand, base, checks, summary)
    _check_calibration(
        candidate, cand, {r["case_id"] for r in rows},
        effective, checks, summary)
    if rows:
        _check_records(rows, effective, checks, summary)
    else:
        checks.hold(
            "records",
            "no pinned records to judge; unpinned evidence cannot "
            "vouch for this candidate in this environment")
    evaluated = _parse_time(evaluated_at)
    if evaluated is None:
        checks.hold(
            "recency",
            "evaluated_at is missing or not ISO 8601; measurement "
            "age cannot be judged")
    elif cand.get("measured_at") is not None:
        age_days = (evaluated - cand["measured_at"]).total_seconds() \
            / 86400
        summary["measurement_age_days"] = round(age_days, 3)
        if age_days < 0:
            checks.hold(
                "recency",
                "measurement is future dated at the evaluation "
                "time; the clocks disagree")
        elif age_days > effective.max_measurement_age_days:
            checks.hold(
                "recency",
                f"measurement is {age_days:.1f} days old, past the "
                f"maximum {effective.max_measurement_age_days}; "
                "measure again before promoting")
        else:
            checks.ok(
                "recency",
                f"measurement is {age_days:.1f} days old, inside "
                "the maximum age")
    summary["candidate"] = {
        key: cand.get(key) for key in
        ("name", "version", "environment", "method", "bits",
         "group_size")}
    summary["baseline"] = {
        key: base.get(key) for key in
        ("name", "version", "precision", "bits")}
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
        "thresholds": effective.to_dict(),
    }


def format_quantization_gate(report: Mapping) -> str:
    """Render a quantization gate report as plain text lines."""
    summary = report.get("summary", {})
    lines = [f"quantization gate: {report.get('verdict', 'unknown')}"]
    cand = summary.get("candidate", {})
    base = summary.get("baseline", {})
    if cand.get("name"):
        lines.append(
            f"  candidate: {cand.get('name')} {cand.get('version')} "
            f"({cand.get('method')}, {cand.get('bits')} bits) vs "
            f"baseline {base.get('name')} {base.get('version')} "
            f"({base.get('precision')})")
    for key, label in (
            ("compression_ratio", "compression ratio"),
            ("declared_to_theoretical_ratio",
             "declared to theoretical size"),
            ("peak_memory_ratio", "peak memory ratio"),
            ("device_memory_fraction", "device memory fraction"),
            ("quality_delta_mean", "quality delta mean"),
            ("latency_ratio_mean", "latency ratio mean"),
            ("candidate_p95_latency_ms", "candidate p95 latency ms"),
            ("output_token_ratio_mean", "output token ratio mean"),
            ("error_rate_delta_mean", "error rate delta mean"),
            ("n_pinned_records", "pinned records")):
        if summary.get(key) is not None:
            lines.append(f"  {label}: {summary[key]}")
    for row in report.get("checks", []):
        if row["status"] != "pass":
            lines.append(
                f"  [{row['status']}] {row['check']}: {row['reason']}")
    return "\n".join(lines)
