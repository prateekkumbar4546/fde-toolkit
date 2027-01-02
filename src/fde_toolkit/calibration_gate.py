"""Confidence calibration promotion gate.

A model can get more accurate and less trustworthy at the same
time. If the number attached to an answer says 0.95 and answers at
that level are right 80 percent of the time, every downstream
decision that thresholds on confidence is mispriced: auto-approval
fires too often, abstention fires too rarely, and a human reviewer
learns to ignore the number. Recalibration (temperature scaling,
Platt scaling, isotonic or binned mapping fitted on held out data)
is supposed to fix that, but the fix has its own failure modes.
The mapping may be fitted on the eval cases themselves, so the
reported calibration error measures memorization. The headline
expected calibration error may be computed with a bin count nobody
declared, or copied from an older run, so it does not recompute
from the records. A constant confidence near the base rate can
post a small calibration error while saying nothing about which
answers are right. One slice can stay badly overconfident while
the average looks fine. And a candidate that improves the average
gap while making high confidence answers less reliable has traded
the number people act on for the number in the launch note.

This module judges whether a candidate recalibration may replace
the incumbent calibration for the same model. The caller supplies
the candidate identity, the incumbent identity, the serving
surfaces that will run the mapping, and paired records: the same
cases scored under both mappings, with a confidence per side and
whether the answer was correct. Confidence here means the stated
probability that the produced answer is correct, on a zero to one
scale. The verdict is promote only when every check passes:

- Identity: candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, and environment, and
  their configuration digests and versions must differ. Evidence
  measured under other weights says nothing about this mapping.
- Mapping shape: the candidate method must be named and known
  (temperature, platt, isotonic, binned). Temperature must sit
  inside stated bounds and must not be exactly one, a Platt slope
  must be positive so the mapping stays monotone, and isotonic or
  binned edges must increase strictly inside [0, 1] with mapped
  values non-decreasing inside [0, 1]. A mapping that can invert
  the confidence order is refused before any record is read.
- Fit provenance: the fit dataset digest must differ from the
  eval dataset digest, declared fit record ids must be disjoint
  from the eval case ids, the fit sample must clear a stated
  minimum, and the fit must predate the measurement. Fitting on
  the eval cases rejects, because that calibration error is not
  evidence about unseen traffic.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, model digest, and tokenizer digest,
  must list the candidate method as supported, and must accept
  the declared evaluation bin count. A candidate mapping already
  resident on a surface rejects.
- Paired evidence: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  configuration digests checked when present. Duplicate case ids
  hold, and confidences outside [0, 1] reject.
- Recomputed headline numbers: declared expected calibration
  error (ECE), Brier score, mean confidence, and accuracy must
  match the values recomputed from the candidate records at the
  declared bin count within a stated tolerance. A headline that
  does not recompute rejects, whatever its value.
- Calibration quality: ECE is judged by a deterministic paired
  bootstrap interval against a ceiling, so a point estimate
  inside the ceiling with an interval straddling it holds for
  more records instead of promoting on noise. The maximum bin
  gap, the signed mean gap (overconfidence minus underconfidence
  must not cancel into a pass), per slice ECE and signed gap,
  Brier skill against the base rate, log loss skill against the
  base rate, and the rank discrimination of confidence against
  correctness (AUC) must each clear their bound. Confidence
  spread and the largest single value share guard against a
  near constant mapping that is calibrated by saying nothing.
- Decisions people take on the number: at a stated selective
  threshold, coverage and covered accuracy must clear floors,
  and the error rate among high confidence answers must sit
  under a ceiling with enough high confidence records to judge.
  Adjacent occupied bins whose accuracy drops sharply as
  confidence rises reject, because the number then points the
  wrong way.
- Improvement over the incumbent: the paired bootstrap interval
  on the ECE difference must sit at or below the negative of a
  stated minimum improvement, and the interval on the Brier
  difference must sit at or below its stated maximum. An
  interval straddling the bound holds; one entirely past it
  rejects.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time, the fit inside its
  own, and the recorded rollback configuration must be the
  incumbent configuration.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it.

The gate cannot prove the correctness labels are right, that the
fit ids supplied are the whole fit set, that confidence was
produced by the declared mapping rather than recorded after the
fact, or that the eval slices cover production traffic. ECE
depends on the declared bin count, so compare ECE values only at
the same bin count; the Brier and log loss skill scores and the
AUC are bin free cross checks, not replacements. The bootstrap
resamples cases as if they were independent, so clustered cases
(one document, many questions) make the intervals optimistic.
Set the ceilings and minimums before looking at the records:
adding cases until an interval passes spends the confidence the
interval claims.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_METHODS = {"temperature", "platt", "isotonic", "binned", "none"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest", "method",
    "temperature", "platt_slope", "platt_intercept", "bin_edges",
    "bin_values", "ece_bins", "fit_dataset_digest",
    "eval_dataset_digest", "fit_sample_count", "fit_record_ids",
    "fitted_at", "measured_at", "declared_ece", "declared_brier",
    "declared_mean_confidence", "declared_accuracy",
    "rollback_config_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "model_name", "model_version",
    "model_digest", "tokenizer_digest", "config_digest", "method",
}
_SURFACE_FIELDS = {
    "name", "environment", "model_digest", "tokenizer_digest",
    "supported_methods", "max_bins_supported",
    "resident_config_digests",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "candidate_confidence", "baseline_confidence", "correct",
}


@dataclass(frozen=True)
class CalibrationGateThresholds:
    """Thresholds for ``evaluate_calibration_promotion``.

    Defaults are starting points, not standards. Ceilings and
    minimums should be set before looking at the records.
    """

    min_records: int = 300
    min_slice_records: int = 50
    min_fit_records: int = 500
    min_bins: int = 5
    max_bins: int = 20
    max_ece: float = 0.05
    max_slice_ece: float = 0.08
    max_bin_gap: float = 0.10
    min_bin_records: int = 30
    max_abs_signed_gap: float = 0.03
    max_slice_abs_signed_gap: float = 0.05
    min_brier_skill: float = 0.02
    min_log_loss_skill: float = 0.0
    min_auc: float = 0.65
    min_confidence_std: float = 0.03
    max_single_value_fraction: float = 0.50
    selective_threshold: float = 0.80
    min_coverage: float = 0.30
    min_covered_accuracy: float = 0.80
    high_confidence_threshold: float = 0.90
    max_high_confidence_error_rate: float = 0.15
    min_high_confidence_records: int = 50
    max_bin_accuracy_drop: float = 0.25
    min_ece_improvement: float = 0.005
    max_brier_delta: float = 0.0
    declared_tolerance: float = 0.002
    min_temperature: float = 0.10
    max_temperature: float = 10.0
    bootstrap_resamples: int = 400
    bootstrap_seed: int = 20270101
    confidence: float = 0.95
    max_measurement_age_days: float = 30.0
    max_fit_age_days: float = 365.0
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
            (self.min_fit_records >= 1,
             "min_fit_records must be at least 1"),
            (2 <= self.min_bins <= self.max_bins,
             "bin count band is empty"),
            (0 <= self.max_ece <= 1, "max_ece must sit in [0, 1]"),
            (0 <= self.max_slice_ece <= 1,
             "max_slice_ece must sit in [0, 1]"),
            (0 <= self.max_bin_gap <= 1,
             "max_bin_gap must sit in [0, 1]"),
            (self.min_bin_records >= 1,
             "min_bin_records must be at least 1"),
            (0 <= self.max_abs_signed_gap <= 1,
             "max_abs_signed_gap must sit in [0, 1]"),
            (0 <= self.max_slice_abs_signed_gap <= 1,
             "max_slice_abs_signed_gap must sit in [0, 1]"),
            (self.min_brier_skill <= 1,
             "min_brier_skill must not exceed 1"),
            (self.min_log_loss_skill <= 1,
             "min_log_loss_skill must not exceed 1"),
            (0 <= self.min_auc <= 1, "min_auc must sit in [0, 1]"),
            (self.min_confidence_std >= 0,
             "min_confidence_std must not be negative"),
            (0 < self.max_single_value_fraction <= 1,
             "max_single_value_fraction must sit in (0, 1]"),
            (0 <= self.selective_threshold <= 1,
             "selective_threshold must sit in [0, 1]"),
            (0 <= self.min_coverage <= 1,
             "min_coverage must sit in [0, 1]"),
            (0 <= self.min_covered_accuracy <= 1,
             "min_covered_accuracy must sit in [0, 1]"),
            (0 <= self.high_confidence_threshold <= 1,
             "high_confidence_threshold must sit in [0, 1]"),
            (0 <= self.max_high_confidence_error_rate <= 1,
             "max_high_confidence_error_rate must sit in [0, 1]"),
            (self.min_high_confidence_records >= 1,
             "min_high_confidence_records must be at least 1"),
            (0 <= self.max_bin_accuracy_drop <= 1,
             "max_bin_accuracy_drop must sit in [0, 1]"),
            (self.min_ece_improvement >= 0,
             "min_ece_improvement must not be negative"),
            (self.declared_tolerance >= 0,
             "declared_tolerance must not be negative"),
            (0 < self.min_temperature <= self.max_temperature,
             "temperature band is empty"),
            (self.bootstrap_resamples >= 20,
             "bootstrap_resamples must be at least 20"),
            (0 < self.confidence < 1,
             "confidence must sit in (0, 1)"),
            (self.max_measurement_age_days >= 0,
             "max_measurement_age_days must not be negative"),
            (self.max_fit_age_days >= 0,
             "max_fit_age_days must not be negative"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @classmethod
    def from_dict(cls, data: Mapping) -> "CalibrationGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown calibration gate thresholds: "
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


def _bin_index(confidence: float, bins: int) -> int:
    return min(bins - 1, int(confidence * bins))


def _metrics(confidences: Sequence[float],
             correct: Sequence[int], bins: int) -> dict:
    """Calibration metrics for one side at a declared bin count."""
    n = len(confidences)
    accuracy = sum(correct) / n
    mean_confidence = sum(confidences) / n
    bin_count = [0] * bins
    bin_conf = [0.0] * bins
    bin_correct = [0] * bins
    brier = 0.0
    log_loss = 0.0
    eps = 1e-15
    for conf, hit in zip(confidences, correct):
        index = _bin_index(conf, bins)
        bin_count[index] += 1
        bin_conf[index] += conf
        bin_correct[index] += hit
        brier += (conf - hit) ** 2
        clipped = min(1.0 - eps, max(eps, conf))
        log_loss += -(math.log(clipped) if hit
                      else math.log(1.0 - clipped))
    brier /= n
    log_loss /= n
    ece = 0.0
    rows = []
    for index in range(bins):
        count = bin_count[index]
        if count:
            bin_mean = bin_conf[index] / count
            bin_accuracy = bin_correct[index] / count
            gap = abs(bin_accuracy - bin_mean)
            ece += (count / n) * gap
        else:
            bin_mean = None
            bin_accuracy = None
            gap = None
        rows.append({
            "bin": index,
            "low": index / bins,
            "high": (index + 1) / bins,
            "count": count,
            "mean_confidence": bin_mean,
            "accuracy": bin_accuracy,
            "gap": gap,
        })
    base_brier = accuracy * (1.0 - accuracy)
    if 0.0 < accuracy < 1.0:
        base_log_loss = -(
            accuracy * math.log(accuracy)
            + (1.0 - accuracy) * math.log(1.0 - accuracy))
    else:
        base_log_loss = 0.0
    return {
        "records": n,
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "signed_gap": mean_confidence - accuracy,
        "ece": ece,
        "brier": brier,
        "brier_skill": (1.0 - brier / base_brier
                        if base_brier > 0 else None),
        "log_loss": log_loss,
        "log_loss_skill": (1.0 - log_loss / base_log_loss
                           if base_log_loss > 0 else None),
        "bins": rows,
    }


def _auc(confidences: Sequence[float],
         correct: Sequence[int]) -> float | None:
    """Rank AUC of confidence against correctness, ties at half."""
    positives = [c for c, y in zip(confidences, correct) if y]
    negatives = [c for c, y in zip(confidences, correct) if not y]
    if not positives or not negatives:
        return None
    ordered = sorted(zip(confidences, correct))
    ranks: dict[int, float] = {}
    index = 0
    while index < len(ordered):
        end = index
        while (end + 1 < len(ordered)
               and ordered[end + 1][0] == ordered[index][0]):
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[position] = average_rank
        index = end + 1
    positive_rank_sum = sum(
        ranks[i] for i, (_, y) in enumerate(ordered) if y)
    n_pos = len(positives)
    n_neg = len(negatives)
    return ((positive_rank_sum - n_pos * (n_pos + 1) / 2.0)
            / (n_pos * n_neg))


def _bootstrap(candidate: Sequence[float], baseline: Sequence[float],
               correct: Sequence[int], bins: int,
               thresholds: CalibrationGateThresholds) -> dict:
    """Deterministic paired bootstrap intervals.

    Resamples whole cases, so candidate and incumbent confidences
    for a case move together. Returns percentile intervals for
    candidate ECE, the ECE difference, and the Brier difference.
    """
    n = len(candidate)
    rng = random.Random(thresholds.bootstrap_seed)
    # Records sharing both confidences and correctness are
    # exchangeable under resampling, so group them and draw group
    # counts from the multinomial the record bootstrap implies.
    # That is the same distribution, drawn group by group with
    # sequential binomial draws where the standard library offers
    # them, and it keeps large record sets fast. Without binomial
    # draws, fall back to resampling records one by one.
    groups = []
    for (conf, conf_b, hit), count in Counter(
            zip(candidate, baseline, correct)).items():
        groups.append((conf, conf_b, hit, count,
                       _bin_index(conf, bins),
                       _bin_index(conf_b, bins)))
    use_groups = hasattr(rng, "binomialvariate")
    ece_values = []
    ece_deltas = []
    brier_deltas = []
    for _ in range(thresholds.bootstrap_resamples):
        cand_count = [0] * bins
        cand_conf = [0.0] * bins
        cand_hit = [0] * bins
        base_count = [0] * bins
        base_conf = [0.0] * bins
        base_hit = [0] * bins
        brier_delta = 0.0
        if use_groups:
            remaining = n
            remaining_mass = n
            draws = []
            for conf, conf_b, hit, count, slot, slot_b in groups:
                if remaining_mass == count:
                    drawn = remaining
                elif remaining == 0:
                    drawn = 0
                else:
                    drawn = rng.binomialvariate(
                        remaining, count / remaining_mass)
                draws.append(drawn)
                remaining -= drawn
                remaining_mass -= count
            weighted = [(group, drawn) for group, drawn
                        in zip(groups, draws) if drawn]
        else:
            tally = Counter(rng.randrange(n) for _ in range(n))
            weighted = []
            for i, drawn in tally.items():
                conf = candidate[i]
                conf_b = baseline[i]
                weighted.append(((conf, conf_b, correct[i], 1,
                                  _bin_index(conf, bins),
                                  _bin_index(conf_b, bins)), drawn))
        for (conf, conf_b, hit, _count, slot, slot_b), drawn \
                in weighted:
            cand_count[slot] += drawn
            cand_conf[slot] += drawn * conf
            cand_hit[slot] += drawn * hit
            base_count[slot_b] += drawn
            base_conf[slot_b] += drawn * conf_b
            base_hit[slot_b] += drawn * hit
            brier_delta += drawn * ((conf - hit) ** 2
                                    - (conf_b - hit) ** 2)
        cand_ece = 0.0
        base_ece = 0.0
        for slot in range(bins):
            if cand_count[slot]:
                cand_ece += (cand_count[slot] / n) * abs(
                    cand_hit[slot] / cand_count[slot]
                    - cand_conf[slot] / cand_count[slot])
            if base_count[slot]:
                base_ece += (base_count[slot] / n) * abs(
                    base_hit[slot] / base_count[slot]
                    - base_conf[slot] / base_count[slot])
        ece_values.append(cand_ece)
        ece_deltas.append(cand_ece - base_ece)
        brier_deltas.append(brier_delta / n)

    def interval(values: list[float]) -> tuple[float, float]:
        ordered = sorted(values)
        tail = (1.0 - thresholds.confidence) / 2.0
        low_index = max(0, math.ceil(tail * len(ordered)) - 1)
        high_index = min(len(ordered) - 1,
                         math.ceil((1.0 - tail) * len(ordered)) - 1)
        return ordered[low_index], ordered[high_index]

    return {
        "candidate_ece_interval": interval(ece_values),
        "ece_delta_interval": interval(ece_deltas),
        "brier_delta_interval": interval(brier_deltas),
        "resamples": thresholds.bootstrap_resamples,
        "seed": thresholds.bootstrap_seed,
    }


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
    method = _text(record.get("method"))
    side["method"] = method.lower() if method else None
    if side["method"] is None:
        checks.hold(label, f"{label} method is missing")
    elif side["method"] not in _METHODS:
        checks.hold(
            label,
            f"{label} method {side['method']!r} is not a known "
            "calibration method")
        side["method"] = None
    return side


def _check_mapping(candidate: Mapping, side: dict,
                   thresholds: CalibrationGateThresholds,
                   checks: _Checks) -> int | None:
    """Validate mapping shape; return the evaluation bin count."""
    method = side.get("method")
    if method == "none":
        checks.reject(
            "mapping",
            "candidate method is none, so there is no "
            "recalibration to promote")
    elif method == "temperature":
        temperature = candidate.get("temperature")
        if not _is_number(temperature):
            checks.hold("mapping",
                        "candidate temperature is missing")
        elif temperature == 1.0:
            checks.reject(
                "mapping",
                "candidate temperature is exactly 1, which "
                "leaves every confidence unchanged")
        elif not (thresholds.min_temperature <= temperature
                  <= thresholds.max_temperature):
            checks.reject(
                "mapping",
                f"candidate temperature {temperature} sits "
                f"outside [{thresholds.min_temperature}, "
                f"{thresholds.max_temperature}]")
        else:
            checks.ok("mapping",
                      f"temperature {temperature} inside bounds")
    elif method == "platt":
        slope = candidate.get("platt_slope")
        intercept = candidate.get("platt_intercept")
        if not _is_number(slope) or not _is_number(intercept):
            checks.hold(
                "mapping",
                "candidate platt_slope and platt_intercept are "
                "required")
        elif slope <= 0:
            checks.reject(
                "mapping",
                f"candidate platt_slope {slope} is not positive, "
                "so the mapping inverts confidence order")
        elif slope == 1.0 and intercept == 0.0:
            checks.reject(
                "mapping",
                "candidate Platt mapping is the identity, which "
                "leaves every confidence unchanged")
        else:
            checks.ok("mapping",
                      "Platt slope positive, mapping monotone")
    elif method in ("isotonic", "binned"):
        edges = candidate.get("bin_edges")
        values = candidate.get("bin_values")
        if (not isinstance(edges, (list, tuple))
                or not isinstance(values, (list, tuple))
                or len(edges) < 2
                or len(values) != len(edges) - 1
                or not all(_is_number(v) for v in edges)
                or not all(_is_number(v) for v in values)):
            checks.hold(
                "mapping",
                "candidate bin_edges and bin_values must be "
                "numbers with one more edge than values")
        elif any(not (0.0 <= v <= 1.0) for v in edges) or any(
                edges[i] >= edges[i + 1]
                for i in range(len(edges) - 1)):
            checks.reject(
                "mapping",
                "candidate bin_edges must increase strictly "
                "inside [0, 1]")
        elif any(not (0.0 <= v <= 1.0) for v in values) or any(
                values[i] > values[i + 1]
                for i in range(len(values) - 1)):
            checks.reject(
                "mapping",
                "candidate bin_values must be non-decreasing "
                "inside [0, 1], so higher raw confidence never "
                "maps below lower raw confidence")
        else:
            checks.ok("mapping",
                      f"{method} mapping monotone over "
                      f"{len(values)} bins")
    bins = candidate.get("ece_bins")
    if not _is_int(bins):
        checks.hold("mapping",
                    "candidate ece_bins is missing, so the "
                    "declared ECE bin count is unknown")
        return None
    if not (thresholds.min_bins <= bins <= thresholds.max_bins):
        checks.reject(
            "mapping",
            f"candidate ece_bins {bins} sits outside "
            f"[{thresholds.min_bins}, {thresholds.max_bins}], "
            "where ECE can be shrunk by bin choice alone")
        return None
    return bins


def evaluate_calibration_promotion(
        candidate: Mapping | None = None,
        baseline: Mapping | None = None,
        surfaces: Sequence[Mapping] | None = None,
        records: Sequence[Mapping] | None = None,
        evaluated_at: str | None = None,
        thresholds: CalibrationGateThresholds | Mapping | None = None,
) -> dict:
    """Judge a candidate recalibration against the incumbent.

    Returns a report dict with ``verdict`` (promote, hold, or
    reject), ``reasons`` naming every hold and reject, per check
    rows, and a ``summary`` with recomputed candidate and baseline
    metrics, the reliability bin table, per slice metrics, and
    bootstrap intervals when records were usable.
    """
    if thresholds is None:
        limits = CalibrationGateThresholds()
    elif isinstance(thresholds, Mapping):
        limits = CalibrationGateThresholds.from_dict(thresholds)
    else:
        limits = thresholds
    checks = _Checks()
    cand_raw = candidate if isinstance(candidate, Mapping) else {}
    base_raw = baseline if isinstance(baseline, Mapping) else {}
    cand = _read_side(candidate, "candidate", _CANDIDATE_FIELDS,
                      checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS,
                      checks)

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
    if cand.get("name") and base.get("name") \
            and cand["name"] != base["name"]:
        checks.reject(
            "identity",
            "candidate and baseline name different calibrations: "
            f"{cand['name']!r} against {base['name']!r}")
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
            "candidate and baseline share a configuration "
            "digest, so nothing changed")
    if limits.required_environment and cand.get("environment") \
            and cand["environment"] != limits.required_environment:
        checks.reject(
            "identity",
            f"candidate environment {cand['environment']!r} is "
            f"not the required {limits.required_environment!r}")

    bins = _check_mapping(cand_raw, cand, limits, checks)

    fit_digest = _digest(cand_raw.get("fit_dataset_digest"))
    eval_digest = _digest(cand_raw.get("eval_dataset_digest"))
    if fit_digest is None or eval_digest is None:
        checks.hold(
            "fit_provenance",
            "candidate fit_dataset_digest and "
            "eval_dataset_digest are required")
    elif fit_digest == eval_digest:
        checks.reject(
            "fit_provenance",
            "candidate was fitted on the eval dataset, so its "
            "calibration error measures memorization")
    else:
        checks.ok("fit_provenance",
                  "fit and eval datasets differ")
    fit_count = cand_raw.get("fit_sample_count")
    if not _is_int(fit_count):
        checks.hold("fit_provenance",
                    "candidate fit_sample_count is missing")
    elif fit_count < limits.min_fit_records:
        checks.hold(
            "fit_provenance",
            f"candidate fit sample {fit_count} is below the "
            f"minimum {limits.min_fit_records}, so the mapping "
            "itself is thinly estimated")
    fit_ids_raw = cand_raw.get("fit_record_ids")
    fit_ids: set = set()
    if fit_ids_raw is not None:
        if not isinstance(fit_ids_raw, (list, tuple)) or not all(
                isinstance(v, str) and v.strip()
                for v in fit_ids_raw):
            checks.hold(
                "fit_provenance",
                "candidate fit_record_ids must be a list of "
                "record id strings")
        else:
            fit_ids = {v.strip() for v in fit_ids_raw}

    evaluated = _parse_time(evaluated_at)
    if evaluated is None:
        checks.hold("recency", "evaluated_at is missing or "
                               "not an ISO 8601 time")
    measured = _parse_time(cand_raw.get("measured_at"))
    fitted = _parse_time(cand_raw.get("fitted_at"))
    if measured is None:
        checks.hold("recency",
                    "candidate measured_at is missing")
    if fitted is None:
        checks.hold("recency", "candidate fitted_at is missing")
    if fitted is not None and measured is not None \
            and fitted > measured:
        checks.reject(
            "recency",
            "candidate fitted_at is after measured_at, so the "
            "records predate the mapping they claim to measure")
    if evaluated is not None and measured is not None:
        age_days = (evaluated - measured).total_seconds() / 86400
        if age_days < 0:
            checks.hold("recency",
                        "candidate measured_at is in the future")
        elif age_days > limits.max_measurement_age_days:
            checks.hold(
                "recency",
                f"measurement is {age_days:.1f} days old, past "
                f"the maximum {limits.max_measurement_age_days}")
    if evaluated is not None and fitted is not None:
        fit_age = (evaluated - fitted).total_seconds() / 86400
        if fit_age > limits.max_fit_age_days:
            checks.hold(
                "recency",
                f"fit is {fit_age:.1f} days old, past the "
                f"maximum {limits.max_fit_age_days}, so the "
                "mapping describes older traffic")

    rollback = _digest(cand_raw.get("rollback_config_digest"))
    if rollback is None:
        checks.hold("rollback",
                    "candidate rollback_config_digest is missing")
    elif base.get("config_digest") \
            and rollback != base["config_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback configuration is not the "
            "incumbent configuration the evidence compares "
            "against")
    elif base.get("config_digest"):
        checks.ok("rollback",
                  "rollback configuration is the incumbent")

    surface_names: list[str] = []
    if surfaces is None:
        checks.hold("surfaces", "serving surfaces are missing")
    elif not isinstance(surfaces, (list, tuple)):
        checks.hold("surfaces",
                    "serving surfaces must be a list")
    else:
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
                    f"surface {name} has unknown fields: "
                    f"{unknown}")
            surface_names.append(name)
            for field, expected in (
                    ("environment", cand.get("environment")),
                    ("model_digest", cand.get("model_digest")),
                    ("tokenizer_digest",
                     cand.get("tokenizer_digest"))):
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
                        f"surface {name} disagrees with the "
                        f"candidate on {field}")
            supported = surface.get("supported_methods")
            if not isinstance(supported, (list, tuple)) or not all(
                    isinstance(v, str) for v in supported):
                checks.hold(
                    "surfaces",
                    f"surface {name} supported_methods is "
                    "missing")
            elif cand.get("method") and cand["method"] not in {
                    v.strip().lower() for v in supported}:
                checks.reject(
                    "surfaces",
                    f"surface {name} does not support the "
                    f"candidate method {cand['method']!r}")
            max_bins = surface.get("max_bins_supported")
            if not _is_int(max_bins):
                checks.hold(
                    "surfaces",
                    f"surface {name} max_bins_supported is "
                    "missing")
            elif bins is not None and max_bins < bins:
                checks.reject(
                    "surfaces",
                    f"surface {name} supports at most {max_bins} "
                    f"bins, below the declared {bins}")
            resident_raw = surface.get("resident_config_digests")
            if resident_raw is not None:
                if not isinstance(resident_raw, (list, tuple)):
                    checks.hold(
                        "surfaces",
                        f"surface {name} "
                        "resident_config_digests must be a list")
                elif cand.get("config_digest") and \
                        cand["config_digest"] in {
                            _digest(v) for v in resident_raw}:
                    checks.reject(
                        "surfaces",
                        f"surface {name} already runs the "
                        "candidate mapping, so promotion would "
                        "ratify a change already serving")
        duplicates = [name for name, count in
                      Counter(surface_names).items() if count > 1]
        if duplicates:
            checks.hold("surfaces",
                        f"duplicate surface names: {duplicates}")
        for required in limits.required_surfaces:
            if required not in surface_names:
                checks.hold(
                    "surfaces",
                    f"required surface {required!r} is missing")

    usable: list[dict] = []
    if records is None:
        checks.hold("records", "paired records are missing")
    elif not isinstance(records, (list, tuple)):
        checks.hold("records", "paired records must be a list")
    else:
        seen: set = set()
        ignored = 0
        for record in records:
            if not isinstance(record, Mapping):
                checks.hold("records",
                            "a paired record is not an object")
                continue
            unknown = sorted(set(record) - _RECORD_FIELDS)
            case_id = _text(record.get("case_id"))
            label = case_id or "<unnamed>"
            if unknown:
                checks.hold(
                    "records",
                    f"record {label} has unknown fields: "
                    f"{unknown}")
                continue
            if case_id is None:
                checks.hold("records",
                            "a paired record has no case_id")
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
                            f"record {label} {field} does not "
                            "match the configuration being judged")
                        digest_bad = True
            if digest_bad:
                continue
            cand_conf = record.get("candidate_confidence")
            base_conf = record.get("baseline_confidence")
            correct = record.get("correct")
            if isinstance(correct, bool):
                correct = int(correct)
            if not _is_number(cand_conf) \
                    or not _is_number(base_conf):
                checks.hold(
                    "records",
                    f"record {label} confidences must be "
                    "numbers")
                continue
            if not (0.0 <= cand_conf <= 1.0) or not (
                    0.0 <= base_conf <= 1.0):
                checks.reject(
                    "records",
                    f"record {label} confidence sits outside "
                    "[0, 1], so it is not a probability")
                continue
            if correct not in (0, 1):
                checks.hold(
                    "records",
                    f"record {label} correct must be true or "
                    "false")
                continue
            slice_name = _text(record.get("slice"))
            if slice_name is None:
                checks.hold("records",
                            f"record {label} slice is missing")
                continue
            usable.append({
                "case_id": case_id,
                "slice": slice_name,
                "candidate_confidence": float(cand_conf),
                "baseline_confidence": float(base_conf),
                "correct": int(correct),
            })
        if ignored:
            checks.hold(
                "records",
                f"{ignored} record(s) were not pinned to the "
                "candidate and incumbent versions in the "
                "candidate environment and were ignored")
    leaked = sorted(fit_ids & {r["case_id"] for r in usable})
    if leaked:
        checks.reject(
            "fit_provenance",
            f"fit record ids overlap eval cases: {leaked[:5]}")

    summary: dict = {"records": len(usable)}
    if len(usable) < limits.min_records:
        checks.hold(
            "records",
            f"{len(usable)} usable paired records is below the "
            f"minimum {limits.min_records}")
    if usable and bins is not None:
        cand_conf = [r["candidate_confidence"] for r in usable]
        base_conf = [r["baseline_confidence"] for r in usable]
        correct = [r["correct"] for r in usable]
        cand_metrics = _metrics(cand_conf, correct, bins)
        base_metrics = _metrics(base_conf, correct, bins)
        summary["candidate"] = cand_metrics
        summary["baseline"] = base_metrics
        summary["ece_delta"] = (cand_metrics["ece"]
                                - base_metrics["ece"])
        summary["brier_delta"] = (cand_metrics["brier"]
                                  - base_metrics["brier"])
        summary["candidate_auc"] = _auc(cand_conf, correct)
        summary["baseline_auc"] = _auc(base_conf, correct)

        for field, recomputed in (
                ("declared_ece", cand_metrics["ece"]),
                ("declared_brier", cand_metrics["brier"]),
                ("declared_mean_confidence",
                 cand_metrics["mean_confidence"]),
                ("declared_accuracy", cand_metrics["accuracy"])):
            declared = cand_raw.get(field)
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
                    f"({recomputed:.6f} at {bins} bins)")
            else:
                checks.ok("declared",
                          f"{field} recomputes from the records")

        boot = _bootstrap(cand_conf, base_conf, correct, bins,
                          limits)
        summary["bootstrap"] = {
            key: (list(value) if isinstance(value, tuple)
                  else value)
            for key, value in boot.items()
        }
        ece_low, ece_high = boot["candidate_ece_interval"]
        if ece_low > limits.max_ece:
            checks.reject(
                "ece",
                f"candidate ECE {cand_metrics['ece']:.4f} with "
                f"interval [{ece_low:.4f}, {ece_high:.4f}] sits "
                f"past the ceiling {limits.max_ece}")
        elif ece_high > limits.max_ece:
            checks.hold(
                "ece",
                f"candidate ECE {cand_metrics['ece']:.4f} "
                f"interval [{ece_low:.4f}, {ece_high:.4f}] "
                f"straddles the ceiling {limits.max_ece}; more "
                "records would settle it")
        else:
            checks.ok(
                "ece",
                f"candidate ECE {cand_metrics['ece']:.4f} "
                f"interval inside the ceiling {limits.max_ece}")

        delta_low, delta_high = boot["ece_delta_interval"]
        bound = -limits.min_ece_improvement
        if delta_high <= bound:
            checks.ok(
                "improvement",
                f"ECE difference {summary['ece_delta']:.4f} "
                f"interval clears the minimum improvement "
                f"{limits.min_ece_improvement}")
        elif delta_low > bound:
            checks.reject(
                "improvement",
                f"ECE difference {summary['ece_delta']:.4f} "
                f"interval [{delta_low:.4f}, {delta_high:.4f}] "
                "does not improve on the incumbent by "
                f"{limits.min_ece_improvement}")
        else:
            checks.hold(
                "improvement",
                f"ECE difference interval [{delta_low:.4f}, "
                f"{delta_high:.4f}] straddles the minimum "
                "improvement bound; more records would settle it")
        brier_low, brier_high = boot["brier_delta_interval"]
        if brier_high <= limits.max_brier_delta:
            checks.ok("improvement",
                      "Brier difference interval inside its "
                      "maximum")
        elif brier_low > limits.max_brier_delta:
            checks.reject(
                "improvement",
                f"Brier difference {summary['brier_delta']:.4f} "
                f"interval [{brier_low:.4f}, {brier_high:.4f}] "
                f"sits past the maximum {limits.max_brier_delta}")
        else:
            checks.hold(
                "improvement",
                f"Brier difference interval [{brier_low:.4f}, "
                f"{brier_high:.4f}] straddles its maximum; more "
                "records would settle it")

        occupied = [row for row in cand_metrics["bins"]
                    if row["count"] >= limits.min_bin_records]
        worst = max((row["gap"] for row in occupied),
                    default=None)
        summary["max_bin_gap"] = worst
        if worst is None:
            checks.hold(
                "bin_gap",
                "no occupied bin reaches the minimum bin "
                "records, so the maximum bin gap cannot be "
                "judged")
        elif worst > limits.max_bin_gap:
            checks.reject(
                "bin_gap",
                f"maximum bin gap {worst:.4f} past the ceiling "
                f"{limits.max_bin_gap}; one confidence band is "
                "badly wrong while the average looks fine")
        else:
            checks.ok("bin_gap",
                      f"maximum bin gap {worst:.4f} inside the "
                      "ceiling")
        for previous, current in zip(occupied, occupied[1:]):
            drop = previous["accuracy"] - current["accuracy"]
            if drop > limits.max_bin_accuracy_drop:
                checks.reject(
                    "monotonicity",
                    f"bin accuracy drops {drop:.4f} from bin "
                    f"{previous['bin']} to bin {current['bin']} "
                    "as confidence rises, so the number points "
                    "the wrong way")
                break
        else:
            if len(occupied) >= 2:
                checks.ok("monotonicity",
                          "bin accuracy does not collapse as "
                          "confidence rises")

        if abs(cand_metrics["signed_gap"]) \
                > limits.max_abs_signed_gap:
            checks.reject(
                "signed_gap",
                f"signed gap {cand_metrics['signed_gap']:.4f} "
                "(mean confidence minus accuracy) past the "
                f"bound {limits.max_abs_signed_gap}")
        else:
            checks.ok("signed_gap",
                      "signed gap inside its bound")
        for name, value, floor in (
                ("brier_skill", cand_metrics["brier_skill"],
                 limits.min_brier_skill),
                ("log_loss_skill",
                 cand_metrics["log_loss_skill"],
                 limits.min_log_loss_skill)):
            if value is None:
                checks.hold(
                    name,
                    f"{name} cannot be judged when every answer "
                    "has the same correctness")
            elif value < floor:
                checks.reject(
                    name,
                    f"candidate {name} {value:.4f} below the "
                    f"floor {floor}; the mapping does not beat "
                    "stating the base rate")
            else:
                checks.ok(name, f"{name} {value:.4f} clears "
                                "its floor")
        auc = summary["candidate_auc"]
        if auc is None:
            checks.hold("auc",
                        "confidence discrimination cannot be "
                        "judged without both correct and "
                        "incorrect answers")
        elif auc < limits.min_auc:
            checks.reject(
                "auc",
                f"confidence AUC {auc:.4f} below the floor "
                f"{limits.min_auc}; confidence barely ranks "
                "correct answers above incorrect ones")
        else:
            checks.ok("auc", f"confidence AUC {auc:.4f} clears "
                             "its floor")
        mean_conf = cand_metrics["mean_confidence"]
        std = math.sqrt(sum((c - mean_conf) ** 2
                            for c in cand_conf) / len(cand_conf))
        summary["confidence_std"] = std
        largest_share = max(Counter(cand_conf).values()) \
            / len(cand_conf)
        summary["largest_single_value_fraction"] = largest_share
        if std < limits.min_confidence_std:
            checks.reject(
                "sharpness",
                f"confidence standard deviation {std:.4f} below "
                f"the floor {limits.min_confidence_std}; a near "
                "constant confidence is calibrated by saying "
                "nothing")
        if largest_share > limits.max_single_value_fraction:
            checks.reject(
                "sharpness",
                f"one confidence value covers "
                f"{largest_share:.4f} of records, past the "
                f"ceiling {limits.max_single_value_fraction}")

        covered = [r for r in usable
                   if r["candidate_confidence"]
                   >= limits.selective_threshold]
        coverage = len(covered) / len(usable)
        covered_accuracy = (
            sum(r["correct"] for r in covered) / len(covered)
            if covered else None)
        summary["coverage_at_threshold"] = coverage
        summary["covered_accuracy"] = covered_accuracy
        if coverage < limits.min_coverage:
            checks.reject(
                "selective",
                f"coverage at confidence "
                f"{limits.selective_threshold} is "
                f"{coverage:.4f}, below the floor "
                f"{limits.min_coverage}; the mapping abstains "
                "its way to calibration")
        elif covered_accuracy is not None and \
                covered_accuracy < limits.min_covered_accuracy:
            checks.reject(
                "selective",
                f"covered accuracy {covered_accuracy:.4f} "
                f"below the floor "
                f"{limits.min_covered_accuracy} at confidence "
                f"{limits.selective_threshold}")
        else:
            checks.ok("selective",
                      "coverage and covered accuracy clear "
                      "their floors")
        high = [r for r in usable
                if r["candidate_confidence"]
                >= limits.high_confidence_threshold]
        summary["high_confidence_records"] = len(high)
        high_error = (1.0 - sum(r["correct"] for r in high)
                      / len(high)) if high else None
        summary["high_confidence_error_rate"] = high_error
        if len(high) < limits.min_high_confidence_records:
            checks.hold(
                "high_confidence",
                f"only {len(high)} records at confidence "
                f"{limits.high_confidence_threshold} or above, "
                "below the minimum "
                f"{limits.min_high_confidence_records}, so the "
                "number people act on cannot be judged")
        elif high_error > limits.max_high_confidence_error_rate:
            checks.reject(
                "high_confidence",
                f"high confidence error rate {high_error:.4f} "
                "past the ceiling "
                f"{limits.max_high_confidence_error_rate}")
        else:
            checks.ok("high_confidence",
                      "high confidence error rate inside its "
                      "ceiling")

        slices: dict[str, list[dict]] = {}
        for record in usable:
            slices.setdefault(record["slice"], []).append(record)
        summary["slices"] = {}
        for name in sorted(slices):
            rows = slices[name]
            metrics = _metrics(
                [r["candidate_confidence"] for r in rows],
                [r["correct"] for r in rows], bins)
            summary["slices"][name] = {
                key: metrics[key] for key in (
                    "records", "accuracy", "mean_confidence",
                    "signed_gap", "ece", "brier")
            }
            if len(rows) < limits.min_slice_records:
                if name in limits.required_slices:
                    checks.hold(
                        "slices",
                        f"required slice {name!r} has "
                        f"{len(rows)} records, below the "
                        f"minimum {limits.min_slice_records}")
                continue
            if metrics["ece"] > limits.max_slice_ece:
                checks.reject(
                    "slices",
                    f"slice {name!r} ECE {metrics['ece']:.4f} "
                    f"past the ceiling {limits.max_slice_ece}")
            if abs(metrics["signed_gap"]) \
                    > limits.max_slice_abs_signed_gap:
                checks.reject(
                    "slices",
                    f"slice {name!r} signed gap "
                    f"{metrics['signed_gap']:.4f} past the bound "
                    f"{limits.max_slice_abs_signed_gap}")
        for required in limits.required_slices:
            if required not in slices:
                checks.hold(
                    "slices",
                    f"required slice {required!r} has no usable "
                    "records")

    statuses = {row["status"] for row in checks.rows}
    if "reject" in statuses:
        verdict = "reject"
    elif "hold" in statuses:
        verdict = "hold"
    else:
        verdict = "promote"
    reasons = [row["reason"] for row in checks.rows
               if row["status"] != "pass"]
    if not reasons:
        reasons = ["every calibration check passed"]
    return {
        "verdict": verdict,
        "reasons": reasons,
        "checks": checks.rows,
        "summary": summary,
        "thresholds": limits.to_dict(),
    }


def format_calibration_gate(report: Mapping) -> str:
    """Render a calibration gate report as plain text."""
    summary = report.get("summary", {})
    lines = [f"calibration gate: {report.get('verdict')}"]
    candidate = summary.get("candidate")
    baseline = summary.get("baseline")
    if candidate and baseline:
        lines.append(
            f"records: {summary.get('records')}  "
            f"accuracy: {candidate['accuracy']:.4f}  "
            f"mean confidence: "
            f"{candidate['mean_confidence']:.4f}")
        lines.append(
            f"candidate ECE: {candidate['ece']:.4f}  "
            f"baseline ECE: {baseline['ece']:.4f}  "
            f"delta: {summary.get('ece_delta', 0.0):.4f}")
        lines.append(
            f"candidate Brier: {candidate['brier']:.4f}  "
            f"baseline Brier: {baseline['brier']:.4f}  "
            f"AUC: {summary.get('candidate_auc')}")
        lines.append("reliability bins (candidate):")
        for row in candidate["bins"]:
            if row["count"]:
                lines.append(
                    f"  [{row['low']:.2f}, {row['high']:.2f}) "
                    f"n={row['count']} "
                    f"confidence={row['mean_confidence']:.4f} "
                    f"accuracy={row['accuracy']:.4f} "
                    f"gap={row['gap']:.4f}")
    for reason in report.get("reasons", []):
        lines.append(f"- {reason}")
    return "\n".join(lines)
