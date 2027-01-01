"""Speculative decoding promotion gate for a draft model pairing.

Speculative decoding looks like a free speedup: a small draft
model proposes several tokens, the target model verifies them in
one pass, and correct verification keeps the target distribution
while emitting more than one token per target forward pass. Each
part of that sentence can quietly stop being true. The draft may
have been trained for a different target revision, so it proposes
tokens the serving target rarely accepts. Its vocabulary may not
match the target vocabulary, so a proposed token id names a
different token on each side. Its context window may be shorter
than the target context, so long requests fall back or truncate
while the version string claims the pairing. The verification
mode may not preserve the target distribution at all, because an
unverified draft, or a greedy match applied to sampled output,
serves draft tokens the target never agreed to. The draft length
may exceed what a serving surface was started with, the draft
weights plus the target weights plus the reserved cache may not
fit the device, and the acceptance numbers in a launch note may
not match the proposed and accepted counts in the records. A
pairing can also be slower than the incumbent draft while
looking faster in a summary, because acceptance collapses on one
slice or the draft is nearly as large as the target. None of
these raise an error at load time; the deployment just serves
slower, or serves a different distribution than the target model
name promises.

This module judges whether a candidate draft model may replace
the incumbent draft model for the same target model. The caller
supplies the candidate identity, the incumbent identity, the
serving surfaces that will load the pairing, and paired records:
the same cases run with each draft, with a score, a latency, an
output token count, and a success flag per side, plus the
candidate proposed token, accepted token, and verification step
counts. The verdict is promote only when every check passes:

- Identity: candidate and incumbent must agree on target model
  name, version, and digest, tokenizer digest, target parameter
  count, target vocabulary size, target context length, and
  environment, and their draft digests must differ. A
  disagreement is reject, not a warning: a draft measured against
  other weights says nothing about this deployment. The candidate
  draft must also name the target digest it was trained for, and
  it must be the serving target digest.
- Pairing arithmetic: the candidate draft vocabulary must equal
  the target vocabulary, because proposed token ids are compared
  across the two models. The candidate draft context must cover
  the target context, or a stated required context, because the
  promotion claim covers the context the target serves. The
  draft parameter fraction of the target must sit under a stated
  ceiling, because a draft approaching target size spends the
  compute the pairing was meant to save. The number of
  speculative tokens per step must be a positive integer under a
  stated ceiling.
- Verification mode: the sampling mode and the verification mode
  must be named and known. Unverified draft output rejects,
  because nothing then keeps the served distribution equal to
  the target distribution. Greedy match verification under
  sampling rejects for the same reason; sampled output needs
  rejection sampling verification. Greedy output may use either
  greedy match or rejection sampling.
- Memory arithmetic: target weight bytes plus candidate draft
  weight bytes plus the reserved cache bytes must fit the stated
  device memory budget with a stated headroom fraction to spare.
  A pairing that fits only on paper leaves nothing for
  fragmentation, activations, or a second tenant.
- Serving surfaces: every declared surface must agree with the
  candidate on environment, target model digest, and tokenizer
  digest, must state that it supports speculative decoding, must
  accept the candidate draft length within its stated maximum,
  and must hold the pairing inside its memory budget after the
  swap. A surface that cannot run the pairing is reject, because
  promotion would leave that surface on the incumbent draft, or
  on the target alone, while the version string says otherwise.
  Required surfaces can be named so a missing surface cannot
  hide.
- Paired evidence: only records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  draft digests checked when present; a record whose digest
  disagrees is reject, because it exercised a different draft
  than the one being judged. Records of another version or
  environment are reported and ignored. Duplicate case ids hold.
- Acceptance arithmetic: accepted tokens cannot exceed proposed
  tokens, proposed tokens cannot exceed the draft length times
  the verification steps, output tokens cannot exceed accepted
  tokens plus one bonus or correction token per verification
  step, and verification steps cannot exceed output tokens. A
  record breaking any of these counts describes a run that
  cannot have happened as stated, so it rejects. The per record
  acceptance rate, accepted over proposed, is judged by a
  confidence interval against a stated floor, and a declared
  acceptance rate must match the aggregate rate in the records
  within a stated tolerance.
- Quality, latency, and output: the paired score difference is
  judged by a confidence interval against a non-inferiority
  margin, overall and per slice. Correct verification should
  keep quality near identical, so a collapse means the pairing
  is not doing what the mode claims. The paired latency ratio
  interval must sit at or below a ceiling below one by default,
  because a draft swap that does not speed serving up has no
  reason to promote, with an optional absolute p95 budget. The
  paired output token ratio interval must sit inside a band,
  and the paired error rate difference interval must sit at or
  below its margin.
- Recency and rollback: the measurement must sit inside a
  maximum age at the stated evaluation time; stale or future
  dated evidence holds. The recorded rollback draft must be the
  incumbent draft, so promotion never strands the deployment
  without the draft the evidence compares against.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured reject still reports when
other evidence is missing, and the reasons list names every hold
next to it, because an unverified pairing should not wait for a
missing surface list before anyone hears about it.

The gate cannot prove the draft weights are the ones its digest
names, that verification actually ran in the stated mode when
the records were produced, that the proposed and accepted counts
were counted the same way on every surface, or that the eval
slices cover production traffic. Acceptance is judged as
accepted over proposed tokens as counted in the records; the
gate does not convert that rate into a per position acceptance
probability, because acceptance is correlated across positions
and requests and the conversion would assume otherwise.
Scores are judged as supplied on a zero to one scale. Set the
margins and minimums before looking at the records: adding cases
until an interval passes spends the confidence the interval
claims.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_SAMPLING_MODES = {"greedy", "sampling"}
_VERIFICATION_MODES = {
    "greedy_match", "rejection_sampling", "unverified"}
_CANDIDATE_FIELDS = {
    "name", "version", "environment", "target_model_name",
    "target_model_version", "target_model_digest",
    "tokenizer_digest", "target_parameter_count",
    "target_vocab_size", "target_context_tokens", "draft_digest",
    "draft_parameter_count", "draft_vocab_size",
    "draft_context_tokens", "trained_for_target_digest",
    "num_speculative_tokens", "sampling_mode", "verification_mode",
    "declared_acceptance_rate", "target_weight_bytes",
    "draft_weight_bytes", "kv_cache_reserve_bytes",
    "device_memory_budget_bytes", "measured_at",
    "rollback_draft_digest",
}
_BASELINE_FIELDS = {
    "name", "version", "environment", "target_model_name",
    "target_model_version", "target_model_digest",
    "tokenizer_digest", "target_parameter_count",
    "target_vocab_size", "target_context_tokens", "draft_digest",
    "draft_parameter_count", "draft_vocab_size",
    "draft_context_tokens", "num_speculative_tokens",
    "draft_weight_bytes",
}
_SURFACE_FIELDS = {
    "name", "environment", "target_model_digest",
    "tokenizer_digest", "supports_speculative_decoding",
    "max_speculative_tokens", "resident_draft_digests",
    "resident_bytes", "memory_budget_bytes",
}
_RECORD_FIELDS = {
    "case_id", "slice", "candidate_version", "baseline_version",
    "environment", "candidate_digest", "baseline_digest",
    "baseline_score", "candidate_score", "baseline_latency_ms",
    "candidate_latency_ms", "baseline_output_tokens",
    "candidate_output_tokens", "baseline_success",
    "candidate_success", "proposed_tokens", "accepted_tokens",
    "verification_steps",
}


@dataclass(frozen=True)
class SpeculativeGateThresholds:
    """Thresholds for ``evaluate_speculative_promotion``.

    Defaults are starting points, not standards. Margins and
    minimums should be set before looking at the records.
    """

    min_records: int = 30
    min_slice_records: int = 10
    quality_margin: float = 0.01
    slice_quality_margin: float = 0.02
    max_latency_ratio: float = 0.98
    max_p95_latency_ms: float | None = None
    min_acceptance_rate: float = 0.30
    acceptance_rate_tolerance: float = 0.05
    max_draft_parameter_fraction: float = 0.25
    max_speculative_tokens: int = 16
    min_memory_headroom_fraction: float = 0.05
    output_token_ratio_low: float = 0.9
    output_token_ratio_high: float = 1.1
    max_error_rate_delta: float = 0.01
    confidence: float = 0.95
    max_measurement_age_days: float = 30.0
    required_context_tokens: int | None = None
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
            (0 <= self.min_acceptance_rate <= 1,
             "min_acceptance_rate must sit in [0, 1]"),
            (0 <= self.acceptance_rate_tolerance <= 1,
             "acceptance_rate_tolerance must sit in [0, 1]"),
            (0 < self.max_draft_parameter_fraction <= 1,
             "max_draft_parameter_fraction must sit in (0, 1]"),
            (self.max_speculative_tokens >= 1,
             "max_speculative_tokens must be at least 1"),
            (0 <= self.min_memory_headroom_fraction < 1,
             "min_memory_headroom_fraction must sit in [0, 1)"),
            (0 < self.output_token_ratio_low
             <= self.output_token_ratio_high,
             "output token ratio band is empty"),
            (0 <= self.max_error_rate_delta <= 1,
             "max_error_rate_delta must sit in [0, 1]"),
            (0 < self.confidence < 1,
             "confidence must sit in (0, 1)"),
            (self.max_measurement_age_days >= 0,
             "max_measurement_age_days must not be negative"),
            (self.required_context_tokens is None
             or self.required_context_tokens > 0,
             "required_context_tokens must be positive"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @classmethod
    def from_dict(cls, data: Mapping) -> "SpeculativeGateThresholds":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown speculative gate thresholds: "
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
                  "target_model_name", "target_model_version"):
        side[field] = _text(record.get(field))
        if side[field] is None:
            checks.hold(label, f"{label} {field} is missing")
    for field in ("target_model_digest", "tokenizer_digest",
                  "draft_digest"):
        side[field] = _digest(record.get(field))
        if side[field] is None:
            checks.hold(
                label,
                f"{label} {field} is missing or not a SHA-256 "
                "digest")
    for field in ("target_parameter_count", "target_vocab_size",
                  "target_context_tokens", "draft_parameter_count",
                  "draft_vocab_size", "draft_context_tokens",
                  "num_speculative_tokens", "draft_weight_bytes"):
        side[field] = _positive_int(record, field, label, checks)
    return side


def _read_candidate(record: object, checks: _Checks) -> dict:
    cand = _read_side(record, "candidate", _CANDIDATE_FIELDS, checks)
    if not isinstance(record, Mapping):
        return cand
    cand["trained_for_target_digest"] = _digest(
        record.get("trained_for_target_digest"))
    if cand["trained_for_target_digest"] is None:
        checks.hold(
            "candidate",
            "trained_for_target_digest is missing or not a "
            "SHA-256 digest; the draft cannot be tied to the "
            "target it was trained for")
    sampling = _text(record.get("sampling_mode"))
    cand["sampling_mode"] = sampling.lower() if sampling else None
    if cand["sampling_mode"] is None:
        checks.hold("candidate", "candidate sampling_mode is missing")
    elif cand["sampling_mode"] not in _SAMPLING_MODES:
        checks.hold(
            "candidate",
            f"candidate sampling_mode {cand['sampling_mode']!r} "
            "is not known; use greedy or sampling")
    verification = _text(record.get("verification_mode"))
    cand["verification_mode"] = (
        verification.lower() if verification else None)
    if cand["verification_mode"] is None:
        checks.hold(
            "candidate",
            "candidate verification_mode is missing; the gate "
            "must know how draft tokens are checked")
    elif cand["verification_mode"] not in _VERIFICATION_MODES:
        checks.hold(
            "candidate",
            f"candidate verification_mode "
            f"{cand['verification_mode']!r} is not known; use "
            "greedy_match, rejection_sampling, or unverified")
    declared = record.get("declared_acceptance_rate")
    cand["declared_acceptance_rate"] = (
        float(declared)
        if _is_number(declared) and 0 <= declared <= 1 else None)
    if declared is not None \
            and cand["declared_acceptance_rate"] is None:
        checks.hold(
            "candidate",
            "declared_acceptance_rate must sit in [0, 1]")
    for field in ("target_weight_bytes", "kv_cache_reserve_bytes",
                  "device_memory_budget_bytes"):
        raw = record.get(field)
        minimum = 0 if field == "kv_cache_reserve_bytes" else 1
        cand[field] = raw if _is_int(raw) and raw >= minimum \
            else None
        if cand[field] is None:
            checks.hold(
                "candidate",
                f"candidate {field} must be an integer of at "
                f"least {minimum}")
    cand["measured_at"] = _parse_time(record.get("measured_at"))
    if cand["measured_at"] is None:
        checks.hold(
            "candidate",
            "candidate measured_at is missing or not ISO 8601")
    rollback = record.get("rollback_draft_digest")
    cand["rollback_draft_digest"] = _digest(rollback)
    if rollback is None:
        checks.hold(
            "rollback",
            "no rollback draft recorded; promotion would strand "
            "the deployment without the incumbent to return to")
    elif cand["rollback_draft_digest"] is None:
        checks.hold(
            "rollback",
            "rollback_draft_digest is not a SHA-256 digest")
    return cand


def _check_identity(cand: dict, base: dict,
                    thresholds: SpeculativeGateThresholds,
                    checks: _Checks) -> None:
    for field in ("target_model_name", "target_model_version",
                  "target_model_digest", "tokenizer_digest",
                  "target_parameter_count", "target_vocab_size",
                  "target_context_tokens", "environment"):
        left, right = cand.get(field), base.get(field)
        if left is not None and right is not None and left != right:
            checks.reject(
                "identity",
                f"candidate and incumbent disagree on {field}: "
                f"{left!r} vs {right!r}; the draft was measured "
                "against a different target than it would serve")
    if cand.get("draft_digest") and base.get("draft_digest") \
            and cand["draft_digest"] == base["draft_digest"]:
        checks.reject(
            "identity",
            "candidate and incumbent draft digests are "
            "identical; there is no new draft to promote")
    if cand.get("name") and cand.get("version") \
            and cand["name"] == base.get("name") \
            and cand["version"] == base.get("version"):
        checks.reject(
            "identity",
            "candidate carries the incumbent name and version; "
            "two different drafts under one version string "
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
    trained_for = cand.get("trained_for_target_digest")
    if trained_for and cand.get("target_model_digest") \
            and trained_for != cand["target_model_digest"]:
        checks.reject(
            "trained_for",
            "candidate draft was trained for a different target "
            "digest than the serving target; its proposals were "
            "shaped by other weights")
    rollback = cand.get("rollback_draft_digest")
    if rollback and base.get("draft_digest") \
            and rollback != base["draft_digest"]:
        checks.reject(
            "rollback",
            "recorded rollback draft is not the incumbent draft; "
            "promotion would not return to the draft the "
            "evidence compares against")


def _check_pairing(cand: dict,
                   thresholds: SpeculativeGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if cand.get("draft_vocab_size") and cand.get("target_vocab_size"):
        if cand["draft_vocab_size"] != cand["target_vocab_size"]:
            checks.reject(
                "vocabulary",
                f"candidate draft vocabulary "
                f"{cand['draft_vocab_size']} does not match the "
                f"target vocabulary {cand['target_vocab_size']}; "
                "a proposed token id would name a different "
                "token on each side of verification")
        else:
            checks.ok(
                "vocabulary",
                f"draft and target vocabularies both "
                f"{cand['target_vocab_size']}")
    required_context = thresholds.required_context_tokens \
        or cand.get("target_context_tokens")
    if cand.get("draft_context_tokens") and required_context:
        if cand["draft_context_tokens"] < required_context:
            checks.reject(
                "context",
                f"candidate draft context "
                f"{cand['draft_context_tokens']} tokens does not "
                f"cover the required {required_context} tokens; "
                "long requests would fall back or truncate "
                "while the pairing claims the full context")
        else:
            checks.ok(
                "context",
                f"draft context {cand['draft_context_tokens']} "
                f"tokens covers the required "
                f"{required_context} tokens")
    if cand.get("draft_parameter_count") \
            and cand.get("target_parameter_count"):
        fraction = cand["draft_parameter_count"] \
            / cand["target_parameter_count"]
        summary["draft_parameter_fraction"] = round(fraction, 6)
        if fraction > thresholds.max_draft_parameter_fraction:
            checks.reject(
                "draft_size",
                f"draft parameters are {fraction:.4f} of the "
                f"target, past the ceiling "
                f"{thresholds.max_draft_parameter_fraction}; a "
                "draft this large spends the compute the "
                "pairing was meant to save")
        else:
            checks.ok(
                "draft_size",
                f"draft parameters are {fraction:.4f} of the "
                "target")
    gamma = cand.get("num_speculative_tokens")
    if gamma is not None:
        summary["num_speculative_tokens"] = gamma
        if gamma > thresholds.max_speculative_tokens:
            checks.reject(
                "draft_length",
                f"num_speculative_tokens {gamma} exceeds the "
                f"ceiling {thresholds.max_speculative_tokens}; "
                "each rejected tail token is draft compute "
                "spent for nothing")
        else:
            checks.ok(
                "draft_length",
                f"{gamma} speculative tokens per verification "
                "step")
    sampling = cand.get("sampling_mode")
    verification = cand.get("verification_mode")
    if verification == "unverified":
        checks.reject(
            "verification",
            "verification_mode is unverified; draft tokens "
            "would serve without the target agreeing to them, "
            "so the served distribution is the draft "
            "distribution, not the target distribution")
    elif sampling == "sampling" and verification == "greedy_match":
        checks.reject(
            "verification",
            "greedy_match verification under sampling does not "
            "preserve the target distribution; sampled output "
            "needs rejection_sampling verification")
    elif sampling in _SAMPLING_MODES \
            and verification in _VERIFICATION_MODES:
        checks.ok(
            "verification",
            f"{verification} verification under {sampling} "
            "output")
    if cand.get("target_weight_bytes") is not None \
            and cand.get("draft_weight_bytes") is not None \
            and cand.get("kv_cache_reserve_bytes") is not None \
            and cand.get("device_memory_budget_bytes"):
        total = cand["target_weight_bytes"] \
            + cand["draft_weight_bytes"] \
            + cand["kv_cache_reserve_bytes"]
        budget = cand["device_memory_budget_bytes"]
        headroom = (budget - total) / budget
        summary["pairing_memory_bytes"] = total
        summary["memory_headroom_fraction"] = round(headroom, 6)
        if total > budget:
            checks.reject(
                "memory",
                f"target weights, draft weights, and the "
                f"reserved cache total {total} bytes, past the "
                f"device budget {budget}; the pairing does not "
                "fit")
        elif headroom < thresholds.min_memory_headroom_fraction:
            checks.reject(
                "memory",
                f"pairing memory headroom is {headroom:.4f} of "
                f"the device budget, below the floor "
                f"{thresholds.min_memory_headroom_fraction}; "
                "nothing is left for fragmentation or "
                "activations")
        else:
            checks.ok(
                "memory",
                f"pairing uses {total} of {budget} device "
                f"bytes, headroom {headroom:.4f}")


def _check_surfaces(surfaces: object, cand: dict, base: dict,
                    thresholds: SpeculativeGateThresholds,
                    checks: _Checks, summary: dict) -> None:
    if not isinstance(surfaces, (list, tuple)) or not surfaces:
        checks.hold(
            "surfaces",
            "no serving surfaces declared; promotion cannot be "
            "checked against the places the pairing must run")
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
                f"{label} environment {environment!r} is not "
                f"the candidate environment "
                f"{cand['environment']!r}")
        for field in ("target_model_digest", "tokenizer_digest"):
            digest = _digest(raw.get(field))
            if digest is None:
                checks.hold(
                    "surfaces",
                    f"{label} {field} is missing or not a "
                    "SHA-256 digest")
            elif cand.get(field) and digest != cand[field]:
                checks.reject(
                    "surfaces",
                    f"{label} disagrees with the candidate on "
                    f"{field}; that surface would pair the draft "
                    "with different weights or tokens")
        supports = raw.get("supports_speculative_decoding")
        if not isinstance(supports, bool):
            checks.hold(
                "surfaces",
                f"{label} supports_speculative_decoding must "
                "be stated; an undeclared surface cannot be "
                "assumed to run the pairing")
        elif not supports:
            checks.reject(
                "surfaces",
                f"{label} does not support speculative "
                "decoding; promotion would leave it on the "
                "target alone while the version string claims "
                "the pairing")
        max_tokens = raw.get("max_speculative_tokens")
        max_tokens = max_tokens if _is_int(max_tokens) \
            and max_tokens > 0 else None
        if max_tokens is None:
            checks.hold(
                "surfaces",
                f"{label} max_speculative_tokens must be a "
                "positive integer; the serving stack limit is "
                "part of the promotion")
        elif cand.get("num_speculative_tokens") \
                and cand["num_speculative_tokens"] > max_tokens:
            checks.reject(
                "surfaces",
                f"{label} accepts at most {max_tokens} "
                f"speculative tokens but the candidate proposes "
                f"{cand['num_speculative_tokens']}; that surface "
                "would refuse the pairing or silently shorten "
                "the draft length the evidence measured")
        resident_raw = raw.get("resident_draft_digests")
        resident: list[str] | None = None
        if not isinstance(resident_raw, (list, tuple)):
            checks.hold(
                "surfaces",
                f"{label} resident_draft_digests must be a list")
        elif not all(_digest(item) for item in resident_raw):
            checks.hold(
                "surfaces",
                f"{label} resident_draft_digests must all be "
                "SHA-256 digests")
        else:
            resident = [_digest(item) for item in resident_raw]
            if len(set(resident)) != len(resident):
                checks.hold(
                    "surfaces",
                    f"{label} resident_draft_digests has "
                    "duplicates")
        resident_bytes = raw.get("resident_bytes")
        resident_bytes = resident_bytes if _is_int(resident_bytes) \
            and resident_bytes >= 0 else None
        if resident_bytes is None:
            checks.hold(
                "surfaces",
                f"{label} resident_bytes must be a non-negative "
                "integer")
        budget = raw.get("memory_budget_bytes")
        budget = budget if _is_int(budget) and budget > 0 else None
        if budget is None:
            checks.hold(
                "surfaces",
                f"{label} memory_budget_bytes must be a "
                "positive integer")
        if resident is not None and cand.get("draft_digest") \
                and cand["draft_digest"] in resident:
            checks.reject(
                "surfaces",
                f"{label} already holds the candidate draft "
                "resident; promotion there is not the change "
                "the evidence describes")
        incumbent_resident = bool(
            resident is not None and base.get("draft_digest")
            and base["draft_digest"] in resident)
        if resident_bytes is not None and budget is not None \
                and cand.get("draft_weight_bytes"):
            after = resident_bytes + cand["draft_weight_bytes"]
            if incumbent_resident and base.get("draft_weight_bytes"):
                after -= base["draft_weight_bytes"]
            if after > budget:
                checks.reject(
                    "surfaces",
                    f"{label} resident bytes after the swap "
                    f"would be {after}, past the budget "
                    f"{budget}; promoting this draft evicts or "
                    "starves something else on the device")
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
            checks.hold(
                "records", f"record {index + 1} is not an object")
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
                        f"record {case_id} {field} is not a "
                        "SHA-256 digest")
                    digest_ok = False
                elif side.get("draft_digest") \
                        and digest != side["draft_digest"]:
                    checks.reject(
                        "records",
                        f"record {case_id} {field} disagrees "
                        "with the identity being judged; it "
                        "exercised a different draft")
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
        for field in ("baseline_latency_ms",
                      "candidate_latency_ms"):
            value = raw.get(field)
            if not _is_number(value) or value <= 0:
                valid = False
            else:
                numeric[field] = float(value)
        for field in ("baseline_output_tokens",
                      "candidate_output_tokens",
                      "proposed_tokens", "verification_steps"):
            value = raw.get(field)
            if not _is_int(value) or value <= 0:
                valid = False
            else:
                numeric[field] = value
        accepted = raw.get("accepted_tokens")
        if not _is_int(accepted) or accepted < 0:
            valid = False
        else:
            numeric["accepted_tokens"] = accepted
        for field in ("baseline_success", "candidate_success"):
            value = raw.get(field)
            if not isinstance(value, bool):
                valid = False
            else:
                numeric[field] = value
        if not valid:
            checks.hold(
                "records",
                f"record {case_id} has malformed score, "
                "latency, token, acceptance, or success values")
            continue
        rows.append({"case_id": case_id, "slice": slice_name,
                     **numeric})
    summary["records"] = len(rows)
    summary["ignored_records"] = ignored
    if ignored:
        checks.hold(
            "records",
            f"{ignored} records were pinned to another version "
            "or environment and do not count as evidence")
    return rows


def _check_acceptance_arithmetic(rows: list[dict], cand: dict,
                                 checks: _Checks) -> None:
    gamma = cand.get("num_speculative_tokens")
    for row in rows:
        if row["accepted_tokens"] > row["proposed_tokens"]:
            checks.reject(
                "acceptance_arithmetic",
                f"record {row['case_id']} accepted "
                f"{row['accepted_tokens']} of "
                f"{row['proposed_tokens']} proposed tokens; "
                "accepted cannot exceed proposed, so the counts "
                "do not describe the run")
        if gamma is not None and row["proposed_tokens"] \
                > gamma * row["verification_steps"]:
            checks.reject(
                "acceptance_arithmetic",
                f"record {row['case_id']} proposed "
                f"{row['proposed_tokens']} tokens in "
                f"{row['verification_steps']} verification steps "
                f"at {gamma} speculative tokens per step; the "
                "draft cannot propose more than its length "
                "times the steps")
        if row["candidate_output_tokens"] \
                > row["accepted_tokens"] \
                + row["verification_steps"]:
            checks.reject(
                "acceptance_arithmetic",
                f"record {row['case_id']} emitted "
                f"{row['candidate_output_tokens']} output tokens "
                f"from {row['accepted_tokens']} accepted tokens "
                f"in {row['verification_steps']} verification "
                "steps; speculation yields at most the accepted "
                "tokens plus one bonus or correction token per "
                "step")
        if row["verification_steps"] \
                > row["candidate_output_tokens"]:
            checks.reject(
                "acceptance_arithmetic",
                f"record {row['case_id']} ran "
                f"{row['verification_steps']} verification steps "
                f"for {row['candidate_output_tokens']} output "
                "tokens; each step yields at least one token")


def _interval_check(checks: _Checks, name: str, values: list,
                    confidence: float, *,
                    floor: float | None = None,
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
            f"{name} interval [{low:.4f}, {high:.4f}] "
            "straddles its bound; more paired cases are needed "
            "instead of a guess")
    else:
        checks.ok(
            name,
            f"{name} interval [{low:.4f}, {high:.4f}] clears "
            "its bound")


def _check_records(rows: list[dict], cand: dict,
                   thresholds: SpeculativeGateThresholds,
                   checks: _Checks, summary: dict) -> None:
    if rows:
        proposed = sum(r["proposed_tokens"] for r in rows)
        accepted = sum(r["accepted_tokens"] for r in rows)
        steps = sum(r["verification_steps"] for r in rows)
        output = sum(r["candidate_output_tokens"] for r in rows)
        aggregate = accepted / proposed
        summary["aggregate_acceptance_rate"] = round(aggregate, 6)
        summary["mean_tokens_per_verification_step"] = round(
            output / steps, 6)
        declared = cand.get("declared_acceptance_rate")
        if declared is not None and abs(declared - aggregate) \
                > thresholds.acceptance_rate_tolerance:
            checks.reject(
                "declared_acceptance",
                f"declared acceptance rate {declared} does not "
                f"match the aggregate rate {aggregate:.4f} in "
                "the records within the tolerance "
                f"{thresholds.acceptance_rate_tolerance}; the "
                "launch number is not the measured number")
        elif declared is not None:
            checks.ok(
                "declared_acceptance",
                f"declared acceptance rate {declared} matches "
                f"the aggregate rate {aggregate:.4f}")
    if len(rows) < thresholds.min_records:
        checks.hold(
            "records",
            f"{len(rows)} pinned paired records, below the "
            f"minimum {thresholds.min_records}; a verdict would "
            "rest on too few cases")
        return
    _interval_check(
        checks, "acceptance_rate",
        [r["accepted_tokens"] / r["proposed_tokens"] for r in rows],
        thresholds.confidence,
        floor=thresholds.min_acceptance_rate,
        summary=summary, key="acceptance_rate")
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


def evaluate_speculative_promotion(candidate: object = None,
                                   baseline: object = None,
                                   surfaces: object = None,
                                   records: object = None,
                                   evaluated_at: object = None,
                                   thresholds: object = None) -> dict:
    """Judge whether a candidate draft may replace the incumbent.

    Returns a report dict with verdict promote, hold, or reject,
    a checks list naming every pass, hold, and reject, and a
    summary of the measured quantities. Missing or malformed
    evidence holds; measured disagreements reject, and a reject
    still reports next to any holds.
    """
    if thresholds is None:
        limits = SpeculativeGateThresholds()
    elif isinstance(thresholds, SpeculativeGateThresholds):
        limits = thresholds
    elif isinstance(thresholds, Mapping):
        limits = SpeculativeGateThresholds.from_dict(thresholds)
    else:
        raise ValueError("thresholds must be a mapping or "
                         "SpeculativeGateThresholds")
    checks = _Checks()
    summary: dict = {}
    cand = _read_candidate(candidate, checks)
    base = _read_side(baseline, "baseline", _BASELINE_FIELDS, checks)
    _check_identity(cand, base, limits, checks)
    _check_pairing(cand, limits, checks, summary)
    _check_surfaces(surfaces, cand, base, limits, checks, summary)
    rows = _read_records(records, cand, base, checks, summary)
    _check_acceptance_arithmetic(rows, cand, checks)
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
            "num_speculative_tokens":
                cand.get("num_speculative_tokens"),
            "verification_mode": cand.get("verification_mode"),
        },
        "baseline": {
            "name": base.get("name"),
            "version": base.get("version"),
            "num_speculative_tokens":
                base.get("num_speculative_tokens"),
        },
        "summary": summary,
        "checks": checks.rows,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_speculative_gate(report: Mapping) -> str:
    """Render a speculative gate report as plain text lines."""
    lines = [f"speculative gate: {report.get('verdict', 'unknown')}"]
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    lines.append(
        f"candidate {candidate.get('name')} "
        f"{candidate.get('version')} draft length "
        f"{candidate.get('num_speculative_tokens')} "
        f"{candidate.get('verification_mode')} over incumbent "
        f"{baseline.get('name')} {baseline.get('version')} draft "
        f"length {baseline.get('num_speculative_tokens')}")
    summary = report.get("summary") or {}
    for key in ("records", "ignored_records", "surfaces",
                "draft_parameter_fraction",
                "aggregate_acceptance_rate",
                "mean_tokens_per_verification_step",
                "memory_headroom_fraction",
                "candidate_p95_latency_ms",
                "measurement_age_days"):
        if key in summary:
            lines.append(f"{key}: {summary[key]}")
    for key in ("acceptance_rate", "quality_delta",
                 "latency_ratio", "output_token_ratio",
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
