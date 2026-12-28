"""Prompt and config promotion gate: promote, hold, or reject.

The prompt registry versions prompts and compares eval runs, and the
other gates judge a candidate at serving time. Neither answers the
question asked at promotion time: may this exact prompt or config
version replace the incumbent in production, on what evidence, and
what do we roll back to if it misbehaves? In practice that decision
is often a chat message quoting a pass rate from an eval run nobody
can locate, measured on a version that has since been edited, with
no rollback target recorded until something breaks.

That is this gate. It takes the candidate identity, the incumbent
identity, attached eval evidence, and a rollback target, and checks
four things:

- identity: candidate and incumbent carry a kind (``prompt`` or
  ``config``), a name, a version, and a full SHA-256 content digest.
  The name and kind must agree, the candidate version must sort
  after the incumbent version, and the candidate must not be the
  incumbent renamed, which a shared version or a shared digest
  would mean.
- eval evidence: at least one suite, each with a suite name, a
  sample size per side, and a pass rate or score with an interval
  per side. Pass counts (``passes`` out of ``n``) get a Wilson
  interval computed here; a supplied interval must state its
  confidence level. Evidence is pinned to the candidate and
  incumbent versions, and to the candidate digest when one is
  recorded, so evidence measured on an older edit cannot promote
  the current one. Duplicate suite records hold, because two
  records for one suite is how a worse run gets quietly dropped.
- regression: the candidate minus incumbent change per suite,
  judged as a non-inferiority test against a stated tolerance.
  The whole interval for the change inside the tolerance passes,
  entirely beyond it rejects, and straddling it holds for a larger
  eval set. Lower is better metrics (error rate and friends) are
  judged in the other direction.
- rollback: a rollback target is recorded before promotion, with
  name, version, and content digest. It must not be the candidate
  itself or share the candidate digest. Rolling back to the
  incumbent is the usual case and is reported as such; an older
  target is allowed when recorded in full, unless the caller
  requires the incumbent.

Missing evidence holds: absent identity fields, absent or
undersized suites, a score with no interval, an interval at a
lower confidence than required, a missing required suite, and an
interval straddling the tolerance all hold with explicit reasons.
A measured violation rejects even when other evidence is missing,
because evidence pinned to a different version or a regression
entirely beyond tolerance is definitive on its own; the reasons
list still names every hold next to the rejection.

The decision can be recorded as an evidence bundle in the same
style as the deployment gate bundle: inputs, effective thresholds,
the report, a SHA-256 digest of each section over canonical JSON,
and an optional HMAC signature. Verification recomputes the gate
from the bundled inputs, so an edited verdict or an edited pass
rate is detected. Digests give integrity, not authenticity; the
signature is what ties a bundle to a key holder.

Limits, stated plainly. Evidence here is aggregate: a pass rate or
score and an interval per side. The change interval treats the two
sides as independent samples, so it is wider than a paired per case
analysis of the same runs; that errs toward holding, and the
shadow and checkpoint gates are the paired tools. A supplied
interval is taken at its stated confidence, with two sanity checks:
it must contain its own score, and a pass rate interval far
narrower than the sample size supports holds as implausible. The
gate cannot tell whether the suite measures anything that matters,
whether the eval cases resemble production traffic, or whether the
digest was computed over the artifact that will actually ship;
that binding belongs to the release pipeline. A promote verdict
proves only that the supplied evidence cleared the supplied
tolerance with a rollback target recorded.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping, Sequence

from .evidence import canonical_json
from .prompt_registry import LOWER_IS_BETTER

BUNDLE_KIND = "fde-toolkit.prompt-gate-evidence-bundle"
SCHEMA_VERSION = 1
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(
    r"^v?(\d+(?:\.\d+){0,3})(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")
_DIGEST_SECTIONS = ("candidate", "incumbent", "eval_evidence",
                    "rollback", "thresholds", "report")


@dataclass(frozen=True)
class PromptGateThresholds:
    """Tolerance and evidence floors for ``evaluate_prompt_promotion``.

    ``max_regression`` is the largest candidate minus incumbent
    drop tolerated per suite, in the metric's own units (a fraction
    for a pass rate, milliseconds for a latency score). It is the
    stated tolerance the promotion is judged against; set it before
    looking at the evidence. ``min_sample_size`` is the smallest
    per side sample a verdict may rest on. ``confidence`` is the
    two sided level for the change interval and for Wilson
    intervals computed from pass counts; a supplied interval below
    this level holds. ``required_suites`` names suites that must
    be present in the evidence. ``require_version_increase`` holds
    when versions do not sort as dotted numbers and rejects when
    the candidate does not sort after the incumbent; set it to
    False only for version schemes this gate cannot order, such as
    content hashes used as versions. ``require_content_digest``
    and ``require_rollback_digest`` hold when a full SHA-256 digest
    is missing; waive them explicitly only when the release system
    records digests somewhere this gate cannot see.
    ``require_rollback_is_incumbent`` rejects a rollback target
    that is not the incumbent.
    """

    max_regression: float = 0.01
    min_sample_size: int = 100
    confidence: float = 0.95
    required_suites: tuple = ()
    require_version_increase: bool = True
    require_content_digest: bool = True
    require_rollback_digest: bool = True
    require_rollback_is_incumbent: bool = False

    def __post_init__(self) -> None:
        if not _is_number(self.max_regression) \
                or float(self.max_regression) < 0.0:
            raise ValueError("max_regression must be a number >= 0")
        if not isinstance(self.min_sample_size, int) \
                or isinstance(self.min_sample_size, bool) \
                or self.min_sample_size < 1:
            raise ValueError("min_sample_size must be a positive integer")
        if not _is_number(self.confidence) \
                or not 0.5 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0.5 and 1.0")
        suites = self.required_suites
        if isinstance(suites, str) \
                or not isinstance(suites, (tuple, list)) \
                or not all(isinstance(s, str) and s for s in suites):
            raise ValueError(
                "required_suites must be a list of non-empty strings")
        object.__setattr__(self, "required_suites", tuple(suites))
        for name in ("require_version_increase",
                     "require_content_digest",
                     "require_rollback_digest",
                     "require_rollback_is_incumbent"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")

    @classmethod
    def from_dict(cls, data: Mapping) -> "PromptGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown prompt gate thresholds: {', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_suites"] = list(self.required_suites)
        return data


def content_digest(content: object) -> str:
    """SHA-256 digest of prompt text or a config mapping.

    Strings hash as UTF-8, bytes hash as supplied, and mappings and
    lists hash over the canonical JSON encoding used by evidence
    bundles, so key order in a config file does not change the
    digest. This is the digest the gate expects in
    ``content_digest`` fields.
    """
    if isinstance(content, str):
        payload = content.encode("utf-8")
    elif isinstance(content, (bytes, bytearray)):
        payload = bytes(content)
    else:
        payload = canonical_json(content).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _text_id(record: Mapping, keys: Sequence[str]) -> str | None:
    for key in keys:
        value = record.get(key)
        if value is None or isinstance(value, bool):
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _digest(value: object) -> str | None:
    """Normalized SHA-256 hex digest, or None when malformed."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    return text if _DIGEST_RE.match(text) else None


def _identity_digest(record: Mapping) -> tuple[str | None, bool]:
    """(digest, supplied) from the digest fields of an identity."""
    for key in ("content_digest", "digest", "sha256", "content_hash"):
        if key in record and record.get(key) is not None:
            return _digest(record.get(key)), True
    return None, False


def _version_key(version: str | None) -> tuple | None:
    """Sort key for dotted numeric versions, or None if unparseable."""
    if not version:
        return None
    match = _VERSION_RE.match(version.strip())
    if not match:
        return None
    parts = [int(p) for p in match.group(1).split(".")]
    while len(parts) < 4:
        parts.append(0)
    # A pre-release suffix sorts before the plain release.
    suffix = match.group(2)
    return (*parts, 0 if suffix else 1, suffix or "")


def _z(confidence: float) -> float:
    return statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)


def _wilson(passes: int, n: int,
            confidence: float) -> tuple[float, float, float]:
    """Wilson score interval for a pass rate."""
    rate = passes / n
    z = _z(confidence)
    denom = 1.0 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * math.sqrt(
        rate * (1.0 - rate) / n + z * z / (4 * n * n)) / denom
    return rate, max(0.0, centre - half), min(1.0, centre + half)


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


def _identity(record: Mapping | None) -> dict:
    data = record if isinstance(record, Mapping) else {}
    digest, digest_supplied = _identity_digest(data)
    kind = _text_id(data, ("kind", "type"))
    return {
        "kind": kind.lower() if kind else None,
        "name": _text_id(data, ("name", "prompt_name", "config_name")),
        "version": _text_id(data, ("version", "prompt_version")),
        "digest": digest,
        "digest_supplied": digest_supplied,
        "model": _text_id(data, ("model", "model_hint")),
    }


def _identity_check(candidate: dict, incumbent: dict,
                    limits: PromptGateThresholds) -> dict:
    """Identity completeness and agreement between the two sides.

    Missing or malformed fields hold; a name, kind, version, or
    digest agreement failure rejects, because the artifact being
    promoted is definitively not a new version of the incumbent.
    """
    missing = []
    for label, side in (("candidate", candidate),
                        ("incumbent", incumbent)):
        if side["kind"] not in ("prompt", "config"):
            missing.append(f"{label} kind (prompt or config)")
        if not side["name"]:
            missing.append(f"{label} name")
        if not side["version"]:
            missing.append(f"{label} version")
        if side["digest"] is None and (
                limits.require_content_digest
                or side["digest_supplied"]):
            missing.append(
                f"{label} content_digest (64 hex SHA-256; a truncated "
                f"hash does not pin the content)")
    failures = []
    if candidate["kind"] and incumbent["kind"] \
            and candidate["kind"] != incumbent["kind"]:
        failures.append(
            f"candidate kind {candidate['kind']} does not match "
            f"incumbent kind {incumbent['kind']}")
    if candidate["name"] and incumbent["name"] \
            and candidate["name"] != incumbent["name"]:
        failures.append(
            f"candidate name {candidate['name']} does not match "
            f"incumbent name {incumbent['name']}")
    if candidate["version"] and incumbent["version"] \
            and candidate["version"] == incumbent["version"]:
        failures.append(
            "candidate version equals the incumbent version; there "
            "is no new version to promote")
    if candidate["digest"] and incumbent["digest"] \
            and candidate["digest"] == incumbent["digest"]:
        failures.append(
            "candidate content digest equals the incumbent digest; "
            "the content did not change, only the version label")
    candidate_key = _version_key(candidate["version"])
    incumbent_key = _version_key(incumbent["version"])
    if limits.require_version_increase \
            and candidate["version"] and incumbent["version"] \
            and candidate["version"] != incumbent["version"]:
        if candidate_key is None or incumbent_key is None:
            missing.append(
                "dotted numeric versions the gate can order "
                "(or waive require_version_increase explicitly)")
        elif candidate_key <= incumbent_key:
            failures.append(
                f"candidate version {candidate['version']} does not "
                f"sort after incumbent version "
                f"{incumbent['version']}; this gate promotes forward, "
                f"a revert goes through the rollback path")
    if failures:
        status = "fail"
        reason = "identity: " + "; ".join(failures)
        if missing:
            reason += "; also missing " + ", ".join(missing)
    elif missing:
        status = "hold"
        reason = ("identity: missing or malformed " + ", ".join(missing)
                  + "; an unrecorded version cannot be promoted, "
                  "holding")
    else:
        status = "pass"
        reason = (
            f"identity: {candidate['kind']} {candidate['name']} "
            f"{incumbent['version']} to {candidate['version']} with "
            f"recorded content digests that differ")
    return _check("identity", status, None, None, None, None, 0, None,
                  reason)


def _rollback_check(rollback: dict, candidate: dict, incumbent: dict,
                    limits: PromptGateThresholds) -> tuple[dict, bool]:
    """Rollback target recorded, usable, and not the candidate.

    Returns (check, rollback_is_incumbent). A missing target holds;
    a target that is the candidate, shares its digest, or belongs
    to a different name or kind rejects, because the recorded
    rollback would not restore anything.
    """
    is_incumbent = bool(
        rollback["name"] and rollback["name"] == incumbent["name"]
        and rollback["version"]
        and rollback["version"] == incumbent["version"]
        and (rollback["digest"] is None or incumbent["digest"] is None
             or rollback["digest"] == incumbent["digest"]))
    missing = []
    if not rollback["name"]:
        missing.append("rollback name")
    if not rollback["version"]:
        missing.append("rollback version")
    if rollback["digest"] is None and (
            limits.require_rollback_digest
            or rollback["digest_supplied"]):
        missing.append("rollback content_digest (64 hex SHA-256)")
    failures = []
    if rollback["kind"] and candidate["kind"] \
            and rollback["kind"] != candidate["kind"]:
        failures.append(
            f"rollback kind {rollback['kind']} does not match "
            f"candidate kind {candidate['kind']}")
    if rollback["name"] and candidate["name"] \
            and rollback["name"] != candidate["name"]:
        failures.append(
            f"rollback name {rollback['name']} does not match "
            f"candidate name {candidate['name']}")
    if rollback["version"] and candidate["version"] \
            and rollback["version"] == candidate["version"]:
        failures.append(
            "rollback version equals the candidate version; rolling "
            "back would restore the version being promoted")
    if rollback["digest"] and candidate["digest"] \
            and rollback["digest"] == candidate["digest"]:
        failures.append(
            "rollback content digest equals the candidate digest; "
            "rolling back would restore the same content")
    rollback_key = _version_key(rollback["version"])
    candidate_key = _version_key(candidate["version"])
    if rollback_key is not None and candidate_key is not None \
            and rollback_key > candidate_key:
        failures.append(
            f"rollback version {rollback['version']} sorts after "
            f"candidate version {candidate['version']}; a rollback "
            f"target newer than the candidate is not a rollback")
    if limits.require_rollback_is_incumbent and rollback["version"] \
            and not is_incumbent:
        failures.append(
            "rollback target is not the incumbent, which the "
            "thresholds require")
    if failures:
        status = "fail"
        reason = "rollback target: " + "; ".join(failures)
        if missing:
            reason += "; also missing " + ", ".join(missing)
    elif missing:
        status = "hold"
        reason = ("rollback target: missing or malformed "
                  + ", ".join(missing)
                  + "; promotion without a recorded rollback target "
                  "is how a bad version stays up, holding")
    else:
        status = "pass"
        target = "the incumbent" if is_incumbent else "an older version"
        reason = (
            f"rollback target: {rollback['name']} "
            f"{rollback['version']} ({target}) recorded with its "
            f"content digest before promotion")
    check = _check("rollback_target", status, None, None, None, None,
                   0, None, reason)
    return check, is_incumbent


def _evidence_records(eval_evidence) -> tuple[list, dict, int]:
    """Suite records plus wrapper level pins.

    Evidence is either a list of suite records or a mapping with a
    ``suites`` list and pins (candidate version, incumbent version,
    candidate digest, model) that apply to every suite. Returns
    (records, pins, malformed count).
    """
    pins: dict = {}
    records = []
    malformed = 0
    if isinstance(eval_evidence, Mapping):
        for key in ("candidate_version", "incumbent_version",
                    "candidate_digest", "candidate_name", "model"):
            if eval_evidence.get(key) is not None:
                pins[key] = eval_evidence[key]
        suites = eval_evidence.get("suites", eval_evidence.get("records"))
        if suites is None and ("suite" in eval_evidence
                               or "dataset" in eval_evidence):
            suites = [eval_evidence]
    else:
        suites = eval_evidence
    if suites is None:
        return [], pins, 0
    if isinstance(suites, (str, bytes)) \
            or not isinstance(suites, Iterable):
        return [], pins, 1
    for item in suites:
        if isinstance(item, Mapping):
            records.append(item)
        else:
            malformed += 1
    return records, pins, malformed


def _side(record: Mapping, side: str) -> dict:
    """One side of a suite record, nested or flat fields."""
    nested = record.get(side)
    if side == "incumbent" and not isinstance(nested, Mapping):
        nested = record.get("baseline")
    if isinstance(nested, Mapping):
        return dict(nested)
    prefixes = (side,) if side == "candidate" else (side, "baseline")
    flat = {}
    for key, value in record.items():
        for prefix in prefixes:
            if key.startswith(prefix + "_"):
                flat[key[len(prefix) + 1:]] = value
    return flat


def _parse_side(raw: Mapping, metric: str,
                limits: PromptGateThresholds) -> tuple[dict, list]:
    """Parse n, score, and interval for one side of one suite.

    Returns (side, problems). Problems are integrity holds: the
    evidence cannot be read as stated. A side is usable for the
    regression judgement only when it has a score and an interval
    and no problems.
    """
    problems = []
    n = None
    for key in ("n", "n_cases", "sample_size", "cases"):
        if raw.get(key) is not None:
            value = raw[key]
            if isinstance(value, int) and not isinstance(value, bool) \
                    and value >= 1:
                n = value
            else:
                problems.append(f"sample size {value!r} is not a "
                                f"positive integer")
            break
    if n is None and not problems:
        problems.append("no sample size recorded")
    passes = None
    for key in ("passes", "passed", "pass_count"):
        if raw.get(key) is not None:
            value = raw[key]
            if isinstance(value, int) and not isinstance(value, bool) \
                    and value >= 0:
                passes = value
            else:
                problems.append(f"passes {value!r} is not a "
                                f"non-negative integer")
            break
    score = None
    for key in ("score", "pass_rate", "rate", "value"):
        if raw.get(key) is not None:
            if _is_number(raw[key]):
                score = float(raw[key])
            else:
                problems.append(f"score {raw[key]!r} is not a number")
            break
    ci_low = ci_high = None
    interval = raw.get("interval", raw.get("confidence_interval"))
    if isinstance(interval, (list, tuple)) and len(interval) == 2 \
            and all(_is_number(v) for v in interval):
        ci_low, ci_high = float(interval[0]), float(interval[1])
    elif _is_number(raw.get("ci_low")) and _is_number(raw.get("ci_high")):
        ci_low, ci_high = float(raw["ci_low"]), float(raw["ci_high"])
    confidence = raw.get("confidence")
    if confidence is not None and (
            not _is_number(confidence)
            or not 0.5 < float(confidence) < 1.0):
        problems.append(f"confidence {confidence!r} is not between "
                        f"0.5 and 1.0")
        confidence = None
    confidence = float(confidence) if confidence is not None else None

    if passes is not None and n is not None:
        if passes > n:
            problems.append(f"passes {passes} exceeds sample size {n}")
        else:
            rate, wilson_low, wilson_high = _wilson(
                passes, n, limits.confidence)
            if score is not None and abs(score - rate) > max(
                    0.01, 1.0 / n):
                problems.append(
                    f"recorded score {score:.4g} disagrees with "
                    f"passes {passes} of {n} (rate {rate:.4g})")
            if score is None:
                score = rate
            if ci_low is None:
                ci_low, ci_high = wilson_low, wilson_high
                confidence = limits.confidence
    if score is None:
        problems.append("no pass rate or score recorded")
    if metric == "pass_rate" and score is not None \
            and not 0.0 <= score <= 1.0:
        problems.append(f"pass rate {score:.4g} is outside [0, 1]")
    if ci_low is None:
        problems.append(
            "no interval recorded; a point estimate alone cannot "
            "carry a promotion")
    else:
        if confidence is None:
            problems.append(
                "interval recorded with no confidence level; an "
                "interval without its level cannot be judged")
        elif confidence < limits.confidence:
            problems.append(
                f"interval confidence {confidence:.4g} is below the "
                f"required {limits.confidence:.4g}")
        if ci_low > ci_high:
            problems.append("interval low bound is above its high bound")
        elif ci_low == ci_high:
            problems.append(
                "interval has zero width, which no finite sample "
                "supports")
        elif score is not None and not ci_low <= score <= ci_high:
            problems.append(
                f"score {score:.4g} sits outside its own interval "
                f"[{ci_low:.4g}, {ci_high:.4g}]")
        elif metric == "pass_rate" and n is not None \
                and score is not None and 0.0 <= score <= 1.0:
            # A pass rate interval far narrower than the binomial
            # width at this sample size claims precision the sample
            # cannot have. Half the Wilson width is the slack for
            # stratification and rounding.
            _, wilson_low, wilson_high = _wilson(
                round(score * n), n, confidence or limits.confidence)
            if ci_high - ci_low < 0.5 * (wilson_high - wilson_low):
                problems.append(
                    f"interval width {ci_high - ci_low:.4g} is far "
                    f"narrower than a sample of {n} supports for a "
                    f"pass rate (Wilson width "
                    f"{wilson_high - wilson_low:.4g})")
    side = {
        "n": n,
        "passes": passes,
        "score": score,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": confidence,
    }
    return side, problems


def _side_se(side: dict) -> float:
    """Standard error implied by a side interval at its level."""
    width = side["ci_high"] - side["ci_low"]
    return width / (2.0 * _z(side["confidence"]))


def evaluate_prompt_promotion(
    candidate: Mapping | None = None,
    incumbent: Mapping | None = None,
    eval_evidence: Iterable | Mapping | None = None,
    rollback: Mapping | None = None,
    thresholds: PromptGateThresholds | Mapping | None = None,
) -> dict:
    """Judge a prompt or config version for promotion to production.

    ``candidate`` and ``incumbent`` are identity mappings: ``kind``
    (``prompt`` or ``config``), ``name``, ``version``,
    ``content_digest`` (full SHA-256 hex, see ``content_digest``),
    and optional ``model``. ``eval_evidence`` is a list of suite
    records, or a mapping with a ``suites`` list and version pins
    applying to every suite. Each suite record carries ``suite``,
    optional ``metric`` (default ``pass_rate``) and ``direction``,
    and ``candidate`` and ``incumbent`` sides (``baseline`` is
    accepted for the incumbent), each with ``n`` and either
    ``passes`` or a ``score`` with ``ci_low``, ``ci_high``, and
    ``confidence``. Flat ``candidate_n`` style fields are accepted
    in place of nested sides. Pins (``candidate_version``,
    ``incumbent_version``, ``candidate_digest``, ``model``) may sit
    on each record or on the wrapper. ``rollback`` is the identity
    mapping of the version to restore if promotion goes wrong.

    Returns a report with ``verdict`` (``promote``, ``hold``, or
    ``reject``), one check per guardrail, a ``summary`` with the
    per suite change and its interval, and ``reasons`` for every
    check that did not pass.
    """
    if thresholds is None:
        limits = PromptGateThresholds()
    elif isinstance(thresholds, PromptGateThresholds):
        limits = thresholds
    else:
        limits = PromptGateThresholds.from_dict(thresholds)

    candidate_id = _identity(candidate)
    incumbent_id = _identity(incumbent)
    rollback_id = _identity(rollback)
    if rollback_id["kind"] is None:
        rollback_id["kind"] = candidate_id["kind"]

    checks = [_identity_check(candidate_id, incumbent_id, limits)]
    rollback_check, rollback_is_incumbent = _rollback_check(
        rollback_id, candidate_id, incumbent_id, limits)
    checks.append(rollback_check)

    records, pins, malformed = _evidence_records(eval_evidence)

    suites = []
    seen_keys = {}
    duplicate_keys = []
    for record in records:
        suite = _text_id(record, ("suite", "name", "dataset"))
        metric = _text_id(record, ("metric",)) or "pass_rate"
        key = (suite, metric)
        if suite is not None and key in seen_keys:
            duplicate_keys.append(f"{suite}:{metric}")
            continue
        if suite is not None:
            seen_keys[key] = record
        direction_raw = _text_id(record, ("direction",))
        if direction_raw is None:
            direction = ("lower_is_better" if metric in LOWER_IS_BETTER
                         else "higher_is_better")
            direction_problem = None
        elif direction_raw in ("higher_is_better", "higher"):
            direction, direction_problem = "higher_is_better", None
        elif direction_raw in ("lower_is_better", "lower"):
            direction, direction_problem = "lower_is_better", None
        else:
            direction = "higher_is_better"
            direction_problem = f"direction {direction_raw!r} is not " \
                                f"higher_is_better or lower_is_better"
        cand_side, cand_problems = _parse_side(
            _side(record, "candidate"), metric, limits)
        inc_side, inc_problems = _parse_side(
            _side(record, "incumbent"), metric, limits)
        record_confidence = record.get("confidence")
        if _is_number(record_confidence):
            for side in (cand_side, inc_side):
                if side["confidence"] is None \
                        and side["ci_low"] is not None:
                    side["confidence"] = float(record_confidence)
            # A record level confidence below the requirement is an
            # integrity problem even when sides state their own.
            if float(record_confidence) < limits.confidence:
                cand_problems.append(
                    f"record confidence "
                    f"{float(record_confidence):.4g} is below the "
                    f"required {limits.confidence:.4g}")
        # Sides that took the record confidence still need the
        # missing level and below requirement judgements.
        for label, side, problems in (
                ("candidate", cand_side, cand_problems),
                ("incumbent", inc_side, inc_problems)):
            level_problems = [
                p for p in problems
                if "no confidence level" in p
                or "interval confidence" in p]
            if side["confidence"] is not None \
                    and side["confidence"] >= limits.confidence:
                for problem in level_problems:
                    problems.remove(problem)
            elif side["confidence"] is not None \
                    and not any("interval confidence" in p
                                for p in problems):
                problems.append(
                    f"interval confidence {side['confidence']:.4g} "
                    f"is below the required {limits.confidence:.4g}")
        suites.append({
            "suite": suite,
            "metric": metric,
            "direction": direction,
            "direction_problem": direction_problem,
            "candidate": cand_side,
            "incumbent": inc_side,
            "candidate_problems": cand_problems,
            "incumbent_problems": inc_problems,
            "record": record,
        })

    # Evidence presence: suites exist, are named, are not duplicated,
    # and cover every required suite.
    presence_problems = []
    if malformed:
        presence_problems.append(
            f"{malformed} evidence records are not JSON objects")
    if not suites:
        presence_problems.append(
            "no eval evidence attached; promotion requires at least "
            "one suite with a sample size and an interval per side")
    unnamed = sum(1 for s in suites if s["suite"] is None)
    if unnamed:
        presence_problems.append(
            f"{unnamed} suite records have no suite name")
    if duplicate_keys:
        presence_problems.append(
            "duplicate evidence for " + ", ".join(sorted(duplicate_keys))
            + "; one record per suite and metric, so a worse run "
            "cannot be dropped by attaching a second record")
    present = {s["suite"] for s in suites if s["suite"]}
    missing_required = [name for name in limits.required_suites
                        if name not in present]
    if missing_required:
        presence_problems.append(
            "required suites missing from the evidence: "
            + ", ".join(missing_required))
    checks.append(_check(
        "eval_evidence",
        "hold" if presence_problems else "pass",
        float(len(suites)), None, None, None, len(suites), None,
        "eval evidence: " + (
            "; ".join(presence_problems) + "; holding"
            if presence_problems else
            f"{len(suites)} suite record(s) attached, covering every "
            f"required suite")))

    # Pinning: evidence must name the versions it measured. A pin
    # pointing at another version or digest rejects; a missing pin
    # holds, because unpinned evidence could be from any edit.
    pin_failures = []
    pin_missing = []
    for suite in suites:
        record = suite["record"]
        label = suite["suite"] or "unnamed suite"
        merged = dict(pins)
        for key in ("candidate_version", "incumbent_version",
                    "candidate_digest", "candidate_name", "model"):
            if record.get(key) is not None:
                merged[key] = record[key]
        cand_version = _text_id(merged, ("candidate_version",))
        inc_version = _text_id(merged, ("incumbent_version",))
        cand_name = _text_id(merged, ("candidate_name",))
        cand_digest = _digest(merged.get("candidate_digest"))
        model = _text_id(merged, ("model",))
        if cand_version is None:
            pin_missing.append(f"{label} candidate_version")
        elif candidate_id["version"] \
                and cand_version != candidate_id["version"]:
            pin_failures.append(
                f"{label} evidence was measured on candidate version "
                f"{cand_version}, not {candidate_id['version']}")
        if inc_version is None:
            pin_missing.append(f"{label} incumbent_version")
        elif incumbent_id["version"] \
                and inc_version != incumbent_id["version"]:
            pin_failures.append(
                f"{label} evidence was measured against incumbent "
                f"version {inc_version}, not "
                f"{incumbent_id['version']}")
        if cand_name and candidate_id["name"] \
                and cand_name != candidate_id["name"]:
            pin_failures.append(
                f"{label} evidence names {cand_name}, not "
                f"{candidate_id['name']}")
        if merged.get("candidate_digest") is not None:
            if cand_digest is None:
                pin_missing.append(
                    f"{label} candidate_digest (64 hex SHA-256)")
            elif candidate_id["digest"] \
                    and cand_digest != candidate_id["digest"]:
                pin_failures.append(
                    f"{label} evidence was measured on content digest "
                    f"{cand_digest[:12]}..., not the candidate digest "
                    f"{candidate_id['digest'][:12]}...; the prompt or "
                    f"config changed after the eval ran")
        if candidate_id["model"]:
            if model is None:
                pin_missing.append(
                    f"{label} model (candidate declares "
                    f"{candidate_id['model']})")
            elif model != candidate_id["model"]:
                pin_failures.append(
                    f"{label} evidence ran on model {model}, not the "
                    f"candidate model {candidate_id['model']}")
    if pin_failures:
        pin_status = "fail"
        pin_reason = "evidence pinning: " + "; ".join(pin_failures)
        if pin_missing:
            pin_reason += "; also missing " + ", ".join(pin_missing)
    elif pin_missing:
        pin_status = "hold"
        pin_reason = ("evidence pinning: missing " + ", ".join(pin_missing)
                      + "; unpinned evidence could come from any "
                      "earlier edit, holding")
    elif suites:
        pin_status = "pass"
        pin_reason = (
            "evidence pinning: every suite names the candidate and "
            "incumbent versions it measured")
    else:
        pin_status = "hold"
        pin_reason = "evidence pinning: no evidence to pin; holding"
    checks.append(_check(
        "evidence_pinning", pin_status, None, None, None, None,
        len(suites), None, pin_reason))

    # Sample size floor, per side per suite.
    undersized = []
    for suite in suites:
        label = suite["suite"] or "unnamed suite"
        for side_name in ("candidate", "incumbent"):
            n = suite[side_name]["n"]
            if n is not None and n < limits.min_sample_size:
                undersized.append(
                    f"{label} {side_name} sample {n} below the "
                    f"minimum {limits.min_sample_size}")
    if undersized:
        checks.append(_check(
            "sample_size", "hold", None, None, None,
            float(limits.min_sample_size), len(suites), None,
            "sample size: " + "; ".join(undersized)
            + "; small eval sets flip on noise, holding"))
    elif suites:
        checks.append(_check(
            "sample_size", "pass", None, None, None,
            float(limits.min_sample_size), len(suites), None,
            f"sample size: every side of every suite covers at "
            f"least {limits.min_sample_size} cases"))
    else:
        checks.append(_check(
            "sample_size", "hold", None, None, None,
            float(limits.min_sample_size), 0, None,
            "sample size: no evidence attached; holding"))

    # Integrity: each side reads as stated.
    integrity_problems = []
    for suite in suites:
        label = suite["suite"] or "unnamed suite"
        if suite["direction_problem"]:
            integrity_problems.append(
                f"{label}: {suite['direction_problem']}")
        for side_name in ("candidate", "incumbent"):
            for problem in suite[f"{side_name}_problems"]:
                integrity_problems.append(
                    f"{label} {side_name}: {problem}")
    checks.append(_check(
        "evidence_integrity",
        "hold" if integrity_problems else "pass",
        None, None, None, None, len(suites), None,
        "evidence integrity: " + (
            "; ".join(integrity_problems) + "; holding"
            if integrity_problems else
            "every score sits inside its interval at the required "
            "confidence, and pass counts agree with recorded rates")))

    # Regression per suite: non-inferiority against the tolerance.
    summary_suites = {}
    worst = None
    if not suites:
        checks.append(_check(
            "regression", "hold", None, None, None,
            -limits.max_regression, 0, None,
            "regression: no eval evidence supplied, so no change "
            "against the incumbent can be judged; holding"))
    for index, suite in enumerate(suites):
        label = suite["suite"] or f"unnamed-{index}"
        key = f"{label}:{suite['metric']}"
        cand, inc = suite["candidate"], suite["incumbent"]
        usable = (
            suite["suite"] is not None
            and not suite["direction_problem"]
            and not suite["candidate_problems"]
            and not suite["incumbent_problems"]
            and cand["score"] is not None and inc["score"] is not None
            and cand["ci_low"] is not None
            and inc["ci_low"] is not None)
        entry = {
            "suite": suite["suite"],
            "metric": suite["metric"],
            "direction": suite["direction"],
            "candidate": {k: cand[k] for k in
                          ("n", "passes", "score", "ci_low", "ci_high")},
            "incumbent": {k: inc[k] for k in
                          ("n", "passes", "score", "ci_low", "ci_high")},
            "change": None,
            "change_ci_low": None,
            "change_ci_high": None,
            "tolerance": limits.max_regression,
            "status": "hold",
        }
        if not usable:
            checks.append(_check(
                f"regression:{key}", "hold", None, None, None,
                -limits.max_regression, 0, None,
                f"suite {label} ({suite['metric']}): evidence is "
                f"incomplete or inconsistent, so the change against "
                f"the incumbent cannot be judged; holding"))
            summary_suites[key] = entry
            continue
        change = cand["score"] - inc["score"]
        half = _z(limits.confidence) * math.sqrt(
            _side_se(cand) ** 2 + _side_se(inc) ** 2)
        ci_low, ci_high = change - half, change + half
        tolerance = limits.max_regression
        if suite["direction"] == "higher_is_better":
            regression_amount = -change
            if ci_low >= -tolerance:
                status = "pass"
                verdict_text = "sits inside"
            elif ci_high < -tolerance:
                status = "fail"
                verdict_text = "sits entirely beyond"
            else:
                status = "hold"
                verdict_text = "straddles"
            budget = -tolerance
        else:
            regression_amount = change
            if ci_high <= tolerance:
                status = "pass"
                verdict_text = "sits inside"
            elif ci_low > tolerance:
                status = "fail"
                verdict_text = "sits entirely beyond"
            else:
                status = "hold"
                verdict_text = "straddles"
            budget = tolerance
        reason = (
            f"suite {label} ({suite['metric']}, "
            f"{suite['direction'].replace('_', ' ')}): candidate "
            f"{cand['score']:.4g} on {cand['n']} cases against "
            f"incumbent {inc['score']:.4g} on {inc['n']} cases, "
            f"change {change:.4g} with interval "
            f"[{ci_low:.4g}, {ci_high:.4g}] {verdict_text} the "
            f"tolerated regression {tolerance:.4g}")
        if status == "hold":
            reason += "; the eval set cannot tell yet, holding " \
                      "for more cases"
        entry.update({
            "change": change,
            "change_ci_low": ci_low,
            "change_ci_high": ci_high,
            "status": status,
        })
        summary_suites[key] = entry
        if worst is None or regression_amount > worst[2]:
            worst = (label, suite["metric"], regression_amount)
        checks.append(_check(
            f"regression:{key}", status, change, ci_low, ci_high,
            budget, min(cand["n"] or 0, inc["n"] or 0), None, reason))

    statuses = {check["status"] for check in checks}
    if "fail" in statuses:
        verdict = "reject"
    elif statuses == {"pass"}:
        verdict = "promote"
    else:
        verdict = "hold"
    summary = {
        "kind": candidate_id["kind"],
        "name": candidate_id["name"],
        "candidate_version": candidate_id["version"],
        "incumbent_version": incumbent_id["version"],
        "rollback_version": rollback_id["version"],
        "rollback_is_incumbent": rollback_is_incumbent,
        "n_suites": len(suites),
        "suites": summary_suites,
        "worst_regression": (
            {"suite": worst[0], "metric": worst[1],
             "regression_amount": worst[2]} if worst else None),
    }
    return {
        "verdict": verdict,
        "checks": checks,
        "summary": summary,
        "reasons": [c["reason"] for c in checks
                    if c["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_prompt_gate(report: Mapping) -> str:
    """Plain text rendering of a promotion report, for terminals and CI."""
    summary = report.get("summary") or {}
    kind = summary.get("kind") or "prompt"
    lines = [f"{kind} promotion gate: {report['verdict']}"]
    if summary.get("name"):
        lines.append(
            f"  {summary['name']} {summary.get('incumbent_version')} "
            f"to {summary.get('candidate_version')}, rollback "
            f"{summary.get('rollback_version')}")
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


# Evidence bundles, in the same style as the deployment gate bundle
# in evidence.py: section digests over canonical JSON, verification
# by digest check plus gate recomputation, optional HMAC signing,
# and signature handling that fails closed.


def _normalized(value: object, path: str) -> object:
    try:
        return json.loads(canonical_json(value))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def _section_digest(value: object) -> str:
    return hashlib.sha256(
        canonical_json(value).encode("utf-8")).hexdigest()


def _key_bytes(signing_key: str | bytes) -> bytes:
    if isinstance(signing_key, str):
        key = signing_key.encode("utf-8")
    elif isinstance(signing_key, (bytes, bytearray)):
        key = bytes(signing_key)
    else:
        raise ValueError("signing_key must be a string or bytes")
    if not key:
        raise ValueError("signing_key must not be empty")
    return key


def _sign(bundle_digest: str, signing_key: str | bytes) -> str:
    return hmac.new(
        _key_bytes(signing_key),
        bundle_digest.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def _bundle_digest(bundle: Mapping) -> str:
    """Digest over the bundle minus the bundle digest and signature."""
    payload = {key: value for key, value in bundle.items()
               if key not in ("digests", "signature")}
    payload["digests"] = {
        key: value for key, value in bundle.get("digests", {}).items()
        if key != "bundle"
    }
    return _section_digest(payload)


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("created_at must be an ISO 8601 string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"created_at is not an ISO 8601 timestamp: {value!r}") from None


def build_prompt_gate_bundle(
    candidate: Mapping | None = None,
    incumbent: Mapping | None = None,
    eval_evidence: Iterable | Mapping | None = None,
    rollback: Mapping | None = None,
    thresholds: PromptGateThresholds | Mapping | None = None,
    metadata: Mapping | None = None,
    created_at: str | None = None,
    signing_key: str | bytes | None = None,
    toolkit_version: str | None = None,
) -> dict:
    """Build an evidence bundle for one promotion decision.

    The gate is evaluated here, from the supplied inputs, so the
    stored report always matches the stored inputs at build time.
    Inputs may be None: the gate holds on them, and the bundle
    records that absence faithfully. A bundle of a held or rejected
    promotion is still valid evidence. ``metadata`` is a JSON
    object for context such as environment or ticket; it is covered
    by the digests like everything else. ``created_at`` defaults to
    the current UTC time; pass it explicitly for a reproducible
    bundle. ``signing_key`` adds an HMAC-SHA256 signature over the
    bundle digest.
    """
    if toolkit_version is None:
        from . import __version__

        toolkit_version = __version__
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()
    _parse_timestamp(created_at)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a JSON object")

    inputs = {
        "candidate": _normalized(candidate, "$.inputs.candidate"),
        "incumbent": _normalized(incumbent, "$.inputs.incumbent"),
        "eval_evidence": _normalized(
            eval_evidence, "$.inputs.eval_evidence"),
        "rollback": _normalized(rollback, "$.inputs.rollback"),
    }
    report = evaluate_prompt_promotion(
        candidate=inputs["candidate"],
        incumbent=inputs["incumbent"],
        eval_evidence=inputs["eval_evidence"],
        rollback=inputs["rollback"],
        thresholds=thresholds,
    )
    bundle: dict = {
        "kind": BUNDLE_KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at,
        "toolkit_version": toolkit_version,
        "metadata": _normalized(metadata, "$.metadata"),
        "inputs": inputs,
        "thresholds": report["thresholds"],
        "report": report,
    }
    bundle["digests"] = {
        "algorithm": "sha256",
        "candidate": _section_digest(inputs["candidate"]),
        "incumbent": _section_digest(inputs["incumbent"]),
        "eval_evidence": _section_digest(inputs["eval_evidence"]),
        "rollback": _section_digest(inputs["rollback"]),
        "thresholds": _section_digest(bundle["thresholds"]),
        "report": _section_digest(report),
        "metadata": _section_digest(bundle["metadata"]),
    }
    bundle["digests"]["bundle"] = _bundle_digest(bundle)
    if signing_key is None:
        bundle["signature"] = None
    else:
        bundle["signature"] = {
            "algorithm": "hmac-sha256",
            "value": _sign(bundle["digests"]["bundle"], signing_key),
        }
    return bundle


def _bundle_check(name: str, passed: bool, reason: str) -> dict:
    return {"name": name, "passed": passed, "reason": reason}


def verify_prompt_gate_bundle(
    bundle: object,
    signing_key: str | bytes | None = None,
) -> dict:
    """Verify a promotion evidence bundle and report every check.

    Returns ``valid``, the gate ``verdict`` recorded in the bundle
    (None when unreadable), ``signed``, and per-check results.
    Malformed bundles fail checks with explicit reasons instead of
    raising. Signature handling fails closed, as in the deployment
    gate bundle: a signed bundle verified without a key is invalid,
    and a key supplied for an unsigned bundle is invalid. An
    unsigned bundle verified without a key can be valid, but that
    validity means integrity only, and the signature check says so.
    """
    if signing_key is not None:
        _key_bytes(signing_key)
    checks: list[dict] = []

    if not isinstance(bundle, Mapping):
        checks.append(_bundle_check(
            "structure", False, "bundle is not a JSON object"))
        return {"valid": False, "verdict": None, "signed": False,
                "checks": checks}

    kind_ok = bundle.get("kind") == BUNDLE_KIND
    schema_ok = bundle.get("schema_version") == SCHEMA_VERSION
    checks.append(_bundle_check(
        "structure",
        kind_ok and schema_ok,
        "kind and schema_version recognised"
        if kind_ok and schema_ok
        else f"unrecognised kind {bundle.get('kind')!r} or "
             f"schema_version {bundle.get('schema_version')!r}",
    ))
    try:
        _parse_timestamp(bundle.get("created_at"))
        checks.append(_bundle_check(
            "created_at", True,
            f"recorded at {bundle.get('created_at')}"))
    except ValueError as exc:
        checks.append(_bundle_check("created_at", False, str(exc)))
    version = bundle.get("toolkit_version")
    checks.append(_bundle_check(
        "toolkit_version",
        isinstance(version, str) and bool(version),
        f"built with toolkit version {version}"
        if isinstance(version, str) and version
        else "toolkit_version missing; provenance unknown",
    ))

    inputs = bundle.get("inputs")
    inputs = inputs if isinstance(inputs, Mapping) else {}
    sections = {
        "candidate": inputs.get("candidate"),
        "incumbent": inputs.get("incumbent"),
        "eval_evidence": inputs.get("eval_evidence"),
        "rollback": inputs.get("rollback"),
        "thresholds": bundle.get("thresholds"),
        "report": bundle.get("report"),
        "metadata": bundle.get("metadata"),
    }
    digests = bundle.get("digests")
    digests = digests if isinstance(digests, Mapping) else {}
    checks.append(_bundle_check(
        "digest_algorithm",
        digests.get("algorithm") == "sha256",
        "digests use sha256 over canonical JSON"
        if digests.get("algorithm") == "sha256"
        else f"unknown digest algorithm {digests.get('algorithm')!r}",
    ))
    for name in (*_DIGEST_SECTIONS, "metadata"):
        stored = digests.get(name)
        try:
            actual = _section_digest(sections[name])
        except ValueError as exc:
            checks.append(_bundle_check(f"digest:{name}", False, str(exc)))
            continue
        checks.append(_bundle_check(
            f"digest:{name}",
            isinstance(stored, str) and hmac.compare_digest(stored, actual),
            f"{name} section matches its digest"
            if stored == actual
            else f"{name} section does not match its recorded digest; "
                 "it was edited after bundling or the digest was replaced",
        ))
    try:
        actual_bundle = _bundle_digest(bundle)
        stored_bundle = digests.get("bundle")
        bundle_ok = (
            isinstance(stored_bundle, str)
            and hmac.compare_digest(stored_bundle, actual_bundle)
        )
        checks.append(_bundle_check(
            "digest:bundle",
            bundle_ok,
            "whole bundle matches its digest"
            if bundle_ok
            else "bundle contents do not match the recorded bundle digest",
        ))
    except ValueError as exc:
        actual_bundle = None
        checks.append(_bundle_check("digest:bundle", False, str(exc)))

    # Recompute the gate: the verdict must follow from the inputs.
    report = sections["report"] if isinstance(
        sections["report"], Mapping) else {}
    verdict = report.get("verdict") if report.get("verdict") in (
        "promote", "hold", "reject") else None
    try:
        recomputed = evaluate_prompt_promotion(
            candidate=sections["candidate"],
            incumbent=sections["incumbent"],
            eval_evidence=sections["eval_evidence"],
            rollback=sections["rollback"],
            thresholds=sections["thresholds"],
        )
        matches = canonical_json(recomputed) == canonical_json(
            sections["report"])
        checks.append(_bundle_check(
            "gate_recomputation",
            matches,
            "stored report is exactly what the bundled inputs and "
            "thresholds produce"
            if matches
            else "stored report does not follow from the bundled "
                 "inputs and thresholds; recomputation gives verdict "
                 f"{recomputed['verdict']!r}",
        ))
    except (ValueError, TypeError) as exc:
        checks.append(_bundle_check(
            "gate_recomputation", False,
            f"gate cannot be recomputed from the bundle: {exc}"))

    signature = bundle.get("signature")
    signed = isinstance(signature, Mapping)
    if signed and signing_key is not None:
        expected = (
            _sign(actual_bundle, signing_key)
            if actual_bundle is not None else None
        )
        value = signature.get("value")
        ok = (
            signature.get("algorithm") == "hmac-sha256"
            and expected is not None
            and isinstance(value, str)
            and hmac.compare_digest(value, expected)
        )
        checks.append(_bundle_check(
            "signature", ok,
            "HMAC signature matches the supplied key"
            if ok
            else "HMAC signature does not match the supplied key; the "
                 "bundle was rebuilt or signed with a different key",
        ))
    elif signed:
        checks.append(_bundle_check(
            "signature", False,
            "bundle is signed but no signing key was supplied; "
            "authenticity is unverified, failing closed",
        ))
    elif signing_key is not None:
        checks.append(_bundle_check(
            "signature", False,
            "a signing key was supplied but the bundle is unsigned; "
            "expected authenticity is absent",
        ))
    else:
        checks.append(_bundle_check(
            "signature", True,
            "unsigned bundle; validity means integrity only, not "
            "authenticity",
        ))

    return {
        "valid": all(check["passed"] for check in checks),
        "verdict": verdict,
        "signed": signed,
        "checks": checks,
    }


def format_prompt_gate_bundle(bundle: Mapping) -> str:
    """Plain text summary of a bundle, for terminals and CI logs."""
    report = bundle.get("report") or {}
    summary = report.get("summary") or {}
    digests = bundle.get("digests") or {}
    signature = bundle.get("signature")
    lines = [
        f"prompt gate evidence bundle: verdict {report.get('verdict')}",
        f"  {summary.get('kind')} {summary.get('name')} "
        f"{summary.get('incumbent_version')} to "
        f"{summary.get('candidate_version')}, rollback "
        f"{summary.get('rollback_version')}",
        f"  created_at: {bundle.get('created_at')}",
        f"  toolkit_version: {bundle.get('toolkit_version')}",
        f"  bundle digest: {digests.get('bundle')}",
        "  signature: "
        + ("hmac-sha256" if isinstance(signature, Mapping) else "none"),
    ]
    metadata = bundle.get("metadata") or {}
    for key in sorted(metadata):
        lines.append(f"  metadata {key}: {metadata[key]}")
    return "\n".join(lines)


def format_prompt_gate_verification(report: Mapping) -> str:
    """Plain text rendering of a verification report."""
    state = "valid" if report["valid"] else "INVALID"
    lines = [
        f"prompt gate evidence bundle verification: {state} "
        f"(gate verdict {report['verdict']}, "
        f"signed {'yes' if report['signed'] else 'no'})"
    ]
    for check in report["checks"]:
        mark = "ok  " if check["passed"] else "FAIL"
        lines.append(f"  [{mark}] {check['name']}: {check['reason']}")
    return "\n".join(lines)
