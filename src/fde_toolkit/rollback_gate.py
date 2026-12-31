"""Rollback readiness gate: ready, hold, or not ready.

The promotion gates in this toolkit record a rollback target before
a candidate ships. Recording a target is not the same as being able
to roll back. The target artifact may have been deleted by a
retention policy, the rehearsal on file may restore a different pair
of versions than the one about to ship, the restore may take longer
than the incident budget allows, and the candidate may write state
the incumbent cannot read. Each of those is discovered during the
incident if nobody checks before the promotion.

This module judges a rollback rehearsal ledger. The caller supplies
candidate, incumbent, and rollback target identity, the state
changes the candidate makes, and rehearsal records of actually
restoring the target from the candidate. The verdict is ready only
when every check passes on evidence pinned to this exact pair:

- Identity: candidate, incumbent, and target name the same kind and
  name, the candidate version sorts after the incumbent, and the
  target is the incumbent (or, with that requirement relaxed, a
  version before the candidate), never the candidate itself. A
  candidate carrying the incumbent version with a different digest
  is an in-place mutation and is not ready, because there is no
  version left to roll back to. Digests are required by default, and
  a target digest that disagrees with the incumbent digest is not
  ready: the artifact on file is not the artifact that was running.
- Availability: the target artifact must be declared available. A
  target reported unavailable is not ready; a missing declaration
  holds, because retention is exactly the thing that changes
  quietly between promotions.
- State changes: every change the candidate makes is declared with
  a reversibility class. Reversible changes pass. Compensating and
  irreversible changes pass only with a verified compensation, such
  as a snapshot restore or a backfill that was itself rehearsed. An
  irreversible change with no verified compensation is not ready,
  because no rehearsal of the artifact can undo it. An unknown or
  missing class holds. An empty list is a positive claim that the
  candidate changes no state; omitting the list holds.
- Rehearsals: only records pinned to the candidate version as the
  source and the target version as the destination count, with
  digests checked when present. Rehearsals of other pairs are
  reported and ignored, so last quarter's successful restore cannot
  vouch for this promotion. The success rate over pinned rehearsals
  is judged by a Wilson interval against a floor: the whole
  interval at or above the floor passes, entirely below it is not
  ready, and straddling it holds for more rehearsals. Three clean
  rehearsals hold under the defaults, which is the point: a small
  clean ledger cannot yet tell a reliable restore from a lucky one.
  The latest pinned rehearsal must have succeeded; a latest failure
  or partial restore is not ready even when older rehearsals passed,
  because the most recent evidence is the state of the restore path
  now. Duplicate rehearsal ids hold, since two records for one
  rehearsal is how a failure gets dropped from the ledger.
- Restore time: the slowest successful pinned rehearsal, not the
  fastest and not the mean, is judged against the restore budget.
  An incident pays the slow restore, so the budget check reads the
  tail of the ledger. A slowest restore over budget is not ready; a
  missing duration holds.
- Recency: the latest pinned rehearsal must sit inside a maximum
  age at the stated evaluation time. A stale rehearsal holds rather
  than failing, because rehearsing again fixes it. A rehearsal
  dated after the evaluation time holds: the ledger clock and the
  evaluation clock disagree, and neither reading is evidence.
- Smoke checks and data loss: the latest successful pinned
  rehearsal carries named smoke checks run after the restore.
  Required checks must be present, a failed required check is not
  ready, and the exact pass fraction must clear a floor (all of
  them, by default). Data loss records on any pinned rehearsal
  above the allowance (zero by default) are not ready; a missing
  count on the latest successful rehearsal holds.

The gate fails closed to hold on missing, duplicated, malformed, or
undersized evidence. A measured not ready still reports when other
evidence is missing, and the reasons list names every hold next to
it, because a deleted rollback target should not wait for a missing
smoke check to be fixed before anyone hears about it.

The gate cannot prove the rehearsals ran where the records claim,
that the smoke checks cover what production needs, or that the
state change list is complete; an undeclared schema change is
invisible here. It also says nothing about whether rolling back is
the right incident response, only whether the recorded restore path
has recent, pinned, successful evidence behind it. Repeatedly
rehearsing until the interval passes and then stopping spends the
confidence the interval claims, the same peeking caveat as the
other interval gates: set the floor and the minimum before looking
at the ledger.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from statistics import NormalDist
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RollbackGateThresholds:
    """Thresholds for ``evaluate_rollback_readiness``.

    Defaults are starting points, not standards. ``min_rehearsals``
    is the smallest pinned ledger a verdict may rest on, and
    ``min_success_rate`` is the floor the whole Wilson interval for
    the pinned success rate must clear at ``confidence``.
    ``max_restore_seconds`` budgets the slowest successful pinned
    restore. ``max_rehearsal_age_days`` bounds the age of the latest
    pinned rehearsal at the evaluation time.
    ``max_data_loss_records`` allows that many lost records on a
    pinned rehearsal. ``min_smoke_pass_fraction`` is the exact pass
    fraction the latest successful rehearsal must reach, and
    ``required_smoke_checks`` names checks that must be present and
    passing there. ``required_state_changes`` names state changes
    that must be declared. ``required_environment``, when set, is
    the environment the latest pinned rehearsal must name.
    ``require_target_is_incumbent`` pins the target to the incumbent
    version; relax it only for a deliberate rollback past the
    incumbent. ``require_digests`` requires a content digest on all
    three identities.
    """

    min_rehearsals: int = 3
    min_success_rate: float = 0.5
    confidence: float = 0.95
    max_restore_seconds: float = 900.0
    max_rehearsal_age_days: float = 30.0
    max_data_loss_records: int = 0
    min_smoke_pass_fraction: float = 1.0
    required_smoke_checks: tuple = ()
    required_state_changes: tuple = ()
    required_environment: str | None = None
    require_target_is_incumbent: bool = True
    require_digests: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.min_rehearsals, int) \
                or isinstance(self.min_rehearsals, bool) \
                or self.min_rehearsals < 1:
            raise ValueError(
                "min_rehearsals must be a positive integer")
        for name in ("min_success_rate", "min_smoke_pass_fraction"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not _is_number(self.confidence) \
                or not 0.0 < float(self.confidence) < 1.0:
            raise ValueError(
                "confidence must be between 0 and 1, exclusive")
        for name in ("max_restore_seconds", "max_rehearsal_age_days"):
            value = getattr(self, name)
            if not _is_number(value) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive number")
        if not isinstance(self.max_data_loss_records, int) \
                or isinstance(self.max_data_loss_records, bool) \
                or self.max_data_loss_records < 0:
            raise ValueError(
                "max_data_loss_records must be a non-negative integer")
        for name in ("required_smoke_checks", "required_state_changes"):
            names = getattr(self, name)
            if isinstance(names, str) or not isinstance(names, Sequence):
                raise ValueError(f"{name} must be a list of names")
            cleaned = []
            for entry in names:
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError(
                        f"{name} must be non-empty strings")
                cleaned.append(entry.strip())
            if len(set(cleaned)) != len(cleaned):
                raise ValueError(f"{name} must not repeat")
            object.__setattr__(self, name, tuple(cleaned))
        if self.required_environment is not None:
            if not isinstance(self.required_environment, str) \
                    or not self.required_environment.strip():
                raise ValueError(
                    "required_environment must be a non-empty string "
                    "or None")
            object.__setattr__(
                self, "required_environment",
                self.required_environment.strip())
        for name in ("require_target_is_incumbent", "require_digests"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false")

    @classmethod
    def from_dict(cls, data: Mapping) -> "RollbackGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown rollback gate thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_smoke_checks"] = list(self.required_smoke_checks)
        data["required_state_changes"] = list(
            self.required_state_changes)
        return data


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _count(value: object) -> int | None:
    """A non-negative whole count, or None when unusable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) \
            and value >= 0 and value.is_integer():
        return int(value)
    return None


def _wilson_interval(successes: int, total: int, confidence: float):
    """Wilson score interval for a binomial proportion."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _version_key(version: object) -> tuple | None:
    """Dotted numeric version as a comparable tuple, else None."""
    if isinstance(version, bool):
        return None
    if isinstance(version, int):
        return (version,)
    if not isinstance(version, str) or not version.strip():
        return None
    parts = version.strip().split(".")
    key = []
    for part in parts:
        if not part.isdigit():
            return None
        key.append(int(part))
    return tuple(key)


def _version_text(version: object) -> str | None:
    if isinstance(version, bool):
        return None
    if isinstance(version, int):
        return str(version)
    if isinstance(version, str) and version.strip():
        return version.strip()
    return None


def _parse_time(value: object) -> datetime | None:
    """ISO 8601 timestamp as an aware datetime, else None.

    A trailing Z is accepted. A timestamp with no offset is read as
    UTC, so rehearsal ages never depend on the host timezone.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


_IDENTITY_KEYS = {
    "kind", "name", "version", "digest", "content_digest",
    "artifact_available",
}
_REHEARSAL_KEYS = {
    "rehearsal_id", "id", "from_version", "to_version",
    "from_digest", "to_digest", "environment", "completed_at",
    "duration_seconds", "outcome", "smoke_checks",
    "data_loss_records",
}
_STATE_CHANGE_KEYS = {
    "name", "kind", "reversibility", "compensation_verified",
    "compensation_digest",
}
_SMOKE_KEYS = {"name", "passed"}


class _Checks:
    """Ordered check rows; the verdict reads the worst status."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, status: str, reason: str) -> None:
        self.rows.append(
            {"check": check, "status": status, "reason": reason})

    def ok(self, check: str, reason: str) -> None:
        self.add(check, "ok", reason)

    def hold(self, check: str, reason: str) -> None:
        self.add(check, "hold", reason)

    def not_ready(self, check: str, reason: str) -> None:
        self.add(check, "not_ready", reason)


def _identity(label: str, value: object, checks: _Checks,
              limits: RollbackGateThresholds) -> dict:
    """Read one identity mapping; missing pieces hold by name."""
    identity = {"kind": None, "name": None, "version": None,
                "digest": None, "artifact_available": None}
    if value is None:
        checks.hold(
            f"{label}_identity",
            f"{label} identity not supplied; holding")
        return identity
    if not isinstance(value, Mapping):
        checks.hold(
            f"{label}_identity",
            f"{label} identity must be an object; holding")
        return identity
    unknown = sorted(set(value) - _IDENTITY_KEYS)
    if unknown:
        checks.hold(
            f"{label}_identity",
            f"{label} identity has unknown fields "
            f"{', '.join(unknown)}; holding instead of guessing "
            "what they mean")
    for field in ("kind", "name"):
        raw = value.get(field)
        if isinstance(raw, str) and raw.strip():
            identity[field] = raw.strip()
        else:
            checks.hold(
                f"{label}_identity",
                f"{label} {field} missing or not a non-empty "
                "string; holding")
    identity["version"] = _version_text(value.get("version"))
    if identity["version"] is None:
        checks.hold(
            f"{label}_identity",
            f"{label} version missing; holding, because rehearsals "
            "pin to versions")
    digest = value.get("digest", value.get("content_digest"))
    if isinstance(digest, str) and digest.strip():
        identity["digest"] = digest.strip()
    elif digest is not None:
        checks.hold(
            f"{label}_identity",
            f"{label} digest must be a non-empty string; holding")
    elif limits.require_digests:
        checks.hold(
            f"{label}_identity",
            f"{label} digest not supplied; holding, because a "
            "version string alone does not prove which artifact "
            "the rehearsal restored")
    available = value.get("artifact_available")
    if isinstance(available, bool):
        identity["artifact_available"] = available
    elif available is not None:
        checks.hold(
            f"{label}_identity",
            f"{label} artifact_available must be true or false; "
            "holding")
    return identity


def _check_identity_agreement(candidate: dict, incumbent: dict,
                              target: dict, checks: _Checks,
                              limits: RollbackGateThresholds) -> None:
    for field in ("kind", "name"):
        values = {row[field] for row in (candidate, incumbent, target)
                  if row[field] is not None}
        if len(values) > 1:
            checks.not_ready(
                "identity_agreement",
                f"candidate, incumbent, and rollback target disagree "
                f"on {field} ({', '.join(sorted(values))}); not "
                "ready, because the target is not a version of the "
                "thing being promoted")
    cand_v = _version_key(candidate["version"])
    inc_v = _version_key(incumbent["version"])
    target_v = _version_key(target["version"])
    versions = (candidate["version"], incumbent["version"],
                target["version"])
    if all(versions) and (cand_v is None or inc_v is None
                          or target_v is None):
        checks.hold(
            "version_ordering",
            "versions must be dotted numbers to order them "
            f"(candidate {versions[0]}, incumbent {versions[1]}, "
            f"target {versions[2]}); holding instead of guessing "
            "which one is newer")
    if cand_v is not None and inc_v is not None:
        if cand_v == inc_v:
            if candidate["digest"] and incumbent["digest"] \
                    and candidate["digest"] != incumbent["digest"]:
                checks.not_ready(
                    "version_ordering",
                    f"candidate carries the incumbent version "
                    f"{candidate['version']} with a different digest; "
                    "not ready, because an in-place mutation leaves "
                    "no version to roll back to")
            else:
                checks.not_ready(
                    "version_ordering",
                    f"candidate version {candidate['version']} is "
                    "the incumbent version; not ready, because there "
                    "is no change to roll back from")
        elif cand_v < inc_v:
            checks.not_ready(
                "version_ordering",
                f"candidate version {candidate['version']} sorts "
                f"before the incumbent {incumbent['version']}; not "
                "ready, because a downgrade labelled as a promotion "
                "has the rollback direction backwards")
    if target_v is not None and cand_v is not None \
            and target_v >= cand_v:
        checks.not_ready(
            "rollback_target",
            f"rollback target version {target['version']} is not "
            f"before the candidate {candidate['version']}; not "
            "ready, because rolling back to the candidate or beyond "
            "it restores nothing")
    elif limits.require_target_is_incumbent \
            and target["version"] is not None \
            and incumbent["version"] is not None \
            and target["version"] != incumbent["version"]:
        checks.not_ready(
            "rollback_target",
            f"rollback target version {target['version']} is not "
            f"the incumbent {incumbent['version']}; not ready "
            "under require_target_is_incumbent, because skipping "
            "the incumbent needs a deliberate decision, not a "
            "default")
    if target["digest"] and incumbent["digest"] \
            and target["version"] == incumbent["version"] \
            and target["digest"] != incumbent["digest"]:
        checks.not_ready(
            "rollback_target",
            "rollback target digest disagrees with the incumbent "
            "digest at the same version; not ready, because the "
            "artifact on file is not the artifact that was running")
    if target["artifact_available"] is False:
        checks.not_ready(
            "target_availability",
            "rollback target artifact is reported unavailable; not "
            "ready, because a deleted target cannot be restored "
            "during an incident")
    elif target["artifact_available"] is None:
        checks.hold(
            "target_availability",
            "rollback target artifact_available not declared; "
            "holding, because retention removes old artifacts "
            "quietly between promotions")
    else:
        checks.ok(
            "target_availability",
            "rollback target artifact declared available")


def _check_state_changes(state_changes: object, checks: _Checks,
                         limits: RollbackGateThresholds) -> dict:
    summary = {"n_state_changes": 0, "irreversible_uncompensated": 0}
    if state_changes is None:
        checks.hold(
            "state_changes",
            "state changes not supplied; holding, because an empty "
            "list is the claim that the candidate changes no state "
            "and omitting the list is not that claim")
        return summary
    if isinstance(state_changes, (str, Mapping)) \
            or not isinstance(state_changes, Sequence):
        checks.hold(
            "state_changes",
            "state changes must be a list of records; holding")
        return summary
    summary["n_state_changes"] = len(state_changes)
    names = []
    for index, change in enumerate(state_changes):
        label = f"state change {index + 1}"
        if not isinstance(change, Mapping):
            checks.hold(
                "state_changes",
                f"{label}: record must be an object; holding")
            continue
        name = change.get("name")
        if isinstance(name, str) and name.strip():
            label = f"state change {name.strip()}"
            names.append(name.strip())
        else:
            checks.hold(
                "state_changes",
                f"{label}: name missing; holding")
        unknown = sorted(set(change) - _STATE_CHANGE_KEYS)
        if unknown:
            checks.hold(
                "state_changes",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        reversibility = change.get("reversibility")
        verified = change.get("compensation_verified")
        if verified is not None and not isinstance(verified, bool):
            checks.hold(
                "state_changes",
                f"{label}: compensation_verified must be true or "
                "false; holding")
            verified = None
        if reversibility == "reversible":
            checks.ok(
                "state_changes",
                f"{label}: declared reversible")
        elif reversibility in ("compensating", "irreversible"):
            if verified is True:
                checks.ok(
                    "state_changes",
                    f"{label}: {reversibility} with a verified "
                    "compensation")
            elif reversibility == "irreversible":
                summary["irreversible_uncompensated"] += 1
                checks.not_ready(
                    "state_changes",
                    f"{label}: irreversible with no verified "
                    "compensation; not ready, because restoring the "
                    "artifact cannot undo this change")
            else:
                checks.hold(
                    "state_changes",
                    f"{label}: compensating but the compensation "
                    "is not verified; holding until it is rehearsed")
        elif reversibility is None:
            checks.hold(
                "state_changes",
                f"{label}: reversibility not declared; holding")
        else:
            checks.hold(
                "state_changes",
                f"{label}: reversibility {reversibility!r} is not "
                "reversible, compensating, or irreversible; holding")
    duplicates = sorted({name for name in names
                         if names.count(name) > 1})
    if duplicates:
        checks.hold(
            "state_changes",
            f"duplicate state change names "
            f"{', '.join(duplicates)}; holding, because two records "
            "for one change is how the worse class gets dropped")
    for required in limits.required_state_changes:
        if required not in names:
            checks.hold(
                "state_changes",
                f"required state change {required} not declared; "
                "holding, because the changes that remain may be "
                "the harmless ones")
    if not state_changes and not limits.required_state_changes:
        checks.ok(
            "state_changes",
            "no state changes declared; the candidate claims to "
            "change no state")
    return summary


def _read_rehearsals(rehearsals: object, candidate: dict,
                     target: dict, checks: _Checks) -> list[dict]:
    """Normalise rehearsal records and mark the pinned ones."""
    rows = []
    if rehearsals is None:
        checks.hold(
            "rehearsals",
            "no rollback rehearsals supplied; holding, because a "
            "recorded target with no rehearsal is a plan, not "
            "evidence")
        return rows
    if isinstance(rehearsals, (str, Mapping)) \
            or not isinstance(rehearsals, Sequence):
        checks.hold(
            "rehearsals",
            "rehearsals must be a list of records; holding")
        return rows
    if len(rehearsals) == 0:
        checks.hold(
            "rehearsals",
            "rehearsal ledger is empty; holding, because a recorded "
            "target with no rehearsal is a plan, not evidence")
        return rows
    ids = []
    for index, record in enumerate(rehearsals):
        row = {
            "rehearsal_id": f"rehearsal-{index + 1}",
            "pinned": False,
            "outcome": None,
            "completed_at": None,
            "duration_seconds": None,
            "environment": None,
            "smoke_checks": None,
            "data_loss_records": None,
        }
        rows.append(row)
        if not isinstance(record, Mapping):
            checks.hold(
                "rehearsals",
                f"{row['rehearsal_id']}: record must be an object; "
                "holding")
            continue
        raw_id = record.get("rehearsal_id", record.get("id"))
        if isinstance(raw_id, str) and raw_id.strip():
            row["rehearsal_id"] = raw_id.strip()
            ids.append(row["rehearsal_id"])
        elif raw_id is not None:
            checks.hold(
                "rehearsals",
                f"{row['rehearsal_id']}: rehearsal_id must be a "
                "non-empty string; holding")
        label = row["rehearsal_id"]
        unknown = sorted(set(record) - _REHEARSAL_KEYS)
        if unknown:
            checks.hold(
                "rehearsals",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        from_version = _version_text(record.get("from_version"))
        to_version = _version_text(record.get("to_version"))
        if from_version is None or to_version is None:
            checks.hold(
                "rehearsals",
                f"{label}: from_version and to_version are required "
                "to pin the rehearsal; holding")
        elif candidate["version"] is not None \
                and target["version"] is not None:
            row["pinned"] = (
                from_version == candidate["version"]
                and to_version == target["version"])
        for field, identity in (("from_digest", candidate),
                                ("to_digest", target)):
            raw = record.get(field)
            if raw is None:
                continue
            if not isinstance(raw, str) or not raw.strip():
                checks.hold(
                    "rehearsals",
                    f"{label}: {field} must be a non-empty string; "
                    "holding")
            elif row["pinned"] and identity["digest"] \
                    and raw.strip() != identity["digest"]:
                checks.not_ready(
                    "rehearsals",
                    f"{label}: {field} disagrees with the pinned "
                    "identity digest; not ready, because the "
                    "rehearsal restored a different artifact than "
                    "the version names claim")
        outcome = record.get("outcome")
        if outcome in ("success", "failure", "partial"):
            row["outcome"] = outcome
        elif row["pinned"]:
            checks.hold(
                "rehearsals",
                f"{label}: outcome must be success, failure, or "
                "partial on a pinned rehearsal; holding")
        completed = _parse_time(record.get("completed_at"))
        if completed is not None:
            row["completed_at"] = completed
        elif row["pinned"]:
            checks.hold(
                "rehearsals",
                f"{label}: completed_at missing or not an ISO 8601 "
                "timestamp on a pinned rehearsal; holding")
        duration = record.get("duration_seconds")
        if _is_number(duration) and float(duration) > 0:
            row["duration_seconds"] = float(duration)
        elif duration is not None and row["pinned"]:
            checks.hold(
                "rehearsals",
                f"{label}: duration_seconds must be a positive "
                "number; holding")
        environment = record.get("environment")
        if isinstance(environment, str) and environment.strip():
            row["environment"] = environment.strip()
        elif environment is not None and row["pinned"]:
            checks.hold(
                "rehearsals",
                f"{label}: environment must be a non-empty string; "
                "holding")
        smoke = record.get("smoke_checks")
        if smoke is not None:
            row["smoke_checks"] = smoke
        loss = _count(record.get("data_loss_records"))
        if loss is not None:
            row["data_loss_records"] = loss
        elif record.get("data_loss_records") is not None \
                and row["pinned"]:
            checks.hold(
                "rehearsals",
                f"{label}: data_loss_records must be a whole "
                "number; holding")
    duplicates = sorted({entry for entry in ids if ids.count(entry) > 1})
    if duplicates:
        checks.hold(
            "rehearsals",
            f"duplicate rehearsal ids {', '.join(duplicates)}; "
            "holding, because two records for one rehearsal is how "
            "a failure gets dropped from the ledger")
    return rows


def _check_smoke(row: dict, checks: _Checks,
                 limits: RollbackGateThresholds) -> dict:
    summary = {"smoke_passed": None, "smoke_total": None,
               "smoke_pass_fraction": None}
    smoke = row["smoke_checks"]
    label = row["rehearsal_id"]
    if smoke is None:
        checks.hold(
            "smoke_checks",
            f"{label}: no smoke checks recorded on the latest "
            "successful rehearsal; holding, because a restore that "
            "was never probed may have restored a broken service")
        return summary
    if isinstance(smoke, (str, Mapping)) \
            or not isinstance(smoke, Sequence) or len(smoke) == 0:
        checks.hold(
            "smoke_checks",
            f"{label}: smoke_checks must be a non-empty list of "
            "named checks; holding")
        return summary
    passed_names = []
    failed_names = []
    seen = []
    malformed = False
    for entry in smoke:
        if not isinstance(entry, Mapping):
            malformed = True
            continue
        unknown = sorted(set(entry) - _SMOKE_KEYS)
        name = entry.get("name")
        passed = entry.get("passed")
        if unknown or not isinstance(name, str) \
                or not name.strip() or not isinstance(passed, bool):
            malformed = True
            continue
        seen.append(name.strip())
        if passed:
            passed_names.append(name.strip())
        else:
            failed_names.append(name.strip())
    if malformed:
        checks.hold(
            "smoke_checks",
            f"{label}: smoke check records need a name and a true "
            "or false passed field, with no unknown fields; holding")
        return summary
    duplicates = sorted({name for name in seen if seen.count(name) > 1})
    if duplicates:
        checks.hold(
            "smoke_checks",
            f"{label}: duplicate smoke check names "
            f"{', '.join(duplicates)}; holding")
        return summary
    total = len(seen)
    passed_count = len(passed_names)
    fraction = Fraction(passed_count, total)
    summary["smoke_passed"] = passed_count
    summary["smoke_total"] = total
    summary["smoke_pass_fraction"] = float(fraction)
    for required in limits.required_smoke_checks:
        if required not in seen:
            checks.hold(
                "smoke_checks",
                f"{label}: required smoke check {required} missing "
                "on the latest successful rehearsal; holding")
        elif required in failed_names:
            checks.not_ready(
                "smoke_checks",
                f"{label}: required smoke check {required} failed "
                "after the restore; not ready, because the restored "
                "service did not pass its own probe")
    floor = Fraction(str(float(limits.min_smoke_pass_fraction)))
    if fraction < floor:
        checks.not_ready(
            "smoke_checks",
            f"{label}: smoke pass fraction {passed_count}/{total} "
            f"is below the floor "
            f"{float(limits.min_smoke_pass_fraction):g}; not ready")
    elif not failed_names or floor < 1:
        checks.ok(
            "smoke_checks",
            f"{label}: smoke checks {passed_count}/{total} passed "
            "after the restore")
    return summary


def evaluate_rollback_readiness(
    candidate: Mapping | None = None,
    incumbent: Mapping | None = None,
    rollback_target: Mapping | None = None,
    state_changes: Sequence[Mapping] | None = None,
    rehearsals: Sequence[Mapping] | None = None,
    evaluated_at: str | None = None,
    thresholds: RollbackGateThresholds | Mapping | None = None,
) -> dict:
    """Judge whether a recorded rollback can actually be performed.

    ``candidate``, ``incumbent``, and ``rollback_target`` are
    identity mappings with ``kind``, ``name``, ``version``, and
    ``digest``; the target also declares ``artifact_available``.
    ``state_changes`` lists the changes the candidate makes, each
    with a ``name`` and a ``reversibility`` of reversible,
    compensating, or irreversible, plus ``compensation_verified``
    where a compensation exists. ``rehearsals`` is the restore
    ledger: records with ``rehearsal_id``, ``from_version``,
    ``to_version``, ``completed_at``, ``duration_seconds``,
    ``outcome`` (success, failure, or partial), ``smoke_checks``,
    and ``data_loss_records``. ``evaluated_at`` is the ISO 8601 time
    rehearsal age is judged at; it is an input, not the wall clock,
    so the same ledger always gives the same verdict.
    ``thresholds`` is a ``RollbackGateThresholds`` or a mapping of
    overrides.

    Returns a report with ``verdict`` (``ready``, ``hold``, or
    ``not_ready``), per check rows, a rehearsal ``summary``, the
    non-passing ``reasons``, and the effective ``thresholds``.
    Missing or thin evidence holds; a measured violation is not
    ready even when other evidence is missing.
    """
    if thresholds is None:
        limits = RollbackGateThresholds()
    elif isinstance(thresholds, RollbackGateThresholds):
        limits = thresholds
    else:
        limits = RollbackGateThresholds.from_dict(thresholds)

    checks = _Checks()
    candidate_id = _identity("candidate", candidate, checks, limits)
    incumbent_id = _identity("incumbent", incumbent, checks, limits)
    target_id = _identity("rollback target", rollback_target,
                          checks, limits)
    _check_identity_agreement(candidate_id, incumbent_id, target_id,
                              checks, limits)
    state_summary = _check_state_changes(state_changes, checks, limits)

    rows = _read_rehearsals(rehearsals, candidate_id, target_id,
                            checks)
    pinned = [row for row in rows if row["pinned"]]
    summary = {
        "n_rehearsals": len(rows),
        "n_pinned_rehearsals": len(pinned),
        "pinned_successes": None,
        "success_rate": None,
        "success_rate_ci_low": None,
        "success_rate_ci_high": None,
        "slowest_success_seconds": None,
        "latest_pinned_rehearsal": None,
        "latest_completed_at": None,
        "latest_age_days": None,
        "smoke_passed": None,
        "smoke_total": None,
        "smoke_pass_fraction": None,
        "max_data_loss_records": None,
        **state_summary,
    }
    if rows and not pinned:
        checks.hold(
            "rehearsals",
            f"{len(rows)} rehearsal(s) supplied but none pinned to "
            f"candidate {candidate_id['version']} restoring "
            f"target {target_id['version']}; holding, because a "
            "restore of another pair does not vouch for this one")
    if pinned:
        judged = [row for row in pinned if row["outcome"] is not None]
        successes = [row for row in judged
                     if row["outcome"] == "success"]
        summary["pinned_successes"] = len(successes)
        if len(pinned) < limits.min_rehearsals:
            checks.hold(
                "rehearsal_count",
                f"{len(pinned)} pinned rehearsal(s), below the "
                f"minimum {limits.min_rehearsals}; holding instead "
                "of judging a restore path on a thin ledger")
        if judged:
            low, high = _wilson_interval(
                len(successes), len(judged), float(limits.confidence))
            summary["success_rate"] = len(successes) / len(judged)
            summary["success_rate_ci_low"] = low
            summary["success_rate_ci_high"] = high
            floor = float(limits.min_success_rate)
            if low >= floor:
                checks.ok(
                    "rehearsal_success_rate",
                    f"pinned rehearsals {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} clears the floor {floor:g} on "
                    "the whole interval")
            elif high < floor:
                checks.not_ready(
                    "rehearsal_success_rate",
                    f"pinned rehearsals {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} sits below the floor {floor:g} "
                    "on the whole interval; not ready")
            else:
                checks.hold(
                    "rehearsal_success_rate",
                    f"pinned rehearsals {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} straddles the floor {floor:g}; "
                    "holding for more rehearsals instead of reading "
                    "a small clean ledger as proof")
        dated = [row for row in pinned
                 if row["completed_at"] is not None]
        latest = max(dated, key=lambda row: row["completed_at"],
                     default=None)
        if latest is not None:
            summary["latest_pinned_rehearsal"] = \
                latest["rehearsal_id"]
            summary["latest_completed_at"] = \
                latest["completed_at"].isoformat()
            if latest["outcome"] in ("failure", "partial"):
                checks.not_ready(
                    "latest_rehearsal",
                    f"latest pinned rehearsal "
                    f"{latest['rehearsal_id']} ended in "
                    f"{latest['outcome']}; not ready, because the "
                    "most recent evidence is the state of the "
                    "restore path now, whatever older rehearsals "
                    "did")
            elif latest["outcome"] == "success":
                checks.ok(
                    "latest_rehearsal",
                    f"latest pinned rehearsal "
                    f"{latest['rehearsal_id']} succeeded")
            evaluated = _parse_time(evaluated_at)
            if evaluated is None:
                checks.hold(
                    "rehearsal_recency",
                    "evaluated_at missing or not an ISO 8601 "
                    "timestamp; holding, because rehearsal age "
                    "cannot be judged without a stated evaluation "
                    "time")
            else:
                age_days = (evaluated - latest["completed_at"]) \
                    .total_seconds() / 86400.0
                summary["latest_age_days"] = age_days
                if age_days < 0:
                    checks.hold(
                        "rehearsal_recency",
                        f"latest pinned rehearsal "
                        f"{latest['rehearsal_id']} is dated after "
                        "the evaluation time; holding, because the "
                        "ledger clock and the evaluation clock "
                        "disagree")
                elif age_days > float(limits.max_rehearsal_age_days):
                    checks.hold(
                        "rehearsal_recency",
                        f"latest pinned rehearsal "
                        f"{latest['rehearsal_id']} is "
                        f"{age_days:.3g} days old, past the maximum "
                        f"{float(limits.max_rehearsal_age_days):g}; "
                        "holding until the restore is rehearsed "
                        "again")
                else:
                    checks.ok(
                        "rehearsal_recency",
                        f"latest pinned rehearsal "
                        f"{latest['rehearsal_id']} is "
                        f"{age_days:.3g} days old, inside the "
                        "maximum")
            if limits.required_environment is not None:
                if latest["environment"] is None:
                    checks.hold(
                        "rehearsal_environment",
                        f"latest pinned rehearsal "
                        f"{latest['rehearsal_id']} names no "
                        "environment; holding, because the required "
                        f"environment is "
                        f"{limits.required_environment}")
                elif latest["environment"] \
                        != limits.required_environment:
                    checks.hold(
                        "rehearsal_environment",
                        f"latest pinned rehearsal "
                        f"{latest['rehearsal_id']} ran in "
                        f"{latest['environment']}, not the required "
                        f"{limits.required_environment}; holding "
                        "until the restore is rehearsed where it "
                        "will run")
                else:
                    checks.ok(
                        "rehearsal_environment",
                        f"latest pinned rehearsal ran in "
                        f"{latest['environment']}")
        successful_dated = [row for row in successes
                            if row["completed_at"] is not None]
        latest_success = max(
            successful_dated, key=lambda row: row["completed_at"],
            default=None)
        durations = [row["duration_seconds"] for row in successes
                     if row["duration_seconds"] is not None]
        if successes and len(durations) < len(successes):
            checks.hold(
                "restore_time",
                "a successful pinned rehearsal records no "
                "duration_seconds; holding, because the slowest "
                "restore cannot be read from a partial ledger")
        if durations:
            slowest = max(durations)
            summary["slowest_success_seconds"] = slowest
            budget = float(limits.max_restore_seconds)
            if slowest > budget:
                checks.not_ready(
                    "restore_time",
                    f"slowest successful pinned restore took "
                    f"{slowest:g}s, over the budget {budget:g}s; "
                    "not ready, because an incident pays the slow "
                    "restore, not the fastest one in the ledger")
            else:
                checks.ok(
                    "restore_time",
                    f"slowest successful pinned restore took "
                    f"{slowest:g}s, inside the budget {budget:g}s")
        losses = [row["data_loss_records"] for row in pinned
                  if row["data_loss_records"] is not None]
        if losses:
            summary["max_data_loss_records"] = max(losses)
            if max(losses) > limits.max_data_loss_records:
                checks.not_ready(
                    "data_loss",
                    f"a pinned rehearsal lost {max(losses)} "
                    f"record(s), over the allowance "
                    f"{limits.max_data_loss_records}; not ready")
        if latest_success is not None:
            if latest_success["data_loss_records"] is None:
                checks.hold(
                    "data_loss",
                    f"latest successful rehearsal "
                    f"{latest_success['rehearsal_id']} records no "
                    "data_loss_records; holding instead of reading "
                    "silence as zero loss")
            elif latest_success["data_loss_records"] \
                    <= limits.max_data_loss_records:
                checks.ok(
                    "data_loss",
                    f"latest successful rehearsal lost "
                    f"{latest_success['data_loss_records']} "
                    "record(s), inside the allowance")
            summary.update(_check_smoke(latest_success, checks,
                                        limits))
        elif judged:
            checks.hold(
                "smoke_checks",
                "no successful pinned rehearsal to read smoke "
                "checks from; holding")

    if any(row["status"] == "not_ready" for row in checks.rows):
        verdict = "not_ready"
    elif any(row["status"] == "hold" for row in checks.rows):
        verdict = "hold"
    else:
        verdict = "ready"
    return {
        "verdict": verdict,
        "candidate": candidate_id,
        "incumbent": incumbent_id,
        "rollback_target": target_id,
        "checks": checks.rows,
        "summary": summary,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "ok"],
        "thresholds": limits.to_dict(),
    }


def format_rollback_readiness(report: Mapping) -> str:
    """One verdict line plus one line per check."""
    lines = [f"Rollback readiness verdict: {report['verdict']}"]
    summary = report.get("summary", {})
    if summary.get("n_pinned_rehearsals"):
        lines.append(
            f"  pinned rehearsals: "
            f"{summary['n_pinned_rehearsals']} of "
            f"{summary['n_rehearsals']} supplied")
    for row in report.get("checks", []):
        lines.append(f"  [{row['status']}] {row['reason']}")
    return "\n".join(lines)
