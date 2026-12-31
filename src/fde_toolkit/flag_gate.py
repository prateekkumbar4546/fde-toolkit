"""Feature flag and kill switch readiness gate.

The rollback gate decides whether a recorded target can be
restored. A feature flag is the faster lever teams reach for first:
flip the flag, traffic returns to the safe state, no deploy needed.
That lever fails in quiet ways too. A surface may read the flag
only at startup, so flipping it changes nothing until a restart. A
surface may cache the flag longer than the incident budget allows,
fall back to the enabled state when the flag service is unreachable,
read a flag with the same name in a different environment, or read
a stale copy of the configuration. The flag itself may have no
owner, no expiry date, a default that enables the candidate, or a
safe state that is the same as the enabled state, in which case
the kill switch switches nothing. And the drill on file may have
flipped a different flag, in a different environment, long ago.

This module judges whether a kill switch can actually be pulled.
The caller supplies the flag identity, the surfaces that read it,
and a drill ledger of actually flipping it to the safe state. The
verdict is ready only when every check passes on evidence pinned
to this exact flag:

- Flag identity: name, environment, and a configuration digest
  are required by default, so a drill or a surface reading a
  different configuration cannot vouch for this one. An owner is
  required by default, because an unowned flag is one nobody is
  paged for. An expiry date is required by default and must sit
  after the evaluation time; an expired flag may be cleaned up by
  a stale flag sweep, taking the kill switch with it. The enabled
  state and the safe state must both be declared and must differ.
  The default state, used when the flag service cannot be reached,
  must be the safe state: a default that enables the candidate
  turns a flag service outage into an unplanned launch.
- Surfaces: every reader of the flag is declared, and required
  surfaces can be named. Each surface must name this flag, in
  this environment, with a matching configuration digest when one
  is recorded. A surface that reads the flag only at startup is
  not ready, because flipping the flag cannot reach it. A surface
  that caches the flag must declare a cache lifetime inside the
  propagation budget; a longer cache is not ready, because the
  flip cannot arrive in time even when everything else works. A
  surface whose fallback state is not the safe state is not
  ready, for the same reason a non-safe default is. Duplicate
  surface names hold, since two records for one surface is how
  the worse reader gets dropped.
- Drills: only records pinned to this flag name and environment
  count, with the configuration digest checked when present.
  Drills of another flag or environment are reported and ignored.
  The success rate over pinned drills is judged by a Wilson
  interval against a floor: the whole interval at or above the
  floor passes, entirely below it is not ready, and straddling it
  holds for more drills. Three clean drills hold under the
  defaults, which is the point: a small clean ledger cannot yet
  tell a reliable kill switch from a lucky one. The latest pinned
  drill must have succeeded; a latest failure or partial flip is
  not ready even when older drills passed. Duplicate drill ids
  hold.
- Propagation: the slowest successful pinned drill, not the
  fastest and not the mean, is judged against the propagation
  budget, because an incident pays the slow flip. The latest
  pinned drill must sit inside a maximum age at the stated
  evaluation time; a stale drill holds until the switch is
  flipped again, and a future dated drill holds because the
  clocks disagree. An optional required environment must match
  the flag and the latest drill.
- Observed state and coverage: the latest successful drill must
  report the state it observed after the flip, and that state
  must be the safe state; a drill that reports success while
  observing the enabled state is not ready. The latest successful
  drill must name the surfaces it verified, covering every
  declared surface, because a flip verified on one surface says
  nothing about the surface that caches for an hour. A successful
  drill that also lists failed surfaces is not ready: the record
  contradicts itself in the dangerous direction.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured not ready still reports when
other evidence is missing, and the reasons list names every hold
next to it, because a startup-only surface should not wait for a
missing owner field to be fixed before anyone hears about it.

The gate cannot prove the drills ran where the records claim,
that the surface list names every reader of the flag, or that
returning to the safe state is the right incident response; an
undeclared reader is invisible here, the same limit as an
undeclared state change in the rollback gate. It also says
nothing about whether the safe state is itself healthy. Repeatedly
drilling until the interval passes and then stopping spends the
confidence the interval claims, the same peeking caveat as the
other interval gates: set the floor and the minimum before
looking at the ledger.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FlagGateThresholds:
    """Thresholds for ``evaluate_flag_readiness``.

    Defaults are starting points, not standards. ``min_drills`` is
    the smallest pinned ledger a verdict may rest on, and
    ``min_success_rate`` is the floor the whole Wilson interval
    for the pinned success rate must clear at ``confidence``.
    ``max_propagation_seconds`` budgets both the slowest
    successful pinned drill and any surface cache lifetime, since
    a flip cannot arrive faster than the longest cache holding
    the old value. ``max_drill_age_days`` bounds the age of the
    latest pinned drill at the evaluation time.
    ``required_surfaces`` names surfaces that must be declared and
    verified by the latest successful drill.
    ``required_environment``, when set, is the environment the
    flag and the latest pinned drill must name.
    ``require_digest`` requires a configuration digest on the flag
    and on every surface. ``require_owner`` requires a named flag
    owner. ``require_expiry`` requires an expiry date after the
    evaluation time.
    """

    min_drills: int = 3
    min_success_rate: float = 0.5
    confidence: float = 0.95
    max_propagation_seconds: float = 300.0
    max_drill_age_days: float = 30.0
    required_surfaces: tuple = ()
    required_environment: str | None = None
    require_digest: bool = True
    require_owner: bool = True
    require_expiry: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.min_drills, int) \
                or isinstance(self.min_drills, bool) \
                or self.min_drills < 1:
            raise ValueError("min_drills must be a positive integer")
        if not _is_number(self.min_success_rate) \
                or not 0.0 <= float(self.min_success_rate) <= 1.0:
            raise ValueError(
                "min_success_rate must be between 0 and 1")
        if not _is_number(self.confidence) \
                or not 0.0 < float(self.confidence) < 1.0:
            raise ValueError(
                "confidence must be between 0 and 1, exclusive")
        for name in ("max_propagation_seconds", "max_drill_age_days"):
            value = getattr(self, name)
            if not _is_number(value) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive number")
        names = self.required_surfaces
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError("required_surfaces must be a list of names")
        cleaned = []
        for entry in names:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(
                    "required_surfaces must be non-empty strings")
            cleaned.append(entry.strip())
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("required_surfaces must not repeat")
        object.__setattr__(self, "required_surfaces", tuple(cleaned))
        if self.required_environment is not None:
            if not isinstance(self.required_environment, str) \
                    or not self.required_environment.strip():
                raise ValueError(
                    "required_environment must be a non-empty string "
                    "or None")
            object.__setattr__(
                self, "required_environment",
                self.required_environment.strip())
        for name in ("require_digest", "require_owner",
                     "require_expiry"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false")

    @classmethod
    def from_dict(cls, data: Mapping) -> "FlagGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown flag gate thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_surfaces"] = list(self.required_surfaces)
        return data


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _wilson_interval(successes: int, total: int, confidence: float):
    """Wilson score interval for a binomial proportion."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_time(value: object) -> datetime | None:
    """ISO 8601 timestamp as an aware datetime, else None.

    A trailing Z is accepted. A timestamp with no offset is read as
    UTC, so drill ages never depend on the host timezone. A bare
    date is read as midnight UTC at the start of that date.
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


_FLAG_KEYS = {
    "name", "environment", "config_digest", "digest", "owner",
    "enabled_state", "safe_state", "default_state", "expires_at",
}
_SURFACE_KEYS = {
    "name", "flag_name", "environment", "config_digest", "digest",
    "evaluation_mode", "cache_ttl_seconds", "fallback_state",
}
_DRILL_KEYS = {
    "drill_id", "id", "flag_name", "environment", "config_digest",
    "digest", "completed_at", "propagation_seconds", "outcome",
    "observed_state", "verified_surfaces", "failed_surfaces",
}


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


def _read_flag(flag: object, evaluated: datetime | None,
               checks: _Checks, limits: FlagGateThresholds) -> dict:
    """Read the flag identity; missing pieces hold by name."""
    identity = {
        "name": None, "environment": None, "config_digest": None,
        "owner": None, "enabled_state": None, "safe_state": None,
        "default_state": None, "expires_at": None,
    }
    if flag is None:
        checks.hold(
            "flag_identity", "flag identity not supplied; holding")
        return identity
    if not isinstance(flag, Mapping):
        checks.hold(
            "flag_identity",
            "flag identity must be an object; holding")
        return identity
    unknown = sorted(set(flag) - _FLAG_KEYS)
    if unknown:
        checks.hold(
            "flag_identity",
            f"flag identity has unknown fields "
            f"{', '.join(unknown)}; holding instead of guessing "
            "what they mean")
    for field in ("name", "environment", "enabled_state",
                  "safe_state", "default_state"):
        identity[field] = _text(flag.get(field))
        if identity[field] is None:
            checks.hold(
                "flag_identity",
                f"flag {field} missing or not a non-empty string; "
                "holding")
    digest = flag.get("config_digest", flag.get("digest"))
    if _text(digest) is not None:
        identity["config_digest"] = _text(digest)
    elif digest is not None:
        checks.hold(
            "flag_identity",
            "flag config_digest must be a non-empty string; holding")
    elif limits.require_digest:
        checks.hold(
            "flag_identity",
            "flag config_digest not supplied; holding, because a "
            "flag name alone does not prove which configuration a "
            "drill flipped")
    identity["owner"] = _text(flag.get("owner"))
    if identity["owner"] is None and limits.require_owner:
        checks.hold(
            "flag_owner",
            "flag owner not supplied; holding, because an unowned "
            "flag is one nobody is paged for during an incident")
    elif identity["owner"] is not None:
        checks.ok("flag_owner", f"flag owner is {identity['owner']}")
    if identity["enabled_state"] is not None \
            and identity["enabled_state"] == identity["safe_state"]:
        checks.not_ready(
            "flag_states",
            f"flag enabled state and safe state are both "
            f"{identity['enabled_state']}; not ready, because the "
            "kill switch switches nothing")
    elif identity["enabled_state"] is not None \
            and identity["safe_state"] is not None:
        checks.ok(
            "flag_states",
            f"flag moves from {identity['enabled_state']} to the "
            f"safe state {identity['safe_state']}")
    if identity["default_state"] is not None \
            and identity["safe_state"] is not None:
        if identity["default_state"] != identity["safe_state"]:
            checks.not_ready(
                "flag_default",
                f"flag default state is "
                f"{identity['default_state']}, not the safe state "
                f"{identity['safe_state']}; not ready, because a "
                "flag service outage would serve the non-safe "
                "state")
        else:
            checks.ok(
                "flag_default",
                "flag default state is the safe state")
    raw_expiry = flag.get("expires_at")
    if raw_expiry is None:
        if limits.require_expiry:
            checks.hold(
                "flag_expiry",
                "flag expires_at not supplied; holding, because a "
                "flag with no expiry date is how stale flags "
                "outlive the deployment they guarded")
    else:
        expiry = _parse_time(raw_expiry)
        if expiry is None:
            checks.hold(
                "flag_expiry",
                "flag expires_at is not an ISO 8601 timestamp; "
                "holding")
        else:
            identity["expires_at"] = expiry.isoformat()
            if evaluated is None:
                checks.hold(
                    "flag_expiry",
                    "evaluated_at missing or not an ISO 8601 "
                    "timestamp; holding, because flag expiry cannot "
                    "be judged without a stated evaluation time")
            elif expiry <= evaluated:
                checks.not_ready(
                    "flag_expiry",
                    f"flag expired at {identity['expires_at']}, at "
                    "or before the evaluation time; not ready, "
                    "because a stale flag sweep may remove the "
                    "kill switch")
            else:
                checks.ok(
                    "flag_expiry",
                    f"flag expires at {identity['expires_at']}, "
                    "after the evaluation time")
    if limits.required_environment is not None \
            and identity["environment"] is not None:
        if identity["environment"] != limits.required_environment:
            checks.hold(
                "flag_environment",
                f"flag environment is {identity['environment']}, "
                f"not the required "
                f"{limits.required_environment}; holding until "
                "the flag in the required environment is supplied")
        else:
            checks.ok(
                "flag_environment",
                f"flag is in {identity['environment']}")
    return identity


def _check_surfaces(surfaces: object, flag: dict, checks: _Checks,
                    limits: FlagGateThresholds) -> dict:
    summary = {"n_surfaces": 0, "surface_names": []}
    if surfaces is None:
        checks.hold(
            "surfaces",
            "flag surfaces not supplied; holding, because a kill "
            "switch with no declared readers may reach nothing")
        return summary
    if isinstance(surfaces, (str, Mapping)) \
            or not isinstance(surfaces, Sequence):
        checks.hold(
            "surfaces", "surfaces must be a list of records; holding")
        return summary
    summary["n_surfaces"] = len(surfaces)
    if len(surfaces) == 0:
        checks.hold(
            "surfaces",
            "surface list is empty; holding, because a kill switch "
            "with no declared readers may reach nothing")
        return summary
    names = []
    budget = float(limits.max_propagation_seconds)
    for index, surface in enumerate(surfaces):
        label = f"surface {index + 1}"
        if not isinstance(surface, Mapping):
            checks.hold(
                "surfaces",
                f"{label}: record must be an object; holding")
            continue
        name = _text(surface.get("name"))
        if name is not None:
            label = f"surface {name}"
            names.append(name)
        else:
            checks.hold(
                "surfaces", f"{label}: name missing; holding")
        unknown = sorted(set(surface) - _SURFACE_KEYS)
        if unknown:
            checks.hold(
                "surfaces",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        flag_name = _text(surface.get("flag_name"))
        if flag_name is None:
            checks.hold(
                "surfaces",
                f"{label}: flag_name missing; holding, because "
                "the surface may read a different flag")
        elif flag["name"] is not None and flag_name != flag["name"]:
            checks.not_ready(
                "surfaces",
                f"{label}: reads flag {flag_name}, not "
                f"{flag['name']}; not ready, because flipping "
                "this flag cannot reach it")
        environment = _text(surface.get("environment"))
        if environment is None:
            checks.hold(
                "surfaces",
                f"{label}: environment missing; holding, because "
                "the surface may read the flag in another "
                "environment")
        elif flag["environment"] is not None \
                and environment != flag["environment"]:
            checks.not_ready(
                "surfaces",
                f"{label}: reads the flag in {environment}, not "
                f"{flag['environment']}; not ready, because the "
                "same flag name in another environment is a "
                "different switch")
        digest = surface.get("config_digest", surface.get("digest"))
        if _text(digest) is not None:
            if flag["config_digest"] is not None \
                    and _text(digest) != flag["config_digest"]:
                checks.not_ready(
                    "surfaces",
                    f"{label}: config_digest disagrees with the "
                    "flag config_digest; not ready, because the "
                    "surface reads a different configuration than "
                    "the one being judged")
        elif digest is not None:
            checks.hold(
                "surfaces",
                f"{label}: config_digest must be a non-empty "
                "string; holding")
        elif limits.require_digest:
            checks.hold(
                "surfaces",
                f"{label}: config_digest not supplied; holding, "
                "because the surface may read a stale copy of the "
                "configuration")
        mode = surface.get("evaluation_mode")
        ttl = surface.get("cache_ttl_seconds")
        if mode == "dynamic":
            checks.ok(
                "surfaces",
                f"{label}: evaluates the flag dynamically")
        elif mode == "cached":
            if not _is_number(ttl) or float(ttl) <= 0:
                checks.hold(
                    "surfaces",
                    f"{label}: cached evaluation needs a positive "
                    "cache_ttl_seconds; holding, because the cache "
                    "lifetime is the fastest a flip can arrive")
            elif float(ttl) > budget:
                checks.not_ready(
                    "surfaces",
                    f"{label}: cache_ttl_seconds {float(ttl):g} "
                    f"exceeds the propagation budget {budget:g}s; "
                    "not ready, because a flip cannot arrive "
                    "inside the budget while the cache holds the "
                    "old value")
            else:
                checks.ok(
                    "surfaces",
                    f"{label}: cached evaluation with a "
                    f"{float(ttl):g}s cache inside the "
                    "propagation budget")
        elif mode == "startup_only":
            checks.not_ready(
                "surfaces",
                f"{label}: reads the flag only at startup; not "
                "ready, because flipping the flag cannot reach it "
                "without a restart")
        elif mode is None:
            checks.hold(
                "surfaces",
                f"{label}: evaluation_mode not declared; holding, "
                "because a startup-only reader looks exactly like "
                "a dynamic one until the incident")
        else:
            checks.hold(
                "surfaces",
                f"{label}: evaluation_mode {mode!r} is not "
                "dynamic, cached, or startup_only; holding")
        fallback = _text(surface.get("fallback_state"))
        if fallback is None:
            checks.hold(
                "surfaces",
                f"{label}: fallback_state missing; holding, "
                "because the state served when the flag service "
                "is unreachable is part of the kill switch")
        elif flag["safe_state"] is not None \
                and fallback != flag["safe_state"]:
            checks.not_ready(
                "surfaces",
                f"{label}: fallback state is {fallback}, not the "
                f"safe state {flag['safe_state']}; not ready, "
                "because a flag service outage would serve the "
                "non-safe state")
    duplicates = sorted({name for name in names
                         if names.count(name) > 1})
    if duplicates:
        checks.hold(
            "surfaces",
            f"duplicate surface names {', '.join(duplicates)}; "
            "holding, because two records for one surface is how "
            "the worse reader gets dropped")
    for required in limits.required_surfaces:
        if required not in names:
            checks.hold(
                "surfaces",
                f"required surface {required} not declared; "
                "holding, because the declared readers may be the "
                "harmless ones")
    summary["surface_names"] = names
    return summary


def _name_list(value: object) -> list | None:
    """A list of non-empty names, or None when unusable."""
    if isinstance(value, (str, Mapping)) \
            or not isinstance(value, Sequence):
        return None
    names = []
    for entry in value:
        name = _text(entry)
        if name is None:
            return None
        names.append(name)
    return names


def _read_drills(drills: object, flag: dict,
                 checks: _Checks) -> list[dict]:
    """Normalise drill records and mark the pinned ones."""
    rows = []
    if drills is None:
        checks.hold(
            "drills",
            "no kill switch drills supplied; holding, because a "
            "declared flag with no drill is a plan, not evidence")
        return rows
    if isinstance(drills, (str, Mapping)) \
            or not isinstance(drills, Sequence):
        checks.hold(
            "drills", "drills must be a list of records; holding")
        return rows
    if len(drills) == 0:
        checks.hold(
            "drills",
            "drill ledger is empty; holding, because a declared "
            "flag with no drill is a plan, not evidence")
        return rows
    ids = []
    for index, record in enumerate(drills):
        row = {
            "drill_id": f"drill-{index + 1}",
            "pinned": False,
            "outcome": None,
            "completed_at": None,
            "propagation_seconds": None,
            "environment": None,
            "observed_state": None,
            "verified_surfaces": None,
            "failed_surfaces": None,
        }
        rows.append(row)
        if not isinstance(record, Mapping):
            checks.hold(
                "drills",
                f"{row['drill_id']}: record must be an object; "
                "holding")
            continue
        raw_id = record.get("drill_id", record.get("id"))
        if _text(raw_id) is not None:
            row["drill_id"] = _text(raw_id)
            ids.append(row["drill_id"])
        elif raw_id is not None:
            checks.hold(
                "drills",
                f"{row['drill_id']}: drill_id must be a non-empty "
                "string; holding")
        label = row["drill_id"]
        unknown = sorted(set(record) - _DRILL_KEYS)
        if unknown:
            checks.hold(
                "drills",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        flag_name = _text(record.get("flag_name"))
        environment = _text(record.get("environment"))
        row["environment"] = environment
        if flag_name is None or environment is None:
            checks.hold(
                "drills",
                f"{label}: flag_name and environment are required "
                "to pin the drill; holding")
        elif flag["name"] is not None \
                and flag["environment"] is not None:
            row["pinned"] = (
                flag_name == flag["name"]
                and environment == flag["environment"])
        digest = record.get("config_digest", record.get("digest"))
        if digest is not None:
            if _text(digest) is None:
                checks.hold(
                    "drills",
                    f"{label}: config_digest must be a non-empty "
                    "string; holding")
            elif row["pinned"] and flag["config_digest"] is not None \
                    and _text(digest) != flag["config_digest"]:
                checks.not_ready(
                    "drills",
                    f"{label}: config_digest disagrees with the "
                    "flag config_digest; not ready, because the "
                    "drill flipped a different configuration than "
                    "the one being judged")
        outcome = record.get("outcome")
        if outcome in ("success", "failure", "partial"):
            row["outcome"] = outcome
        elif row["pinned"]:
            checks.hold(
                "drills",
                f"{label}: outcome must be success, failure, or "
                "partial on a pinned drill; holding")
        completed = _parse_time(record.get("completed_at"))
        if completed is not None:
            row["completed_at"] = completed
        elif row["pinned"]:
            checks.hold(
                "drills",
                f"{label}: completed_at missing or not an ISO 8601 "
                "timestamp on a pinned drill; holding")
        propagation = record.get("propagation_seconds")
        if _is_number(propagation) and float(propagation) > 0:
            row["propagation_seconds"] = float(propagation)
        elif propagation is not None and row["pinned"]:
            checks.hold(
                "drills",
                f"{label}: propagation_seconds must be a positive "
                "number; holding")
        row["observed_state"] = _text(record.get("observed_state"))
        if record.get("observed_state") is not None \
                and row["observed_state"] is None and row["pinned"]:
            checks.hold(
                "drills",
                f"{label}: observed_state must be a non-empty "
                "string; holding")
        for field in ("verified_surfaces", "failed_surfaces"):
            raw = record.get(field)
            if raw is None:
                continue
            names = _name_list(raw)
            if names is None:
                if row["pinned"]:
                    checks.hold(
                        "drills",
                        f"{label}: {field} must be a list of "
                        "surface names; holding")
            else:
                row[field] = names
        if row["pinned"] and row["outcome"] == "success" \
                and row["failed_surfaces"]:
            checks.not_ready(
                "drills",
                f"{label}: reports success but lists failed "
                f"surfaces {', '.join(row['failed_surfaces'])}; "
                "not ready, because the record contradicts "
                "itself in the dangerous direction")
    duplicates = sorted({entry for entry in ids
                         if ids.count(entry) > 1})
    if duplicates:
        checks.hold(
            "drills",
            f"duplicate drill ids {', '.join(duplicates)}; "
            "holding, because two records for one drill is how a "
            "failure gets dropped from the ledger")
    return rows


def _check_latest_success(row: dict, flag: dict, surface_names: list,
                          checks: _Checks) -> dict:
    summary = {"verified_surfaces": None}
    label = row["drill_id"]
    if row["observed_state"] is None:
        checks.hold(
            "observed_state",
            f"{label}: no observed_state recorded on the latest "
            "successful drill; holding, because a flip that was "
            "never observed may not have landed")
    elif flag["safe_state"] is not None \
            and row["observed_state"] != flag["safe_state"]:
        checks.not_ready(
            "observed_state",
            f"{label}: observed state after the flip is "
            f"{row['observed_state']}, not the safe state "
            f"{flag['safe_state']}; not ready, because the drill "
            "reports success while serving the non-safe state")
    else:
        checks.ok(
            "observed_state",
            f"{label}: observed the safe state after the flip")
    verified = row["verified_surfaces"]
    if verified is None:
        checks.hold(
            "drill_coverage",
            f"{label}: no verified_surfaces recorded on the "
            "latest successful drill; holding, because a flip "
            "verified nowhere says nothing about the surfaces "
            "that read the flag")
        return summary
    summary["verified_surfaces"] = list(verified)
    duplicates = sorted({name for name in verified
                         if verified.count(name) > 1})
    if duplicates:
        checks.hold(
            "drill_coverage",
            f"{label}: duplicate verified surface names "
            f"{', '.join(duplicates)}; holding")
    unknown = sorted(set(verified) - set(surface_names))
    if unknown and surface_names:
        checks.hold(
            "drill_coverage",
            f"{label}: verified surfaces "
            f"{', '.join(unknown)} are not declared surfaces; "
            "holding, because the drill may have checked a "
            "different deployment")
    missing = [name for name in surface_names
               if name not in verified]
    if missing:
        checks.hold(
            "drill_coverage",
            f"{label}: latest successful drill did not verify "
            f"surfaces {', '.join(missing)}; holding until a "
            "drill covers every declared reader")
    elif surface_names and not duplicates and not unknown:
        checks.ok(
            "drill_coverage",
            f"{label}: verified all {len(surface_names)} "
            "declared surfaces")
    return summary


def evaluate_flag_readiness(
    flag: Mapping | None = None,
    surfaces: Sequence[Mapping] | None = None,
    drills: Sequence[Mapping] | None = None,
    evaluated_at: str | None = None,
    thresholds: FlagGateThresholds | Mapping | None = None,
) -> dict:
    """Judge whether a feature flag kill switch can be pulled.

    ``flag`` is an identity mapping with ``name``, ``environment``,
    ``config_digest``, ``owner``, ``enabled_state``, ``safe_state``,
    ``default_state``, and ``expires_at``. ``surfaces`` lists every
    reader of the flag, each with ``name``, ``flag_name``,
    ``environment``, ``config_digest``, ``evaluation_mode``
    (dynamic, cached, or startup_only), ``cache_ttl_seconds`` for
    cached readers, and ``fallback_state``. ``drills`` is the flip
    ledger: records with ``drill_id``, ``flag_name``,
    ``environment``, ``config_digest``, ``completed_at``,
    ``propagation_seconds``, ``outcome`` (success, failure, or
    partial), ``observed_state``, ``verified_surfaces``, and
    ``failed_surfaces``. ``evaluated_at`` is the ISO 8601 time
    drill age and flag expiry are judged at; it is an input, not
    the wall clock, so the same ledger always gives the same
    verdict. ``thresholds`` is a ``FlagGateThresholds`` or a
    mapping of overrides.

    Returns a report with ``verdict`` (``ready``, ``hold``, or
    ``not_ready``), per check rows, a drill ``summary``, the
    non-passing ``reasons``, and the effective ``thresholds``.
    Missing or thin evidence holds; a measured violation is not
    ready even when other evidence is missing.
    """
    if thresholds is None:
        limits = FlagGateThresholds()
    elif isinstance(thresholds, FlagGateThresholds):
        limits = thresholds
    else:
        limits = FlagGateThresholds.from_dict(thresholds)

    evaluated = _parse_time(evaluated_at)
    checks = _Checks()
    flag_id = _read_flag(flag, evaluated, checks, limits)
    surface_summary = _check_surfaces(surfaces, flag_id, checks, limits)
    surface_names = surface_summary.pop("surface_names")

    rows = _read_drills(drills, flag_id, checks)
    pinned = [row for row in rows if row["pinned"]]
    summary = {
        "n_drills": len(rows),
        "n_pinned_drills": len(pinned),
        "pinned_successes": None,
        "success_rate": None,
        "success_rate_ci_low": None,
        "success_rate_ci_high": None,
        "slowest_success_seconds": None,
        "latest_pinned_drill": None,
        "latest_completed_at": None,
        "latest_age_days": None,
        "verified_surfaces": None,
        **surface_summary,
    }
    if rows and not pinned:
        checks.hold(
            "drills",
            f"{len(rows)} drill(s) supplied but none pinned to "
            f"flag {flag_id['name']} in "
            f"{flag_id['environment']}; holding, because a flip "
            "of another flag or environment does not vouch for "
            "this one")
    if pinned:
        judged = [row for row in pinned if row["outcome"] is not None]
        successes = [row for row in judged
                     if row["outcome"] == "success"]
        summary["pinned_successes"] = len(successes)
        if len(pinned) < limits.min_drills:
            checks.hold(
                "drill_count",
                f"{len(pinned)} pinned drill(s), below the "
                f"minimum {limits.min_drills}; holding instead "
                "of judging a kill switch on a thin ledger")
        if judged:
            low, high = _wilson_interval(
                len(successes), len(judged), float(limits.confidence))
            summary["success_rate"] = len(successes) / len(judged)
            summary["success_rate_ci_low"] = low
            summary["success_rate_ci_high"] = high
            floor = float(limits.min_success_rate)
            if low >= floor:
                checks.ok(
                    "drill_success_rate",
                    f"pinned drills {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} clears the floor {floor:g} on "
                    "the whole interval")
            elif high < floor:
                checks.not_ready(
                    "drill_success_rate",
                    f"pinned drills {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} sits below the floor {floor:g} "
                    "on the whole interval; not ready")
            else:
                checks.hold(
                    "drill_success_rate",
                    f"pinned drills {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} straddles the floor {floor:g}; "
                    "holding for more drills instead of reading a "
                    "small clean ledger as proof")
        dated = [row for row in pinned
                 if row["completed_at"] is not None]
        latest = max(dated, key=lambda row: row["completed_at"],
                     default=None)
        if latest is not None:
            summary["latest_pinned_drill"] = latest["drill_id"]
            summary["latest_completed_at"] = \
                latest["completed_at"].isoformat()
            if latest["outcome"] in ("failure", "partial"):
                checks.not_ready(
                    "latest_drill",
                    f"latest pinned drill {latest['drill_id']} "
                    f"ended in {latest['outcome']}; not ready, "
                    "because the most recent evidence is the state "
                    "of the kill switch now, whatever older drills "
                    "did")
            elif latest["outcome"] == "success":
                checks.ok(
                    "latest_drill",
                    f"latest pinned drill {latest['drill_id']} "
                    "succeeded")
            if evaluated is None:
                checks.hold(
                    "drill_recency",
                    "evaluated_at missing or not an ISO 8601 "
                    "timestamp; holding, because drill age cannot "
                    "be judged without a stated evaluation time")
            else:
                age_days = (evaluated - latest["completed_at"]) \
                    .total_seconds() / 86400.0
                summary["latest_age_days"] = age_days
                if age_days < 0:
                    checks.hold(
                        "drill_recency",
                        f"latest pinned drill "
                        f"{latest['drill_id']} is dated after the "
                        "evaluation time; holding, because the "
                        "ledger clock and the evaluation clock "
                        "disagree")
                elif age_days > float(limits.max_drill_age_days):
                    checks.hold(
                        "drill_recency",
                        f"latest pinned drill "
                        f"{latest['drill_id']} is {age_days:.3g} "
                        "days old, past the maximum "
                        f"{float(limits.max_drill_age_days):g}; "
                        "holding until the switch is flipped again")
                else:
                    checks.ok(
                        "drill_recency",
                        f"latest pinned drill "
                        f"{latest['drill_id']} is {age_days:.3g} "
                        "days old, inside the maximum")
            if limits.required_environment is not None:
                if latest["environment"] \
                        != limits.required_environment:
                    checks.hold(
                        "drill_environment",
                        f"latest pinned drill ran in "
                        f"{latest['environment']}, not the "
                        f"required {limits.required_environment}; "
                        "holding until the switch is drilled where "
                        "it will be pulled")
                else:
                    checks.ok(
                        "drill_environment",
                        f"latest pinned drill ran in "
                        f"{latest['environment']}")
        successful_dated = [row for row in successes
                            if row["completed_at"] is not None]
        latest_success = max(
            successful_dated, key=lambda row: row["completed_at"],
            default=None)
        durations = [row["propagation_seconds"] for row in successes
                     if row["propagation_seconds"] is not None]
        if successes and len(durations) < len(successes):
            checks.hold(
                "propagation_time",
                "a successful pinned drill records no "
                "propagation_seconds; holding, because the slowest "
                "flip cannot be read from a partial ledger")
        if durations:
            slowest = max(durations)
            summary["slowest_success_seconds"] = slowest
            budget = float(limits.max_propagation_seconds)
            if slowest > budget:
                checks.not_ready(
                    "propagation_time",
                    f"slowest successful pinned flip took "
                    f"{slowest:g}s, over the budget {budget:g}s; "
                    "not ready, because an incident pays the slow "
                    "flip, not the fastest one in the ledger")
            else:
                checks.ok(
                    "propagation_time",
                    f"slowest successful pinned flip took "
                    f"{slowest:g}s, inside the budget {budget:g}s")
        if latest_success is not None:
            summary.update(_check_latest_success(
                latest_success, flag_id, surface_names, checks))
        elif judged:
            checks.hold(
                "observed_state",
                "no successful pinned drill to read the observed "
                "state from; holding")

    if any(row["status"] == "not_ready" for row in checks.rows):
        verdict = "not_ready"
    elif any(row["status"] == "hold" for row in checks.rows):
        verdict = "hold"
    else:
        verdict = "ready"
    return {
        "verdict": verdict,
        "flag": flag_id,
        "checks": checks.rows,
        "summary": summary,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "ok"],
        "thresholds": limits.to_dict(),
    }


def format_flag_readiness(report: Mapping) -> str:
    """One verdict line plus one line per check."""
    lines = [f"Flag readiness verdict: {report['verdict']}"]
    summary = report.get("summary", {})
    if summary.get("n_pinned_drills"):
        lines.append(
            f"  pinned drills: {summary['n_pinned_drills']} of "
            f"{summary['n_drills']} supplied")
    for row in report.get("checks", []):
        lines.append(f"  [{row['status']}] {row['reason']}")
    return "\n".join(lines)
