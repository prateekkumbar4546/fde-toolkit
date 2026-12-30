"""SLO burn rate and error budget gate: within budget, hold, or alert.

The canary decision compares a candidate against a baseline, and the
inference budget gate prices a candidate against absolute budgets.
Neither watches the service level objective once a deployment is
live. This module answers the production question: at the error
rate measured over each recent window, how fast is the error budget
burning, and is that fast enough to act on now?

Burn rate is the observed bad event rate divided by the bad event
rate the SLO allows. A burn rate of 1 spends the budget exactly as
fast as the SLO window allows. A burn rate of 14.4 spends a 30 day
budget in about two days if it continues, which is why the default
fast burn threshold sits there; the slow burn default of 3 spends
the same budget in about ten days. Both defaults are starting
points in the shape of common multiwindow alerting practice, not
standards: set them with the service owner.

Each window is judged by a Wilson confidence interval on its bad
event rate, scaled into burn rate units, not by the point estimate.
The whole interval at or above the fast threshold is a fast burn
alert, the whole interval at or above the slow threshold is a slow
burn alert, and the whole interval below the slow threshold is
within budget. An interval straddling the slow threshold holds: the
window cannot yet tell a slow burn from noise, and paging on that
guess is how alert fatigue starts. The same rule means a point
estimate above the fast threshold can still hold when the window
is small; raise the traffic or wait for a longer window instead of
lowering the bar after seeing the number.

The decision fails closed to hold. No windows, a missing required
window, duplicate window names, unknown fields, inconsistent counts
(bad above total, good plus bad not equal to total), a non-positive
window length, or a window below the minimum event count all hold
with an explicit reason. A measured alert still alerts when other
windows hold, because a confirmed fast burn should not wait for a
broken short window to be fixed; the reasons list names every hold
next to the alert.

When the caller supplies the fraction of the error budget remaining
in the current SLO window, the gate also checks it against a floor
(default zero, so an exhausted budget alerts) and projects, per
window, how many hours the remaining budget lasts if that window
burn rate continues. The projection is arithmetic on the supplied
numbers, not a forecast: it assumes the burn rate and the traffic
mix stay put, which they rarely do.

Windows usually overlap (the last hour sits inside the last six
hours), so the per window budget consumption figures must not be
summed. This module does not fetch metrics, define what counts as
a bad event, or page anyone. A within budget verdict proves only
that the supplied windows stayed below the supplied thresholds at
the stated confidence; it says nothing about whether the SLO, the
bad event definition, or the windows are the right ones. Repeatedly
re-checking as events accumulate makes the stated confidence
optimistic, the same peeking caveat as the other interval gates.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Mapping, Sequence


@dataclass(frozen=True)
class SloBurnThresholds:
    """Thresholds for ``evaluate_slo_burn``. Defaults are starting points.

    ``slo_target`` is the good event fraction the objective requires
    (0.999 allows a 0.001 bad event rate). ``slo_window_hours`` is
    the objective window the budget spans, used only for consumption
    and exhaustion arithmetic. ``fast_burn_rate`` and
    ``slow_burn_rate`` are burn rate multiples, judged on the whole
    confidence interval. ``min_events`` is the smallest window a
    verdict may rest on. ``confidence`` is the Wilson interval
    level. ``required_window_names`` names windows that must be
    present, so a missing short window cannot quietly leave only a
    calm long window. ``min_budget_remaining_fraction`` is the
    floor for the supplied remaining budget fraction; at or below
    it the gate alerts.
    """

    slo_target: float = 0.999
    slo_window_hours: float = 720.0
    fast_burn_rate: float = 14.4
    slow_burn_rate: float = 3.0
    min_events: int = 1000
    confidence: float = 0.95
    required_window_names: tuple = ()
    min_budget_remaining_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not _is_number(self.slo_target) \
                or not 0.0 < float(self.slo_target) < 1.0:
            raise ValueError("slo_target must be between 0 and 1, "
                             "exclusive")
        if not _is_number(self.slo_window_hours) \
                or float(self.slo_window_hours) <= 0:
            raise ValueError("slo_window_hours must be a positive number")
        for name in ("fast_burn_rate", "slow_burn_rate"):
            value = getattr(self, name)
            if not _is_number(value) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive number")
        if float(self.fast_burn_rate) < float(self.slow_burn_rate):
            raise ValueError(
                "fast_burn_rate must be at least slow_burn_rate")
        if not isinstance(self.min_events, int) \
                or isinstance(self.min_events, bool) \
                or self.min_events < 0:
            raise ValueError("min_events must be a non-negative integer")
        if not _is_number(self.confidence) \
                or not 0.0 < float(self.confidence) < 1.0:
            raise ValueError("confidence must be between 0 and 1, "
                             "exclusive")
        names = self.required_window_names
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError(
                "required_window_names must be a list of names")
        cleaned = []
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "required_window_names must be non-empty strings")
            cleaned.append(name.strip())
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("required_window_names must not repeat")
        object.__setattr__(self, "required_window_names", tuple(cleaned))
        floor = self.min_budget_remaining_fraction
        if not _is_number(floor) or not 0.0 <= float(floor) <= 1.0:
            raise ValueError(
                "min_budget_remaining_fraction must be between 0 and 1")

    @classmethod
    def from_dict(cls, data: Mapping) -> "SloBurnThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown SLO burn thresholds: {', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_window_names"] = list(self.required_window_names)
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


def _wilson_interval(bad: int, total: int, confidence: float):
    """Wilson score interval for a binomial proportion."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = bad / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


_WINDOW_KEYS = {
    "name", "window_hours", "hours", "total_events", "total",
    "bad_events", "bad", "good_events", "good",
}


def _window_row(index: int, window: object, limits: SloBurnThresholds,
                remaining: float | None, duplicate: bool) -> dict:
    """Judge one window. Every field is always reported."""
    allowed_rate = 1.0 - float(limits.slo_target)
    row = {
        "name": f"window-{index + 1}",
        "status": "hold",
        "window_hours": None,
        "total_events": None,
        "bad_events": None,
        "good_events": None,
        "bad_event_rate": None,
        "burn_rate": None,
        "burn_rate_ci_low": None,
        "burn_rate_ci_high": None,
        "budget_fraction_consumed": None,
        "hours_to_exhaust_remaining": None,
        "reason": "",
    }
    if not isinstance(window, Mapping):
        row["reason"] = (f"{row['name']}: window must be an object "
                         "with counts; holding")
        return row
    name = window.get("name")
    if isinstance(name, str) and name.strip():
        row["name"] = name.strip()
    elif name is not None:
        row["reason"] = (f"{row['name']}: name must be a non-empty "
                         "string; holding")
        return row
    unknown = sorted(set(window) - _WINDOW_KEYS)
    if unknown:
        row["reason"] = (f"{row['name']}: unknown fields "
                         f"{', '.join(unknown)}; holding instead of "
                         "guessing what they mean")
        return row
    if duplicate:
        row["reason"] = (f"{row['name']}: duplicate window name; "
                         "holding, because two records for one window "
                         "is how a worse window gets dropped")
        return row
    hours = window.get("window_hours", window.get("hours"))
    if not _is_number(hours) or float(hours) <= 0:
        row["reason"] = (f"{row['name']}: window_hours missing or "
                         "not positive; holding")
        return row
    row["window_hours"] = float(hours)
    total = _count(window.get("total_events", window.get("total")))
    bad = _count(window.get("bad_events", window.get("bad")))
    good = _count(window.get("good_events", window.get("good")))
    if total is None and bad is not None and good is not None:
        total = bad + good
    if bad is None and total is not None and good is not None:
        bad = total - good if good <= total else None
    if good is None and total is not None and bad is not None \
            and bad <= total:
        good = total - bad
    row["total_events"] = total
    row["bad_events"] = bad
    row["good_events"] = good
    if (total is not None and bad is not None and bad > total) \
            or (total is not None and good is not None
                and good > total):
        row["reason"] = (f"{row['name']}: counts disagree (bad {bad} "
                         f"and good {good} against total {total}); "
                         "holding")
        return row
    if total is None or bad is None or good is None:
        row["reason"] = (f"{row['name']}: total, bad, and good event "
                         "counts must be whole numbers, at least two "
                         "of the three supplied; holding")
        return row
    if bad > total or good > total or bad + good != total:
        row["reason"] = (f"{row['name']}: counts disagree (bad {bad} "
                         f"plus good {good} is not total {total}); "
                         "holding")
        return row
    if total == 0:
        row["reason"] = (f"{row['name']}: no events in the window; "
                         "holding instead of reading silence as health")
        return row
    rate = bad / total
    low, high = _wilson_interval(bad, total, float(limits.confidence))
    row["bad_event_rate"] = rate
    row["burn_rate"] = rate / allowed_rate
    row["burn_rate_ci_low"] = low / allowed_rate
    row["burn_rate_ci_high"] = high / allowed_rate
    row["budget_fraction_consumed"] = (
        row["burn_rate"] * row["window_hours"]
        / float(limits.slo_window_hours))
    if remaining is not None and row["burn_rate"] > 0:
        row["hours_to_exhaust_remaining"] = (
            remaining * float(limits.slo_window_hours)
            / row["burn_rate"])
    if total < limits.min_events:
        row["reason"] = (f"{row['name']}: {total} events, below the "
                         f"minimum {limits.min_events}; holding "
                         "instead of judging burn on a small window")
        return row
    burn_low = row["burn_rate_ci_low"]
    burn_high = row["burn_rate_ci_high"]
    if burn_low >= float(limits.fast_burn_rate):
        row["status"] = "fast_burn"
        row["reason"] = (
            f"{row['name']}: burn rate {row['burn_rate']:.3g} "
            f"(interval {burn_low:.3g} to {burn_high:.3g}) is at or "
            f"above the fast burn threshold "
            f"{float(limits.fast_burn_rate):.3g} on the whole interval")
    elif burn_low >= float(limits.slow_burn_rate):
        row["status"] = "slow_burn"
        row["reason"] = (
            f"{row['name']}: burn rate {row['burn_rate']:.3g} "
            f"(interval {burn_low:.3g} to {burn_high:.3g}) is at or "
            f"above the slow burn threshold "
            f"{float(limits.slow_burn_rate):.3g} on the whole interval")
    elif burn_high < float(limits.slow_burn_rate):
        row["status"] = "ok"
        row["reason"] = (
            f"{row['name']}: burn rate {row['burn_rate']:.3g} "
            f"(interval {burn_low:.3g} to {burn_high:.3g}) stays "
            f"below the slow burn threshold "
            f"{float(limits.slow_burn_rate):.3g} on the whole interval")
    else:
        row["reason"] = (
            f"{row['name']}: burn rate {row['burn_rate']:.3g} "
            f"(interval {burn_low:.3g} to {burn_high:.3g}) straddles "
            f"the slow burn threshold "
            f"{float(limits.slow_burn_rate):.3g}; holding for more "
            "events instead of guessing")
    return row


def evaluate_slo_burn(
    windows: Sequence[Mapping] | None = None,
    thresholds: SloBurnThresholds | Mapping | None = None,
    budget_remaining_fraction: float | None = None,
) -> dict:
    """Judge error budget burn over recent windows.

    ``windows`` is a list of mappings, each with ``window_hours``,
    at least two of ``total_events``, ``bad_events``, and
    ``good_events``, and an optional ``name``. ``thresholds`` is a
    ``SloBurnThresholds`` or a mapping of overrides.
    ``budget_remaining_fraction`` is the fraction of the current
    SLO window error budget still remaining, when the caller knows
    it; it is checked against the floor and used for the exhaustion
    projection.

    Returns a report with ``verdict`` (``within_budget``, ``hold``,
    or ``alert``), per window rows, a ``budget`` section, the
    non-passing ``reasons``, and the effective ``thresholds``.
    Missing or undersized evidence fails closed to hold; an alert
    requires a burn interval entirely at or above a threshold on
    an adequate window, or a remaining budget at or below its
    floor.
    """
    if thresholds is None:
        limits = SloBurnThresholds()
    elif isinstance(thresholds, SloBurnThresholds):
        limits = thresholds
    else:
        limits = SloBurnThresholds.from_dict(thresholds)

    remaining = None
    budget_status = "not_supplied"
    budget_reason = ("budget remaining fraction not supplied; "
                     "burn windows judged without it")
    if budget_remaining_fraction is not None:
        if _is_number(budget_remaining_fraction) \
                and 0.0 <= float(budget_remaining_fraction) <= 1.0:
            remaining = float(budget_remaining_fraction)
            floor = float(limits.min_budget_remaining_fraction)
            if remaining <= floor:
                budget_status = "alert"
                budget_reason = (
                    f"error budget remaining fraction {remaining:.3g} "
                    f"is at or below the floor {floor:.3g}")
            else:
                budget_status = "ok"
                budget_reason = (
                    f"error budget remaining fraction {remaining:.3g} "
                    f"is above the floor {floor:.3g}")
        else:
            budget_status = "hold"
            budget_reason = (
                "budget remaining fraction must be a number between "
                "0 and 1; holding")

    rows = []
    reasons = []
    if windows is None or isinstance(windows, (str, Mapping)) \
            or not isinstance(windows, Sequence) or len(windows) == 0:
        reasons.append("no burn windows supplied; holding instead of "
                       "reading missing metrics as health")
        windows = []
    names = []
    for window in windows:
        if isinstance(window, Mapping):
            name = window.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
    duplicates = {name for name in names if names.count(name) > 1}
    for index, window in enumerate(windows):
        name = window.get("name") if isinstance(window, Mapping) else None
        duplicate = isinstance(name, str) and name.strip() in duplicates
        rows.append(_window_row(index, window, limits, remaining,
                                duplicate))
    present = {row["name"] for row in rows}
    for required in limits.required_window_names:
        if required not in present:
            reasons.append(
                f"required window {required} missing; holding, "
                "because the windows that remain may be the calm ones")

    alert = budget_status == "alert" or any(
        row["status"] in ("fast_burn", "slow_burn") for row in rows)
    hold = bool(reasons) or budget_status == "hold" or any(
        row["status"] == "hold" for row in rows)
    verdict = "alert" if alert else "hold" if hold else "within_budget"
    reasons.extend(row["reason"] for row in rows
                   if row["status"] != "ok")
    if budget_status in ("alert", "hold"):
        reasons.append(budget_reason)

    judged = [row for row in rows if row["burn_rate"] is not None]
    worst = max(judged, key=lambda row: row["burn_rate"], default=None)
    return {
        "verdict": verdict,
        "windows": rows,
        "budget": {
            "status": budget_status,
            "remaining_fraction": remaining,
            "floor": float(limits.min_budget_remaining_fraction),
            "reason": budget_reason,
        },
        "summary": {
            "n_windows": len(rows),
            "worst_window": worst["name"] if worst else None,
            "max_burn_rate": worst["burn_rate"] if worst else None,
            "allowed_bad_event_rate": 1.0 - float(limits.slo_target),
        },
        "reasons": reasons,
        "thresholds": limits.to_dict(),
    }


def format_slo_burn(report: Mapping) -> str:
    """One verdict line plus one line per window and the budget."""
    lines = [f"SLO burn verdict: {report['verdict']}"]
    for row in report.get("windows", []):
        if row["burn_rate"] is None:
            lines.append(f"  [{row['status']}] {row['reason']}")
            continue
        lines.append(
            f"  [{row['status']}] {row['name']}: "
            f"{row['bad_events']}/{row['total_events']} bad events "
            f"over {row['window_hours']:g}h, burn rate "
            f"{row['burn_rate']:.3g} (interval "
            f"{row['burn_rate_ci_low']:.3g} to "
            f"{row['burn_rate_ci_high']:.3g}), budget fraction "
            f"consumed in window "
            f"{row['budget_fraction_consumed']:.3g}")
        if row["hours_to_exhaust_remaining"] is not None:
            lines.append(
                f"      remaining budget lasts about "
                f"{row['hours_to_exhaust_remaining']:.3g}h at this "
                "burn rate if it continues")
    budget = report.get("budget", {})
    lines.append(f"  [budget: {budget.get('status')}] "
                 f"{budget.get('reason')}")
    return "\n".join(lines)
