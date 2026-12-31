"""Seeded synthetic eval for the flag readiness gate.

Builds flag identities, surfaces, and drill ledgers from synthetic
templates with seeded jitter, then checks the verdict for each
scenario family: a clean pinned ledger reads ready, measured
violations (startup-only surface, cache longer than the
propagation budget, non-safe fallback or default, safe state equal
to the enabled state, expired flag, surface reading another flag
or environment, latest failed drill, slowest flip over budget,
observed enabled state after a flip, success with failed
surfaces) read not ready, and missing, stale, unpinned,
duplicated, or thin evidence holds instead of reading as
readiness. Two families pin the interval rule: three clean drills
hold because the success interval straddles the floor, and
repeated failures read not ready only once the whole interval
sits below it. One family pins precedence: a startup-only surface
reads not ready even when the owner is also missing. One family
pins a documented limit: a reader nobody declared reads ready,
because the gate judges the declared surface list and cannot see
an undeclared reader.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real flags or real incidents.

Run: python3 eval/run_flag_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.flag_gate import evaluate_flag_readiness  # noqa: E402
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_flag_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic ledger with jittered propagation times."""
    inputs = copy.deepcopy(synthetic_flag_gate_inputs())
    for row in inputs["drills"]:
        row["propagation_seconds"] = rng.randint(40, 180)
    inputs["surfaces"][1]["cache_ttl_seconds"] = rng.randint(15, 120)
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_ledger_ready(rng, i):
    return base_inputs(rng), "ready"


def family_startup_only_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["evaluation_mode"] = "startup_only"
    return inputs, "not_ready"


def family_long_cache_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][1]["cache_ttl_seconds"] = rng.randint(600, 3600)
    return inputs, "not_ready"


def family_cached_without_ttl_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["surfaces"][1]["cache_ttl_seconds"]
    return inputs, "hold"


def family_non_safe_fallback_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["fallback_state"] = "candidate"
    return inputs, "not_ready"


def family_non_safe_default_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["flag"]["default_state"] = "candidate"
    return inputs, "not_ready"


def family_safe_equals_enabled_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["flag"]["safe_state"] = "candidate"
    inputs["flag"]["default_state"] = "candidate"
    for surface in inputs["surfaces"]:
        surface["fallback_state"] = "candidate"
    for drill in inputs["drills"]:
        drill["observed_state"] = "candidate"
    return inputs, "not_ready"


def family_expired_flag_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["flag"]["expires_at"] = "2026-12-01T00:00:00Z"
    return inputs, "not_ready"


def family_missing_owner_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["flag"]["owner"]
    return inputs, "hold"


def family_missing_expiry_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["flag"]["expires_at"]
    return inputs, "hold"


def family_surface_other_flag_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["flag_name"] = f"other-flag-{i}"
    return inputs, "not_ready"


def family_surface_other_environment_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["environment"] = "staging"
    return inputs, "not_ready"


def family_surface_digest_disagreement_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["config_digest"] = f"synthetic-other-{i}"
    return inputs, "not_ready"


def family_omitted_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = None
    return inputs, "hold"


def family_unpinned_ledger_holds(rng, i):
    inputs = base_inputs(rng)
    for row in inputs["drills"]:
        row["environment"] = "staging"
    return inputs, "hold"


def family_three_clean_drills_hold(rng, i):
    # 3/3 succeeded, but the Wilson interval straddles the 0.5
    # floor: a small clean ledger is not proof yet.
    inputs = base_inputs(rng)
    inputs["drills"] = inputs["drills"][-3:]
    return inputs, "hold"


def family_latest_failure_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["outcome"] = "failure"
    return inputs, "not_ready"


def family_latest_partial_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["outcome"] = "partial"
    return inputs, "not_ready"


def family_repeated_failures_not_ready(rng, i):
    # Twelve pinned drills, two successes including the latest:
    # the whole interval sits below the floor.
    inputs = base_inputs(rng)
    ledger = []
    for index in range(12):
        row = copy.deepcopy(inputs["drills"][-1])
        row["drill_id"] = f"syn-drill-{index + 1}"
        row["completed_at"] = f"2026-12-{index + 16:02d}T09:00:00Z"
        row["propagation_seconds"] = rng.randint(40, 180)
        row["outcome"] = "success" if index in (5, 11) else "failure"
        ledger.append(row)
    inputs["drills"] = ledger
    return inputs, "not_ready"


def family_slowest_flip_over_budget_not_ready(rng, i):
    # Five fast flips and one slow one: the budget reads the
    # slowest successful flip, not the mean.
    inputs = base_inputs(rng)
    inputs["drills"][0]["propagation_seconds"] = rng.randint(600, 1200)
    return inputs, "not_ready"


def family_stale_latest_drill_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = "2027-02-15T09:00:00Z"
    return inputs, "hold"


def family_future_drill_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
    return inputs, "hold"


def family_observed_enabled_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["observed_state"] = "candidate"
    return inputs, "not_ready"


def family_unverified_surface_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["verified_surfaces"].remove("admin-console")
    return inputs, "hold"


def family_success_with_failed_surfaces_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["failed_surfaces"] = ["support-worker"]
    return inputs, "not_ready"


def family_duplicate_drill_id_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][1]["drill_id"] = inputs["drills"][0]["drill_id"]
    return inputs, "hold"


def family_drill_digest_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["drills"][-1]["config_digest"] = f"synthetic-other-{i}"
    return inputs, "not_ready"


def family_startup_only_plus_missing_owner_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["evaluation_mode"] = "startup_only"
    del inputs["flag"]["owner"]
    return inputs, "not_ready"


def family_undeclared_surface_ready(rng, i):
    # Documented limit: the declared surfaces are the only readers
    # the gate can judge. A reader nobody declared is invisible
    # here; the surface list is only as complete as its author.
    inputs = base_inputs(rng)
    inputs["surfaces"] = inputs["surfaces"][:2]
    for row in inputs["drills"]:
        row["verified_surfaces"] = ["support-api", "support-worker"]
    return inputs, "ready"


FAMILIES = {
    "clean pinned ledger ready": family_clean_ledger_ready,
    "startup-only surface not ready": family_startup_only_not_ready,
    "cache longer than budget not ready": family_long_cache_not_ready,
    "cached surface without ttl holds": family_cached_without_ttl_holds,
    "non-safe fallback not ready": family_non_safe_fallback_not_ready,
    "non-safe default not ready": family_non_safe_default_not_ready,
    "safe state equals enabled not ready":
        family_safe_equals_enabled_not_ready,
    "expired flag not ready": family_expired_flag_not_ready,
    "missing owner holds": family_missing_owner_holds,
    "missing expiry holds": family_missing_expiry_holds,
    "surface reads other flag not ready":
        family_surface_other_flag_not_ready,
    "surface reads other environment not ready":
        family_surface_other_environment_not_ready,
    "surface digest disagreement not ready":
        family_surface_digest_disagreement_not_ready,
    "omitted surfaces hold": family_omitted_surfaces_hold,
    "unpinned drill ledger holds": family_unpinned_ledger_holds,
    "three clean drills hold on interval":
        family_three_clean_drills_hold,
    "latest drill failure not ready": family_latest_failure_not_ready,
    "latest drill partial not ready": family_latest_partial_not_ready,
    "repeated failures not ready": family_repeated_failures_not_ready,
    "slowest flip over budget not ready":
        family_slowest_flip_over_budget_not_ready,
    "stale latest drill holds": family_stale_latest_drill_holds,
    "future dated drill holds": family_future_drill_holds,
    "observed enabled state not ready": family_observed_enabled_not_ready,
    "unverified surface holds": family_unverified_surface_holds,
    "success with failed surfaces not ready":
        family_success_with_failed_surfaces_not_ready,
    "duplicate drill id holds": family_duplicate_drill_id_holds,
    "drill digest mismatch not ready":
        family_drill_digest_mismatch_not_ready,
    "startup-only plus missing owner still not ready":
        family_startup_only_plus_missing_owner_not_ready,
    "undeclared surface ready, documented limit":
        family_undeclared_surface_ready,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"ready": 0, "hold": 0, "not_ready": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_flag_readiness(**inputs)["verdict"]
            verdicts[verdict] += 1
            if verdict == expected:
                correct += 1
        results[name] = {
            "correct": correct,
            "scenarios": scenarios,
            "verdicts": verdicts,
        }
    return {"seed": seed, "scenarios_per_family": scenarios,
            "families": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_eval()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Flag readiness eval (synthetic, seed "
              f"{report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per "
              "family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the decision "
              "rule, not real flags.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
