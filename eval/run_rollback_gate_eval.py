"""Seeded synthetic eval for the rollback readiness gate.

Builds rollback identities, state changes, and rehearsal ledgers
from synthetic templates with seeded jitter, then checks the verdict
for each scenario family: a clean pinned ledger reads ready,
measured violations (deleted target, in-place mutation,
uncompensated irreversible change, latest failed rehearsal, slowest
restore over budget, data loss, failed required smoke check) read
not ready, and missing, stale, unpinned, duplicated, or thin
evidence holds instead of reading as readiness. Two families pin
the interval rule: three clean rehearsals hold because the success
interval straddles the floor, and repeated failures read not ready
only once the whole interval sits below it. One family pins
precedence: a deleted target reads not ready even when smoke
evidence is also missing. One family pins a documented limit: a
candidate that declares no state changes reads ready, because the
gate judges the declared list and cannot see an undeclared schema
change.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real deployments or real restores.

Run: python3 eval/run_rollback_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.rollback_gate import (  # noqa: E402
    evaluate_rollback_readiness,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_rollback_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic ledger with jittered restore durations."""
    inputs = copy.deepcopy(synthetic_rollback_gate_inputs())
    for row in inputs["rehearsals"]:
        row["duration_seconds"] = rng.randint(420, 680)
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_ledger_ready(rng, i):
    return base_inputs(rng), "ready"


def family_deleted_target_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rollback_target"]["artifact_available"] = False
    return inputs, "not_ready"


def family_undeclared_availability_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["rollback_target"]["artifact_available"]
    return inputs, "hold"


def family_target_is_candidate_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rollback_target"] = {
        **inputs["candidate"], "artifact_available": True}
    return inputs, "not_ready"


def family_in_place_mutation_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["version"] = inputs["incumbent"]["version"]
    return inputs, "not_ready"


def family_target_digest_disagreement_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rollback_target"]["digest"] = f"synthetic-other-{i}"
    return inputs, "not_ready"


def family_irreversible_uncompensated_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["state_changes"][2]["compensation_verified"] = False
    return inputs, "not_ready"


def family_compensating_unverified_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["state_changes"][1]["compensation_verified"] = False
    return inputs, "hold"


def family_omitted_state_changes_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["state_changes"] = None
    return inputs, "hold"


def family_unpinned_ledger_holds(rng, i):
    inputs = base_inputs(rng)
    for row in inputs["rehearsals"]:
        row["from_version"] = "1.9.0"
        row["to_version"] = "1.3.0"
    return inputs, "hold"


def family_three_clean_rehearsals_hold(rng, i):
    # 3/3 succeeded, but the Wilson interval straddles the 0.5
    # floor: a small clean ledger is not proof yet.
    inputs = base_inputs(rng)
    inputs["rehearsals"] = inputs["rehearsals"][-3:]
    return inputs, "hold"


def family_latest_failure_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["outcome"] = "failure"
    return inputs, "not_ready"


def family_latest_partial_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["outcome"] = "partial"
    return inputs, "not_ready"


def family_repeated_failures_not_ready(rng, i):
    # Twelve pinned rehearsals, two successes including the latest:
    # the whole interval sits below the floor.
    inputs = base_inputs(rng)
    ledger = []
    for index in range(12):
        row = copy.deepcopy(inputs["rehearsals"][-1])
        row["rehearsal_id"] = f"syn-rehearsal-{index + 1}"
        row["completed_at"] = f"2026-12-{index + 16:02d}T09:00:00Z"
        row["duration_seconds"] = rng.randint(420, 680)
        row["outcome"] = "success" if index in (5, 11) else "failure"
        ledger.append(row)
    inputs["rehearsals"] = ledger
    return inputs, "not_ready"


def family_slowest_restore_over_budget_not_ready(rng, i):
    # Five fast restores and one slow one: the budget reads the
    # slowest successful restore, not the mean.
    inputs = base_inputs(rng)
    inputs["rehearsals"][0]["duration_seconds"] = rng.randint(
        1000, 1400)
    return inputs, "not_ready"


def family_stale_latest_rehearsal_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = "2027-02-15T09:00:00Z"
    return inputs, "hold"


def family_future_rehearsal_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
    return inputs, "hold"


def family_wrong_environment_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["environment"] = "laptop"
    return inputs, "hold"


def family_data_loss_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["data_loss_records"] = rng.randint(1, 50)
    return inputs, "not_ready"


def family_failed_required_smoke_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["smoke_checks"][0]["passed"] = False
    return inputs, "not_ready"


def family_missing_required_smoke_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["smoke_checks"] = [
        row for row in inputs["rehearsals"][-1]["smoke_checks"]
        if row["name"] != "health"]
    return inputs, "hold"


def family_duplicate_rehearsal_id_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][1]["rehearsal_id"] = \
        inputs["rehearsals"][0]["rehearsal_id"]
    return inputs, "hold"


def family_rehearsal_digest_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rehearsals"][-1]["to_digest"] = f"synthetic-other-{i}"
    return inputs, "not_ready"


def family_deleted_target_plus_missing_smoke_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["rollback_target"]["artifact_available"] = False
    del inputs["rehearsals"][-1]["smoke_checks"]
    return inputs, "not_ready"


def family_undeclared_state_change_ready(rng, i):
    # Documented limit: the candidate declares no state changes, so
    # the gate reads ready. An undeclared schema change is invisible
    # here; the declared list is only as complete as its author.
    inputs = base_inputs(rng)
    inputs["state_changes"] = []
    inputs["thresholds"]["required_state_changes"] = []
    return inputs, "ready"


FAMILIES = {
    "clean pinned ledger ready": family_clean_ledger_ready,
    "deleted rollback target not ready":
        family_deleted_target_not_ready,
    "undeclared target availability holds":
        family_undeclared_availability_holds,
    "target is the candidate not ready":
        family_target_is_candidate_not_ready,
    "in-place mutation not ready": family_in_place_mutation_not_ready,
    "target digest disagreement not ready":
        family_target_digest_disagreement_not_ready,
    "irreversible change uncompensated not ready":
        family_irreversible_uncompensated_not_ready,
    "compensating change unverified holds":
        family_compensating_unverified_holds,
    "omitted state changes hold": family_omitted_state_changes_hold,
    "unpinned rehearsal ledger holds": family_unpinned_ledger_holds,
    "three clean rehearsals hold on interval":
        family_three_clean_rehearsals_hold,
    "latest rehearsal failure not ready":
        family_latest_failure_not_ready,
    "latest rehearsal partial not ready":
        family_latest_partial_not_ready,
    "repeated failures not ready": family_repeated_failures_not_ready,
    "slowest restore over budget not ready":
        family_slowest_restore_over_budget_not_ready,
    "stale latest rehearsal holds":
        family_stale_latest_rehearsal_holds,
    "future dated rehearsal holds": family_future_rehearsal_holds,
    "wrong rehearsal environment holds":
        family_wrong_environment_holds,
    "data loss on restore not ready": family_data_loss_not_ready,
    "failed required smoke check not ready":
        family_failed_required_smoke_not_ready,
    "missing required smoke check holds":
        family_missing_required_smoke_holds,
    "duplicate rehearsal id holds":
        family_duplicate_rehearsal_id_holds,
    "rehearsal digest mismatch not ready":
        family_rehearsal_digest_mismatch_not_ready,
    "deleted target plus missing smoke still not ready":
        family_deleted_target_plus_missing_smoke_not_ready,
    "undeclared state change ready, documented limit":
        family_undeclared_state_change_ready,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"ready": 0, "hold": 0, "not_ready": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_rollback_readiness(**inputs)["verdict"]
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
        print(f"Rollback readiness eval (synthetic, seed "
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
              "rule, not real restores.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
