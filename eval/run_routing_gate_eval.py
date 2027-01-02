"""Seeded synthetic eval for the routing promotion gate.

Builds candidate and incumbent routing identities, serving
surfaces, and paired batch records from synthetic templates,
then checks the verdict for each scenario family: a clean
candidate promotes, clean near misses (a capacity factor just
past one with the declared capacity updated, sigmoid scoring,
a valid auxiliary loss coefficient, a bias update rate at its
ceiling, every group selected per token, an expert parallel
degree of one expert per device, a declared imbalance inside
the recompute tolerance) promote with no false positives,
measured violations (model or expert count mismatch, top k
selecting every expert, unnormalized router weights, groups
that do not divide the expert count, no load balancing, a
capacity factor below one or past its ceiling, declared
capacity, parameter, or payload numbers the arithmetic does
not support, a surface without scoring or top k support, an
expert parallel degree that does not divide the expert count,
resident bytes past device memory, a candidate already
resident, a rollback that is not the incumbent, assignment
counts that do not account for tokens times top k, an expert
past capacity, dropped assignments with no expert at
capacity, a high dropped fraction, dead experts, a hot expert
under a larger capacity factor, a declared dropped fraction
the records do not support, one slice collapsing, latency
regression, a record digest mismatch) reject, and missing,
stale, unpinned, duplicated, or thin evidence holds instead
of reading as promotion. One family pins precedence: no load
balancing rejects even when a declared number is also
missing. One family pins a documented limit: a small slice
nobody required promotes when its records clear the margins,
because the gate judges the recorded batches and cannot see
traffic that was never recorded. Whether the assignment
counts came from the declared router, whether every layer
routes like the aggregate, and whether the measured batches
cover production traffic are stated limits no family here can
measure: every template starts from the same synthetic
records, so agreement, declared arithmetic, and recomputed
routing measures are all that is judged.

All data here is synthetic. No model was served and no token
was routed, and verdict counts say something about the
decision rule, nothing about real routing quality.

Run: python3 eval/run_routing_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.routing_gate import (  # noqa: E402
    evaluate_routing_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_routing_gate_inputs,
)

SEED = 42
SCENARIOS = 20


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate; the seed fixes variation."""
    return copy.deepcopy(synthetic_routing_gate_inputs())


def _refresh_declared(inputs: dict) -> dict:
    """Reset declared routing numbers to the record values, so
    a family tests the fault it names and not the recompute
    check that a record edit would also trip."""
    summary = evaluate_routing_promotion(**inputs)["summary"]
    if "dropped_fraction" in summary:
        inputs["candidate"]["declared_dropped_fraction"] = \
            summary["dropped_fraction"]
        inputs["candidate"]["declared_load_imbalance_ratio"] = \
            summary["load_imbalance_ratio"]
        inputs["candidate"]["declared_normalized_entropy"] = \
            summary["normalized_entropy"]
        inputs["candidate"]["declared_dead_expert_fraction"] = \
            summary["dead_expert_fraction"]
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_promote(rng, i):
    return base_inputs(rng), "promote"


def family_capacity_just_above_one_promote(rng, i):
    inputs = base_inputs(rng)
    factor = 1.03 + 0.01 * i
    inputs["candidate"].update(
        capacity_factor=factor,
        declared_expert_capacity=math.ceil(
            factor * 2 * 4096 / 32))
    return inputs, "promote"


def family_sigmoid_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scoring_function"] = "sigmoid"
    return inputs, "promote"


def family_aux_loss_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        balancing_method="aux_loss",
        aux_loss_coefficient=0.001 + 0.001 * i)
    return inputs, "promote"


def family_bias_at_ceiling_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["bias_update_rate"] = 0.01 - 0.0001 * i
    return inputs, "promote"


def family_all_groups_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["groups_per_token"] = 8
    return inputs, "promote"


def family_one_expert_per_device_promote(rng, i):
    inputs = base_inputs(rng)
    for surface in inputs["surfaces"]:
        surface["expert_parallel_degree"] = 32
    return inputs, "promote"


def family_declared_within_tolerance_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_load_imbalance_ratio"] += \
        0.0005 * (i % 10)
    return inputs, "promote"


def family_model_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["model_digest"] = _digest(f"other-{i}")
    return inputs, "reject"


def family_expert_count_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["num_experts"] = 64
    return inputs, "reject"


def family_top_k_every_expert_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["top_k"] = 32
    return inputs, "reject"


def family_unnormalized_weights_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["normalize_router_weights"] = False
    return inputs, "reject"


def family_groups_not_dividing_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["expert_groups"] = 6
    return inputs, "reject"


def family_no_balancing_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["balancing_method"] = "none"
    return inputs, "reject"


def family_capacity_below_one_reject(rng, i):
    inputs = base_inputs(rng)
    factor = 0.95 - 0.01 * i
    inputs["candidate"].update(
        capacity_factor=factor,
        declared_expert_capacity=math.ceil(
            factor * 2 * 4096 / 32))
    return inputs, "reject"


def family_capacity_past_ceiling_reject(rng, i):
    inputs = base_inputs(rng)
    factor = 2.6 + 0.05 * i
    inputs["candidate"].update(
        capacity_factor=factor,
        declared_expert_capacity=math.ceil(
            factor * 2 * 4096 / 32))
    return inputs, "reject"


def family_declared_capacity_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_expert_capacity"] = 256 + i
    return inputs, "reject"


def family_declared_parameters_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_total_expert_parameters"] = \
        6_400_000_000 + i
    return inputs, "reject"


def family_declared_payload_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"][
        "declared_dispatch_combine_bytes_per_token"] = 16384 + i
    return inputs, "reject"


def family_surface_without_scoring_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][i % 2][
        "supported_scoring_functions"] = ["sigmoid"]
    return inputs, "reject"


def family_surface_top_k_limit_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][i % 2]["max_top_k_supported"] = 1
    return inputs, "reject"


def family_parallel_degree_not_dividing_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][i % 2]["expert_parallel_degree"] = 6
    return inputs, "reject"


def family_surface_memory_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["device_memory_bytes"] = \
        24_000_000_000
    return inputs, "reject"


def family_candidate_resident_reject(rng, i):
    inputs = base_inputs(rng)
    surface = inputs["surfaces"][i % 2]
    surface["resident_config_digests"] = [
        inputs["candidate"]["config_digest"]]
    return inputs, "reject"


def family_rollback_not_incumbent_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_config_digest"] = _digest(
        f"elsewhere-{i}")
    return inputs, "reject"


def family_unaccounted_assignments_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][i]["expert_counts"][0] -= 100
    return inputs, "reject"


def family_expert_past_capacity_reject(rng, i):
    inputs = base_inputs(rng)
    counts = inputs["records"][i]["expert_counts"]
    moved = 400 - counts[0]
    counts[0] = 400
    counts[1] -= moved
    return inputs, "reject"


def family_dropped_without_full_expert_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][i]
    record["expert_counts"][0] -= 10
    record["dropped_assignments"] = 10
    return _refresh_declared(inputs), "reject"


def family_high_dropped_fraction_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        counts = record["expert_counts"]
        moved = 320 - counts[0]
        counts[0] = 320
        dropped = 0
        for expert in range(1, 32):
            take = min(counts[expert] - 200, 40)
            counts[expert] -= take
            dropped += take
        record["dropped_assignments"] = dropped - moved
    return _refresh_declared(inputs), "reject"


def family_dead_experts_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        counts = record["expert_counts"]
        freed = sum(counts[24:])
        for expert in range(24, 32):
            counts[expert] = 0
        for expert in range(24):
            counts[expert] += freed // 24
        counts[0] += freed - 24 * (freed // 24)
    return _refresh_declared(inputs), "reject"


def family_hot_expert_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        capacity_factor=2.0, declared_expert_capacity=512)
    for record in inputs["records"]:
        counts = record["expert_counts"]
        moved = 500 - counts[0]
        counts[0] = 500
        per_expert = moved // 31
        for expert in range(1, 32):
            counts[expert] -= per_expert
        counts[1] -= moved - 31 * per_expert
    return _refresh_declared(inputs), "reject"


def family_declared_dropped_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_dropped_fraction"] = \
        0.005 + 0.0001 * i
    return inputs, "reject"


def family_slice_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        if record["slice"] == "math":
            record["candidate_score"] = round(
                record["baseline_score"] - 0.08, 6)
    return inputs, "reject"


def family_latency_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * 1.20, 3)
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][i]["candidate_digest"] = _digest(
        f"record-{i}")
    return inputs, "reject"


def family_no_balancing_plus_missing_declared_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["balancing_method"] = "none"
    inputs["candidate"].pop("declared_normalized_entropy")
    return inputs, "reject"


def family_unknown_scoring_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scoring_function"] = f"magic-{i}"
    return inputs, "hold"


def family_missing_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = None
    return inputs, "hold"


def family_thin_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"] = dict(inputs["thresholds"],
                                min_records=70 + i)
    return inputs, "hold"


def family_unpinned_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][i]["candidate_version"] = "0.9.0"
    return _refresh_declared(inputs), "hold"


def family_duplicate_case_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][i + 1]["case_id"] = \
        inputs["records"][i]["case_id"]
    return _refresh_declared(inputs), "hold"


def family_missing_required_slice_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"] = dict(
        inputs["thresholds"],
        required_slices=["general", "code", "math",
                         f"slice-{i}"])
    return inputs, "hold"


def family_stale_measurement_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["measured_at"] = "2026-11-01T09:00:00Z"
    return inputs, "hold"


def family_missing_declared_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("declared_dropped_fraction")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"][:10]:
        record["slice"] = "legal"
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "capacity just above one promote, near miss":
        family_capacity_just_above_one_promote,
    "sigmoid scoring promote, near miss":
        family_sigmoid_promote,
    "valid aux loss promote, near miss": family_aux_loss_promote,
    "bias rate at ceiling promote, near miss":
        family_bias_at_ceiling_promote,
    "all groups per token promote, near miss":
        family_all_groups_promote,
    "one expert per device promote, near miss":
        family_one_expert_per_device_promote,
    "declared within tolerance promote, near miss":
        family_declared_within_tolerance_promote,
    "model digest mismatch reject":
        family_model_digest_mismatch_reject,
    "expert count mismatch reject":
        family_expert_count_mismatch_reject,
    "top k every expert reject":
        family_top_k_every_expert_reject,
    "unnormalized weights reject":
        family_unnormalized_weights_reject,
    "groups not dividing reject": family_groups_not_dividing_reject,
    "no balancing reject": family_no_balancing_reject,
    "capacity below one reject": family_capacity_below_one_reject,
    "capacity past ceiling reject":
        family_capacity_past_ceiling_reject,
    "declared capacity mismatch reject":
        family_declared_capacity_mismatch_reject,
    "declared parameters mismatch reject":
        family_declared_parameters_mismatch_reject,
    "declared payload mismatch reject":
        family_declared_payload_mismatch_reject,
    "surface without scoring reject":
        family_surface_without_scoring_reject,
    "surface top k limit reject":
        family_surface_top_k_limit_reject,
    "parallel degree not dividing reject":
        family_parallel_degree_not_dividing_reject,
    "surface memory reject": family_surface_memory_reject,
    "candidate resident reject": family_candidate_resident_reject,
    "rollback not incumbent reject":
        family_rollback_not_incumbent_reject,
    "unaccounted assignments reject":
        family_unaccounted_assignments_reject,
    "expert past capacity reject":
        family_expert_past_capacity_reject,
    "dropped without full expert reject":
        family_dropped_without_full_expert_reject,
    "high dropped fraction reject":
        family_high_dropped_fraction_reject,
    "dead experts reject": family_dead_experts_reject,
    "hot expert reject": family_hot_expert_reject,
    "declared dropped mismatch reject":
        family_declared_dropped_mismatch_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "latency regression reject": family_latency_regression_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "no balancing plus missing declared still reject":
        family_no_balancing_plus_missing_declared_reject,
    "unknown scoring hold": family_unknown_scoring_hold,
    "missing surfaces hold": family_missing_surfaces_hold,
    "thin records hold": family_thin_records_hold,
    "unpinned records hold": family_unpinned_records_hold,
    "duplicate case hold": family_duplicate_case_hold,
    "missing required slice hold":
        family_missing_required_slice_hold,
    "stale measurement hold": family_stale_measurement_hold,
    "missing declared hold": family_missing_declared_hold,
    "undeclared slice promote, documented limit":
        family_undeclared_slice_promote,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"promote": 0, "hold": 0, "reject": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_routing_promotion(
                **inputs)["verdict"]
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
        print(f"Routing promotion eval (synthetic, "
              f"seed {report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per "
              "family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items()
                if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the "
              "decision rule, not real routing. No model was "
              "served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
