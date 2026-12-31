"""Seeded synthetic eval for the adapter promotion gate.

Builds candidate and incumbent adapter identities, serving
surfaces, and paired records from synthetic templates with
seeded jitter, then checks the verdict for each scenario
family: a clean rank 16 candidate promotes, measured
violations (base model or tokenizer mismatch, a merged
candidate, a declared scale the alpha and rank do not imply,
an effective scale past its ceiling, dropout outside its
range, size arithmetic the bytes do not support, a trainable
fraction that is not adapter sized, training leakage into the
eval set, a surface that cannot accept the rank, has no slot,
or has no memory budget for the swap, quality or slice
collapse, latency, output length, or error rate regression, a
rollback adapter that is not the incumbent, a record digest
mismatch) reject, and missing, stale, unpinned, duplicated,
or thin evidence holds instead of reading as promotion. Two
families pin the interval rule: a quality difference
straddling the margin holds, and a slice collapse rejects
even when the overall average stays inside its margin. One
family pins precedence: training leakage rejects even when
the merged flag is also missing. One family pins a documented
limit: a slice nobody declared or required promotes, because
the gate judges the declared slices and cannot see traffic
that was never recorded. Whether the scores mean anything,
whether the adapter was actually applied when the records
ran, and whether the target modules exist in the base
architecture are stated limits no family here can measure:
every template starts from the same synthetic adapter, so
agreement, arithmetic, and capacity are all that is judged.

All data here is synthetic. No adapter was trained or served,
and verdict counts say something about the decision rule,
nothing about real adapter quality.

Run: python3 eval/run_adapter_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.adapter_gate import evaluate_adapter_promotion  # noqa: E402
from fde_toolkit.synthetic import synthetic_adapter_gate_inputs  # noqa: E402

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate with jittered record values."""
    inputs = copy.deepcopy(synthetic_adapter_gate_inputs())
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["candidate_latency_ms"] * rng.uniform(0.99, 1.01), 1)
        record["candidate_score"] = round(min(1.0, max(0.0,
            record["candidate_score"] + rng.uniform(-0.001, 0.001))), 4)
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_promote(rng, i):
    return base_inputs(rng), "promote"


def family_base_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["base_model_digest"] = _digest(f"other-{i}")
    return inputs, "reject"


def family_tokenizer_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["tokenizer_digest"] = _digest(f"tok-{i}")
    return inputs, "reject"


def family_merged_candidate_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["merged"] = True
    return inputs, "reject"


def family_declared_scale_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_scale"] = rng.choice([0.5, 1.0, 4.0])
    return inputs, "reject"


def family_effective_scale_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["alpha"] = rng.choice([192, 256, 320])
    inputs["candidate"]["declared_scale"] = \
        inputs["candidate"]["alpha"] / 16
    return inputs, "reject"


def family_dropout_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["dropout"] = rng.choice([1.0, 1.5, -0.1])
    return inputs, "reject"


def family_size_too_small_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["adapter_bytes"] = rng.choice(
        [30_000_000, 40_000_000, 50_000_000])
    return inputs, "reject"


def family_size_overhead_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["adapter_bytes"] = rng.choice(
        [140_000_000, 180_000_000])
    for surface in inputs["surfaces"]:
        surface["adapter_memory_budget_bytes"] = 1_000_000_000
    return inputs, "reject"


def family_trainable_fraction_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["trainable_parameter_count"] = rng.choice(
        [600_000_000, 800_000_000])
    inputs["candidate"]["adapter_bytes"] = int(
        inputs["candidate"]["trainable_parameter_count"] * 2.1)
    for surface in inputs["surfaces"]:
        surface["adapter_memory_budget_bytes"] = 4_000_000_000
    return inputs, "reject"


def family_training_digest_leak_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["training_dataset_digest"] = \
        inputs["candidate"]["eval_dataset_digest"]
    return inputs, "reject"


def family_training_record_leak_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["training_record_ids"] = [
        f"syn-adapter-{rng.randint(1, 60)}"]
    return inputs, "reject"


def family_surface_rank_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_rank"] = rng.choice([4, 8, 12])
    return inputs, "reject"


def family_surface_no_slot_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["resident_adapter_digests"] = [
        _digest(f"resident-{i}-{n}") for n in range(4)]
    return inputs, "reject"


def family_surface_memory_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][1]["adapter_memory_budget_bytes"] = \
        rng.choice([200_000_000, 220_000_000, 240_000_000])
    return inputs, "reject"


def family_surface_base_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["base_model_digest"] = _digest(f"surf-{i}")
    return inputs, "reject"


def family_quality_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_score"] = round(
            record["baseline_score"] - rng.uniform(0.04, 0.06), 4)
    return inputs, "reject"


def family_slice_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        if record["slice"] == "math":
            record["candidate_score"] = round(
                record["baseline_score"] - 0.08, 4)
    return inputs, "reject"


def family_latency_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * rng.uniform(1.25, 1.4), 1)
    return inputs, "reject"


def family_output_blowup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_output_tokens"] = int(
            record["baseline_output_tokens"] * rng.uniform(1.5, 2.0))
    return inputs, "reject"


def family_error_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_success"] = rng.random() < 0.5
    return inputs, "reject"


def family_rollback_not_baseline_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_adapter_digest"] = _digest(f"rb-{i}")
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_digest"] = _digest(f"rec-{i}")
    return inputs, "reject"


def family_leak_plus_missing_merged_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["training_dataset_digest"] = \
        inputs["candidate"]["eval_dataset_digest"]
    inputs["candidate"].pop("merged")
    return inputs, "reject"


def family_missing_merged_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("merged")
    return inputs, "hold"


def family_unknown_module_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["target_modules"] = ["q_proj", "q_porj"]
    return inputs, "hold"


def family_missing_training_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("training_dataset_digest")
    inputs["candidate"].pop("training_record_ids")
    return inputs, "hold"


def family_missing_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = []
    return inputs, "hold"


def family_quality_straddle_hold(rng, i):
    inputs = base_inputs(rng)
    for index, record in enumerate(inputs["records"]):
        delta = -0.01 + (0.03 if index % 2 else -0.03)
        record["candidate_score"] = round(min(1.0, max(0.0,
            record["baseline_score"] + delta)), 4)
    return inputs, "hold"


def family_thin_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"] = inputs["records"][:rng.choice([8, 12, 20])]
    return inputs, "hold"


def family_unpinned_records_hold(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["environment"] = "staging"
    return inputs, "hold"


def family_duplicate_case_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][1]["case_id"] = inputs["records"][0]["case_id"]
    return inputs, "hold"


def family_missing_required_slice_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"] = [r for r in inputs["records"]
                         if r["slice"] != "math"]
    return inputs, "hold"


def family_stale_measurement_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["measured_at"] = "2026-10-01T09:00:00Z"
    return inputs, "hold"


def family_missing_rollback_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("rollback_adapter_digest")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"]["required_slices"] = ["general", "code"]
    inputs["records"] = [r for r in inputs["records"]
                         if r["slice"] != "math"]
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "base digest mismatch reject": family_base_digest_mismatch_reject,
    "tokenizer mismatch reject": family_tokenizer_mismatch_reject,
    "merged candidate reject": family_merged_candidate_reject,
    "declared scale mismatch reject":
        family_declared_scale_mismatch_reject,
    "effective scale reject": family_effective_scale_reject,
    "dropout reject": family_dropout_reject,
    "size too small reject": family_size_too_small_reject,
    "size overhead reject": family_size_overhead_reject,
    "trainable fraction reject": family_trainable_fraction_reject,
    "training digest leak reject": family_training_digest_leak_reject,
    "training record leak reject": family_training_record_leak_reject,
    "surface rank reject": family_surface_rank_reject,
    "surface no slot reject": family_surface_no_slot_reject,
    "surface memory reject": family_surface_memory_reject,
    "surface base mismatch reject": family_surface_base_mismatch_reject,
    "quality collapse reject": family_quality_collapse_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "latency regression reject": family_latency_regression_reject,
    "output blowup reject": family_output_blowup_reject,
    "error regression reject": family_error_regression_reject,
    "rollback not incumbent reject":
        family_rollback_not_baseline_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "leak plus missing merged flag still reject":
        family_leak_plus_missing_merged_reject,
    "missing merged flag hold": family_missing_merged_hold,
    "unknown module hold": family_unknown_module_hold,
    "missing training provenance hold": family_missing_training_hold,
    "missing surfaces hold": family_missing_surfaces_hold,
    "quality straddle hold": family_quality_straddle_hold,
    "thin records hold": family_thin_records_hold,
    "unpinned records hold": family_unpinned_records_hold,
    "duplicate case hold": family_duplicate_case_hold,
    "missing required slice hold":
        family_missing_required_slice_hold,
    "stale measurement hold": family_stale_measurement_hold,
    "missing rollback hold": family_missing_rollback_hold,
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
            verdict = evaluate_adapter_promotion(**inputs)["verdict"]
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
        print(f"Adapter promotion eval (synthetic, seed "
              f"{report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per "
              "family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the "
              "decision rule, not real adapters. No adapter was "
              "trained or served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
