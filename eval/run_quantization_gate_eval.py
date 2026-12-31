"""Seeded synthetic eval for the quantization promotion gate.

Builds candidate and baseline identities and paired records
from synthetic templates with seeded jitter, then checks the
verdict for each scenario family: a clean int4 candidate
promotes, measured violations (base model or tokenizer
mismatch, method and bit width disagreement, size arithmetic
the bytes do not support, weak compression, peak memory that
did not shrink or fills the device, calibration leakage into
the eval set, quality or slice collapse, latency or output
length regression, error rate regression, a rollback artifact
that is not the baseline) reject, and missing, stale,
unpinned, duplicated, or thin evidence holds instead of
reading as promotion. Two families pin the interval rule: a
quality difference straddling the margin holds, and a slice
collapse rejects even when the overall average stays inside
its margin. One family pins precedence: calibration leakage
rejects even when the group size is also missing. One family
pins a documented limit: a slice nobody declared or required
promotes, because the gate judges the declared slices and
cannot see traffic that was never recorded. Whether the
scores mean anything, and whether the memory numbers came
from the target hardware, are stated limits no family here
can measure: every template starts from the same synthetic
artifact, so agreement and arithmetic are all that is judged.

All data here is synthetic. No model was quantized, no GPU
was measured, and verdict counts say something about the
decision rule, nothing about real quantization quality.

Run: python3 eval/run_quantization_gate_eval.py [--json]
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

from fde_toolkit.quantization_gate import (  # noqa: E402
    evaluate_quantization_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_quantization_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate with jittered record values."""
    inputs = copy.deepcopy(synthetic_quantization_gate_inputs())
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["candidate_latency_ms"] * rng.uniform(0.95, 1.05), 1)
        record["candidate_score"] = round(min(1.0, max(0.0,
            record["candidate_score"] + rng.uniform(-0.001, 0.001))), 4)
    inputs["candidate"]["calibration_sample_count"] = rng.choice(
        [256, 512, 1024])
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


def family_parameter_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["parameter_count"] = rng.choice(
        [7_000_000_000, 9_000_000_000])
    return inputs, "reject"


def family_method_bits_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["method"] = rng.choice(
        ["int8_static", "fp8", "int8_weight_only"])
    return inputs, "reject"


def family_size_too_small_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["weight_bytes"] = rng.choice(
        [1_800_000_000, 2_200_000_000, 2_600_000_000])
    return inputs, "reject"


def family_size_overhead_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["weight_bytes"] = rng.choice(
        [6_200_000_000, 7_000_000_000])
    return inputs, "reject"


def family_peak_memory_ratio_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["peak_memory_bytes"] = rng.choice(
        [16_000_000_000, 17_500_000_000])
    return inputs, "reject"


def family_device_memory_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["device_memory_bytes"] = rng.choice(
        [6_800_000_000, 7_000_000_000])
    return inputs, "reject"


def family_calibration_digest_leak_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["calibration_dataset_digest"] = \
        inputs["candidate"]["eval_dataset_digest"]
    return inputs, "reject"


def family_calibration_record_leak_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["calibration_record_ids"] = [
        f"syn-quant-{rng.randint(1, 60)}"]
    return inputs, "reject"


def family_quality_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    drop = rng.choice([0.04, 0.06, 0.08])
    for record in inputs["records"]:
        record["candidate_score"] = round(
            record["baseline_score"] - drop, 4)
    return inputs, "reject"


def family_slice_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    target = rng.choice(["general", "code", "math"])
    for record in inputs["records"]:
        if record["slice"] == target:
            record["candidate_score"] = round(
                record["baseline_score"] - 0.045, 4)
    return inputs, "reject"


def family_latency_regression_reject(rng, i):
    inputs = base_inputs(rng)
    factor = rng.choice([1.2, 1.35])
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * factor, 1)
    inputs["thresholds"].pop("max_p95_latency_ms", None)
    return inputs, "reject"


def family_output_blowup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_output_tokens"] = int(
            record["baseline_output_tokens"] * rng.choice([1.6, 2.0]))
    return inputs, "reject"


def family_error_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for index, record in enumerate(inputs["records"]):
        record["baseline_success"] = True
        record["candidate_success"] = index % rng.choice([3, 4]) != 0
    return inputs, "reject"


def family_rollback_not_baseline_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_artifact_digest"] = _digest(
        f"elsewhere-{i}")
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][rng.randrange(60)]["candidate_digest"] = \
        _digest(f"record-{i}")
    return inputs, "reject"


def family_leak_plus_missing_group_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["calibration_record_ids"] = ["syn-quant-1"]
    del inputs["candidate"]["group_size"]
    return inputs, "reject"


def family_missing_group_size_hold(rng, i):
    inputs = base_inputs(rng)
    del inputs["candidate"]["group_size"]
    return inputs, "hold"


def family_thin_calibration_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["calibration_sample_count"] = rng.choice(
        [0, 16, 64])
    return inputs, "hold"


def family_missing_calibration_digest_hold(rng, i):
    inputs = base_inputs(rng)
    del inputs["candidate"]["calibration_dataset_digest"]
    return inputs, "hold"


def family_quality_straddle_hold(rng, i):
    inputs = base_inputs(rng)
    for index, record in enumerate(inputs["records"]):
        delta = 0.03 if index % 2 else -0.05
        record["candidate_score"] = round(
            record["baseline_score"] + delta, 4)
    return inputs, "hold"


def family_thin_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"] = inputs["records"][:rng.choice([9, 12, 15])]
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
    inputs["thresholds"]["required_slices"] = [
        rng.choice(["legal", "medical", "finance"])]
    return inputs, "hold"


def family_stale_measurement_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = rng.choice(
        ["2027-02-15T09:00:00Z", "2027-03-01T09:00:00Z"])
    return inputs, "hold"


def family_missing_rollback_hold(rng, i):
    inputs = base_inputs(rng)
    del inputs["candidate"]["rollback_artifact_digest"]
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    # Documented limit: traffic nobody recorded is invisible.
    inputs = base_inputs(rng)
    inputs["thresholds"]["required_slices"] = ["general"]
    return inputs, "promote"


FAMILIES = {
    "clean candidate promote": family_clean_promote,
    "base digest mismatch reject": family_base_digest_mismatch_reject,
    "tokenizer mismatch reject": family_tokenizer_mismatch_reject,
    "parameter mismatch reject": family_parameter_mismatch_reject,
    "method bits mismatch reject": family_method_bits_mismatch_reject,
    "declared size too small reject": family_size_too_small_reject,
    "declared size overhead reject": family_size_overhead_reject,
    "peak memory ratio reject": family_peak_memory_ratio_reject,
    "device memory fraction reject": family_device_memory_reject,
    "calibration digest leak reject":
        family_calibration_digest_leak_reject,
    "calibration record leak reject":
        family_calibration_record_leak_reject,
    "quality collapse reject": family_quality_collapse_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "latency regression reject": family_latency_regression_reject,
    "output blowup reject": family_output_blowup_reject,
    "error regression reject": family_error_regression_reject,
    "rollback not baseline reject":
        family_rollback_not_baseline_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "leak plus missing group size still reject":
        family_leak_plus_missing_group_reject,
    "missing group size hold": family_missing_group_size_hold,
    "thin calibration hold": family_thin_calibration_hold,
    "missing calibration digest hold":
        family_missing_calibration_digest_hold,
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
            verdict = evaluate_quantization_promotion(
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
        print(f"Quantization promotion eval (synthetic, seed "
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
              "decision rule, not real quantization. No model was "
              "quantized and no GPU was measured.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
