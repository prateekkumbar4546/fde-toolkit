"""Seeded synthetic eval for the calibration promotion gate.

Builds candidate and incumbent calibration identities, serving
surfaces, and paired records from synthetic templates, then
checks the verdict for each scenario family: a clean candidate
promotes, clean near misses (temperature just past one, a valid
Platt or isotonic mapping, a fit sample exactly at the minimum,
a declared ECE inside the recompute tolerance) promote with no
false positives, measured violations (model or tokenizer
mismatch, an identity or inverted mapping, fitting on the eval
dataset or on eval record ids, a headline ECE the records do
not support, an overconfident or constant or inverted
confidence stream, one slice left overconfident, no improvement
over the incumbent, high confidence errors, abstention dressed
as calibration, a surface without method or bin support, a
candidate already resident, a rollback that is not the
incumbent, a record digest mismatch) reject, and missing,
stale, unpinned, duplicated, or thin evidence holds instead of
reading as promotion. One family pins precedence: an identity
temperature rejects even when a declared number is also
missing. One family pins a documented limit: a small slice
nobody declared or required promotes, because the gate judges
the declared slices and cannot see traffic that was never
recorded. Whether the correctness labels are right, whether
the fit ids supplied are the whole fit set, and whether the
eval slices cover production traffic are stated limits no
family here can measure: every template starts from the same
synthetic records, so agreement, provenance as declared, and
recomputed calibration arithmetic are all that is judged.

All data here is synthetic. No model was served and no answer
was scored, and verdict counts say something about the
decision rule, nothing about real calibration quality.

Run: python3 eval/run_calibration_gate_eval.py [--json]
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

from fde_toolkit.calibration_gate import (  # noqa: E402
    evaluate_calibration_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_calibration_gate_inputs,
)

SEED = 42
SCENARIOS = 20


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate; the seed fixes variation."""
    return copy.deepcopy(synthetic_calibration_gate_inputs())


def _refresh_declared(inputs: dict) -> dict:
    """Reset declared headline numbers to the record values, so
    a family tests the fault it names and not the recompute
    check that a record edit would also trip."""
    report = evaluate_calibration_promotion(**inputs)
    candidate = report["summary"].get("candidate")
    if candidate:
        for field, key in (
                ("declared_ece", "ece"),
                ("declared_brier", "brier"),
                ("declared_mean_confidence", "mean_confidence"),
                ("declared_accuracy", "accuracy")):
            inputs["candidate"][field] = round(candidate[key], 6)
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_promote(rng, i):
    return base_inputs(rng), "promote"


def family_temperature_near_one_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["temperature"] = 1.01 + 0.01 * i
    return inputs, "promote"


def family_platt_valid_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        method="platt", platt_slope=0.6 + 0.02 * i,
        platt_intercept=-0.3 + 0.01 * i)
    return inputs, "promote"


def family_isotonic_valid_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        method="isotonic", bin_edges=[0.0, 0.5, 0.8, 1.0],
        bin_values=[0.35 + 0.005 * i, 0.7, 0.9])
    return inputs, "promote"


def family_fit_at_minimum_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["fit_sample_count"] = 500 + i
    return inputs, "promote"


def family_declared_within_tolerance_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_ece"] += 0.0001 * (i % 10)
    return inputs, "promote"


def family_model_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["model_digest"] = _digest(f"other-{i}")
    return inputs, "reject"


def family_tokenizer_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["tokenizer_digest"] = _digest(f"tok-{i}")
    return inputs, "reject"


def family_temperature_one_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["temperature"] = 1.0
    return inputs, "reject"


def family_platt_negative_slope_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        method="platt", platt_slope=-0.1 - 0.05 * i,
        platt_intercept=0.1)
    return inputs, "reject"


def family_isotonic_non_monotone_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].update(
        method="isotonic", bin_edges=[0.0, 0.5, 0.8, 1.0],
        bin_values=[0.4, 0.85 + 0.005 * i, 0.7])
    return inputs, "reject"


def family_fit_on_eval_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["fit_dataset_digest"] = \
        inputs["candidate"]["eval_dataset_digest"]
    return inputs, "reject"


def family_fit_record_overlap_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["fit_record_ids"] = [
        f"syn-calibration-{i + 1}"]
    return inputs, "reject"


def family_declared_ece_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_ece"] = 0.001 + 0.0001 * i
    return inputs, "reject"


def family_overconfident_reject(rng, i):
    inputs = base_inputs(rng)
    shift = 0.09 + 0.005 * i
    for record in inputs["records"]:
        record["candidate_confidence"] = round(min(
            0.99, record["candidate_confidence"] + shift), 4)
    return _refresh_declared(inputs), "reject"


def family_constant_confidence_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_confidence"] = 0.75 + 0.002 * i
    return _refresh_declared(inputs), "reject"


def family_inverted_confidence_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_confidence"] = round(
            1.55 - record["candidate_confidence"], 2)
    return _refresh_declared(inputs), "reject"


def family_slice_overconfident_reject(rng, i):
    inputs = base_inputs(rng)
    shift = 0.11 + 0.005 * i
    for record in inputs["records"]:
        if record["slice"] == "code":
            record["candidate_confidence"] = round(min(
                0.99, record["candidate_confidence"] + shift), 4)
    return _refresh_declared(inputs), "reject"


def family_no_improvement_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["baseline_confidence"] = \
            record["candidate_confidence"]
    return _refresh_declared(inputs), "reject"


def family_high_confidence_errors_reject(rng, i):
    inputs = base_inputs(rng)
    flipped = 0
    for record in inputs["records"]:
        if record["candidate_confidence"] >= 0.90 \
                and record["correct"] and flipped < 55 + i:
            record["correct"] = False
            flipped += 1
    return _refresh_declared(inputs), "reject"


def family_abstention_reject(rng, i):
    inputs = base_inputs(rng)
    factor = 0.70 - 0.005 * i
    for record in inputs["records"]:
        record["candidate_confidence"] = round(
            record["candidate_confidence"] * factor, 4)
    return _refresh_declared(inputs), "reject"


def family_surface_without_method_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][i % 2]["supported_methods"] = ["platt"]
    return inputs, "reject"


def family_surface_bin_limit_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][i % 2]["max_bins_supported"] = 5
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


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][i]["candidate_digest"] = _digest(
        f"record-{i}")
    return inputs, "reject"


def family_identity_plus_missing_declared_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["temperature"] = 1.0
    inputs["candidate"].pop("declared_brier")
    return inputs, "reject"


def family_unknown_method_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["method"] = f"magic-{i}"
    return inputs, "hold"


def family_thin_fit_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["fit_sample_count"] = 100 + 10 * i
    return inputs, "hold"


def family_missing_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = None
    return inputs, "hold"


def family_thin_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"] = dict(inputs["thresholds"],
                                min_records=700 + i)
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
        required_slices=["general", "code", f"slice-{i}"])
    return inputs, "hold"


def family_stale_measurement_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["fitted_at"] = "2026-10-20T09:00:00Z"
    inputs["candidate"]["measured_at"] = "2026-11-01T09:00:00Z"
    return inputs, "hold"


def family_missing_declared_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("declared_ece")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"][:10]:
        record["slice"] = "math"
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "temperature near one promote, near miss":
        family_temperature_near_one_promote,
    "valid platt promote, near miss": family_platt_valid_promote,
    "valid isotonic promote, near miss":
        family_isotonic_valid_promote,
    "fit at minimum promote, near miss":
        family_fit_at_minimum_promote,
    "declared within tolerance promote, near miss":
        family_declared_within_tolerance_promote,
    "model digest mismatch reject":
        family_model_digest_mismatch_reject,
    "tokenizer mismatch reject": family_tokenizer_mismatch_reject,
    "temperature one reject": family_temperature_one_reject,
    "platt negative slope reject":
        family_platt_negative_slope_reject,
    "isotonic non monotone reject":
        family_isotonic_non_monotone_reject,
    "fit on eval dataset reject": family_fit_on_eval_reject,
    "fit record overlap reject": family_fit_record_overlap_reject,
    "declared ece mismatch reject":
        family_declared_ece_mismatch_reject,
    "overconfident reject": family_overconfident_reject,
    "constant confidence reject": family_constant_confidence_reject,
    "inverted confidence reject": family_inverted_confidence_reject,
    "slice overconfident reject": family_slice_overconfident_reject,
    "no improvement reject": family_no_improvement_reject,
    "high confidence errors reject":
        family_high_confidence_errors_reject,
    "abstention reject": family_abstention_reject,
    "surface without method reject":
        family_surface_without_method_reject,
    "surface bin limit reject": family_surface_bin_limit_reject,
    "candidate resident reject": family_candidate_resident_reject,
    "rollback not incumbent reject":
        family_rollback_not_incumbent_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "identity temperature plus missing declared still reject":
        family_identity_plus_missing_declared_reject,
    "unknown method hold": family_unknown_method_hold,
    "thin fit hold": family_thin_fit_hold,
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
            verdict = evaluate_calibration_promotion(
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
        print(f"Calibration promotion eval (synthetic, "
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
              "decision rule, not real calibration. No model was "
              "served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
