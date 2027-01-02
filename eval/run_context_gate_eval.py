"""Seeded synthetic eval for the context promotion gate.

Builds candidate and incumbent context identities, serving
surfaces, and short plus long records from synthetic templates,
then checks the verdict for each scenario family: a clean
candidate promotes, clean near misses (linear scaling, dynamic
NTK with the recomputed theta, a sliding window the caller
explicitly allows, a declared long mean inside the recompute
tolerance, concurrency filling most of the device) promote
with no false positives, measured violations (model or layer
mismatch, no scaling, a scaling factor that does not match the
extension, a YaRN attention factor or dynamic NTK theta the
arithmetic does not support, an odd head dimension, a sliding
window below the advertised context, silent truncation,
declared cache bytes the arithmetic does not support, a
surface without method or window support, concurrency past
device memory, a candidate already resident, a rollback that
is not the incumbent, a prompt past the window, baseline
measurements on a long record, an answer position outside the
prompt, low long scores, a collapsing far bucket, position
degradation, a declared long mean the records do not support,
one short slice collapsing, short latency regression, a
record digest mismatch) reject, and missing, stale, unpinned,
duplicated, thin, or far end unmeasured evidence holds instead
of reading as promotion. One family pins precedence: silent
truncation rejects even when a declared number is also
missing. One family pins a documented limit: a small short
slice nobody required promotes when its records clear the
margins, because the gate judges the recorded prompts and
cannot see traffic that was never recorded. Whether the scores
came from the declared model, whether the long records probe
material as hard as production documents, and whether the
measured prompts cover production traffic are stated limits no
family here can measure: every template starts from the same
synthetic records, so agreement, declared arithmetic, and
recomputed position measures are all that is judged.

All data here is synthetic. No model was served and no long
prompt was run, and verdict counts say something about the
decision rule, nothing about real long context quality.

Run: python3 eval/run_context_gate_eval.py [--json]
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

from fde_toolkit.context_gate import (  # noqa: E402
    evaluate_context_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_context_gate_inputs,
)

SEED = 42
SCENARIOS = 20


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate; the seed fixes variation."""
    return copy.deepcopy(synthetic_context_gate_inputs())


def _refresh_declared(inputs: dict) -> dict:
    """Reset declared long numbers to the record values, so a
    family tests the fault it names and not the recompute check
    that a record edit would also trip."""
    summary = evaluate_context_promotion(**inputs)["summary"]
    if "long_score_mean" in summary:
        inputs["candidate"]["declared_long_score_mean"] = \
            summary["long_score_mean"]
        inputs["candidate"]["declared_worst_bucket_score"] = \
            summary["worst_bucket_score"]
        inputs["candidate"]["declared_max_prompt_tokens"] = \
            summary["max_prompt_tokens"]
        inputs["candidate"][
            "declared_position_coverage_fraction"] = \
            summary["position_coverage_fraction"]
    return inputs


def _long(inputs):
    return [r for r in inputs["records"]
            if r["prompt_tokens"] > 8192]


def _short(inputs):
    return [r for r in inputs["records"]
            if r["prompt_tokens"] <= 8192]


# Each family returns (inputs, expected_verdict).
def family_clean_promote(rng, i):
    return base_inputs(rng), "promote"


def family_linear_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scaling_method"] = "linear"
    inputs["candidate"].pop("declared_attention_factor")
    return inputs, "promote"


def family_dynamic_ntk_promote(rng, i):
    inputs = base_inputs(rng)
    cand = inputs["candidate"]
    cand["scaling_method"] = "dynamic_ntk"
    cand.pop("declared_attention_factor")
    cand["declared_effective_rope_theta"] = \
        500000.0 * 4.0 ** (128 / 126)
    return inputs, "promote"


def family_sliding_allowed_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["sliding_window_tokens"] = 4096
    inputs["thresholds"]["allow_sliding_window_below_max"] = True
    return inputs, "promote"


def family_declared_within_tolerance_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_long_score_mean"] += 0.001
    return inputs, "promote"


def family_concurrency_near_ceiling_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["concurrent_sequences"] = 12
    return inputs, "promote"


def family_model_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["model_digest"] = _digest("other-model")
    return inputs, "reject"


def family_layer_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["num_layers"] = 16
    return inputs, "reject"


def family_no_scaling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scaling_method"] = "none"
    return inputs, "reject"


def family_scaling_factor_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scaling_factor"] = 2.0
    return inputs, "reject"


def family_attention_factor_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_attention_factor"] = 1.0
    return inputs, "reject"


def family_ntk_theta_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    cand = inputs["candidate"]
    cand["scaling_method"] = "dynamic_ntk"
    cand.pop("declared_attention_factor")
    return inputs, "reject"


def family_odd_head_dim_reject(rng, i):
    inputs = base_inputs(rng)
    for side in ("candidate", "baseline"):
        inputs[side]["head_dim"] = 127
    per_token = 2 * 32 * 8 * 127 * 2
    inputs["candidate"]["declared_kv_bytes_per_token"] = per_token
    inputs["candidate"]["declared_kv_bytes_at_max_context"] = \
        per_token * 32768
    return inputs, "reject"


def family_sliding_below_max_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["sliding_window_tokens"] = 4096
    return inputs, "reject"


def family_silent_truncation_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["overflow_policy"] = "truncate_middle"
    return inputs, "reject"


def family_declared_cache_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_kv_bytes_per_token"] = 65536
    return inputs, "reject"


def family_surface_without_method_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["supported_scaling_methods"] = ["linear"]
    return inputs, "reject"


def family_surface_window_limit_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_context_supported"] = 16384
    return inputs, "reject"


def family_surface_memory_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["concurrent_sequences"] = 64
    return inputs, "reject"


def family_candidate_resident_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["resident_config_digests"] = [
        inputs["candidate"]["config_digest"]]
    return inputs, "reject"


def family_rollback_not_incumbent_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_config_digest"] = \
        _digest("somewhere-else")
    return inputs, "reject"


def family_prompt_past_window_reject(rng, i):
    inputs = base_inputs(rng)
    record = _long(inputs)[0]
    record["prompt_tokens"] = 40000
    record["answer_position_tokens"] = 10
    return inputs, "reject"


def family_baseline_on_long_reject(rng, i):
    inputs = base_inputs(rng)
    _long(inputs)[0]["baseline_score"] = 0.5
    return inputs, "reject"


def family_position_outside_prompt_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["answer_position_tokens"] = record["prompt_tokens"]
    return inputs, "reject"


def family_low_long_score_reject(rng, i):
    inputs = base_inputs(rng)
    for record in _long(inputs):
        record["candidate_score"] = 0.60
    return _refresh_declared(inputs), "reject"


def family_far_bucket_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in _long(inputs):
        if record["prompt_tokens"] >= 24576:
            record["candidate_score"] = 0.60
    return _refresh_declared(inputs), "reject"


def family_position_degradation_reject(rng, i):
    inputs = base_inputs(rng)
    for record in _long(inputs):
        if record["prompt_tokens"] < 16384:
            record["candidate_score"] = 0.99
        elif record["prompt_tokens"] >= 24576:
            record["candidate_score"] = 0.80
    return _refresh_declared(inputs), "reject"


def family_declared_long_mean_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_long_score_mean"] = 0.99
    return inputs, "reject"


def family_short_slice_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in _short(inputs):
        if record["slice"] == "code":
            record["candidate_score"] = \
                record["baseline_score"] - 0.10
    return inputs, "reject"


def family_short_latency_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in _short(inputs):
        record["candidate_latency_ms"] = \
            record["baseline_latency_ms"] * 1.50
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_digest"] = \
        _digest("other-config")
    return inputs, "reject"


def family_truncation_plus_missing_declared_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["overflow_policy"] = "truncate_head"
    inputs["candidate"].pop("declared_long_score_mean")
    return inputs, "reject"


def family_unknown_scaling_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scaling_method"] = "magic"
    return inputs, "hold"


def family_missing_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = None
    return inputs, "hold"


def family_thin_long_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"] = _short(inputs) + _long(inputs)[:10]
    return _refresh_declared(inputs), "hold"


def family_far_end_unmeasured_hold(rng, i):
    inputs = base_inputs(rng)
    for record in _long(inputs):
        if record["prompt_tokens"] > 20000:
            record["prompt_tokens"] = 20000
            record["answer_position_tokens"] = 100
    return _refresh_declared(inputs), "hold"


def family_unpinned_records_hold(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_version"] = "0.9.0"
    return inputs, "hold"


def family_duplicate_case_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][1]["case_id"] = inputs["records"][0]["case_id"]
    return inputs, "hold"


def family_missing_required_slice_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"]["required_slices"] = [
        "general", "code", "math", "legal"]
    return inputs, "hold"


def family_stale_measurement_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["measured_at"] = "2026-01-01T09:00:00Z"
    return inputs, "hold"


def family_missing_declared_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("declared_long_score_mean")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    for record in _short(inputs)[:10]:
        record["slice"] = "legal"
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "linear scaling promote, near miss": family_linear_promote,
    "dynamic NTK theta promote, near miss":
        family_dynamic_ntk_promote,
    "sliding allowed promote, near miss":
        family_sliding_allowed_promote,
    "declared within tolerance promote, near miss":
        family_declared_within_tolerance_promote,
    "concurrency near ceiling promote, near miss":
        family_concurrency_near_ceiling_promote,
    "model digest mismatch reject":
        family_model_digest_mismatch_reject,
    "layer count mismatch reject": family_layer_mismatch_reject,
    "no scaling reject": family_no_scaling_reject,
    "scaling factor mismatch reject":
        family_scaling_factor_mismatch_reject,
    "attention factor mismatch reject":
        family_attention_factor_mismatch_reject,
    "NTK theta mismatch reject": family_ntk_theta_mismatch_reject,
    "odd head dimension reject": family_odd_head_dim_reject,
    "sliding window below max reject":
        family_sliding_below_max_reject,
    "silent truncation reject": family_silent_truncation_reject,
    "declared cache mismatch reject":
        family_declared_cache_mismatch_reject,
    "surface without method reject":
        family_surface_without_method_reject,
    "surface window limit reject":
        family_surface_window_limit_reject,
    "surface memory reject": family_surface_memory_reject,
    "candidate resident reject": family_candidate_resident_reject,
    "rollback not incumbent reject":
        family_rollback_not_incumbent_reject,
    "prompt past window reject": family_prompt_past_window_reject,
    "baseline on long record reject":
        family_baseline_on_long_reject,
    "position outside prompt reject":
        family_position_outside_prompt_reject,
    "low long score reject": family_low_long_score_reject,
    "far bucket collapse reject":
        family_far_bucket_collapse_reject,
    "position degradation reject":
        family_position_degradation_reject,
    "declared long mean mismatch reject":
        family_declared_long_mean_mismatch_reject,
    "short slice collapse reject":
        family_short_slice_collapse_reject,
    "short latency regression reject":
        family_short_latency_regression_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "truncation plus missing declared still reject":
        family_truncation_plus_missing_declared_reject,
    "unknown scaling hold": family_unknown_scaling_hold,
    "missing surfaces hold": family_missing_surfaces_hold,
    "thin long records hold": family_thin_long_records_hold,
    "far end unmeasured hold": family_far_end_unmeasured_hold,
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
            verdict = evaluate_context_promotion(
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
        print(f"Context promotion eval (synthetic, "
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
              "decision rule, not real long context quality. "
              "No model was served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
