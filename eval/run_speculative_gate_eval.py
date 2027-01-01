"""Seeded synthetic eval for the speculative decoding gate.

Builds candidate and incumbent draft identities, serving
surfaces, and paired records from synthetic templates with
seeded jitter, then checks the verdict for each scenario
family: a clean candidate draft promotes, measured violations
(target or tokenizer mismatch, a draft trained for another
target, vocabulary or context mismatch, a draft too large for
the target, a draft length past its ceiling, unverified
verification, greedy match verification under sampling, memory
past the device budget or its headroom floor, a surface without
speculative support, draft length room, or memory room,
acceptance counts that cannot describe the run, a declared
acceptance rate the records do not support, low acceptance,
quality or slice collapse, no speedup, output length or error
rate regression, a rollback draft that is not the incumbent, a
record digest mismatch) reject, and missing, stale, unpinned,
duplicated, or thin evidence holds instead of reading as
promotion. Two families pin the interval rule: a quality
difference straddling the margin holds, and a slice collapse
rejects even when the overall average stays inside its margin.
One family pins precedence: an unverified pairing rejects even
when the trained-for digest is also missing. One family pins a
documented limit: a slice nobody declared or required promotes,
because the gate judges the declared slices and cannot see
traffic that was never recorded. Whether the scores mean
anything, whether verification actually ran in the stated mode,
and whether the acceptance counts were counted the same way on
every surface are stated limits no family here can measure:
every template starts from the same synthetic pairing, so
agreement, arithmetic, and capacity are all that is judged.

All data here is synthetic. No model was served, and verdict
counts say something about the decision rule, nothing about
real draft quality or real speedup.

Run: python3 eval/run_speculative_gate_eval.py [--json]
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

from fde_toolkit.speculative_gate import (  # noqa: E402
    evaluate_speculative_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_speculative_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate with jittered record values."""
    inputs = copy.deepcopy(synthetic_speculative_gate_inputs())
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["candidate_latency_ms"]
            * rng.uniform(0.99, 1.01), 1)
        record["candidate_score"] = round(min(1.0, max(0.0,
            record["candidate_score"]
            + rng.uniform(-0.001, 0.001))), 4)
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_promote(rng, i):
    return base_inputs(rng), "promote"


def family_target_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["target_model_digest"] = _digest(
        f"other-{i}")
    return inputs, "reject"


def family_tokenizer_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["tokenizer_digest"] = _digest(f"tok-{i}")
    return inputs, "reject"


def family_trained_for_other_target_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["trained_for_target_digest"] = _digest(
        f"trained-{i}")
    return inputs, "reject"


def family_vocabulary_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["draft_vocab_size"] = rng.choice(
        [32000, 50257, 100000])
    return inputs, "reject"


def family_short_context_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["draft_context_tokens"] = rng.choice(
        [8192, 32768, 65536])
    return inputs, "reject"


def family_draft_too_large_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["draft_parameter_count"] = rng.choice(
        [3_000_000_000, 4_000_000_000, 8_000_000_000])
    return inputs, "reject"


def family_draft_length_ceiling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["num_speculative_tokens"] = rng.choice(
        [20, 24, 32])
    for surface in inputs["surfaces"]:
        surface["max_speculative_tokens"] = 64
    return inputs, "reject"


def family_unverified_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["verification_mode"] = "unverified"
    return inputs, "reject"


def family_greedy_match_under_sampling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["verification_mode"] = "greedy_match"
    return inputs, "reject"


def family_memory_over_budget_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["device_memory_budget_bytes"] = \
        rng.choice([20_000_000_000, 24_000_000_000])
    return inputs, "reject"


def family_memory_headroom_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["device_memory_budget_bytes"] = \
        rng.choice([26_200_000_000, 26_500_000_000])
    return inputs, "reject"


def family_surface_no_support_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["supports_speculative_decoding"] = False
    return inputs, "reject"


def family_surface_draft_length_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_speculative_tokens"] = rng.choice(
        [2, 3, 4])
    return inputs, "reject"


def family_surface_memory_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][1]["memory_budget_bytes"] = rng.choice(
        [24_000_000_000, 25_500_000_000])
    return inputs, "reject"


def family_surface_target_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["target_model_digest"] = _digest(
        f"surf-{i}")
    return inputs, "reject"


def family_accepted_above_proposed_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["accepted_tokens"] = record["proposed_tokens"] \
        + rng.randint(1, 20)
    return inputs, "reject"


def family_proposed_above_draft_length_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["proposed_tokens"] = \
        5 * record["verification_steps"] + rng.randint(1, 30)
    return inputs, "reject"


def family_output_above_accepted_plus_steps_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["candidate_output_tokens"] = \
        record["accepted_tokens"] + record["verification_steps"] \
        + rng.randint(1, 20)
    record["baseline_output_tokens"] = \
        record["candidate_output_tokens"]
    return inputs, "reject"


def family_declared_acceptance_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_acceptance_rate"] = rng.choice(
        [0.60, 0.80, 0.95])
    return inputs, "reject"


def family_low_acceptance_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["accepted_tokens"] = round(
            record["proposed_tokens"] * rng.uniform(0.08, 0.15))
        record["candidate_output_tokens"] = \
            record["accepted_tokens"] \
            + record["verification_steps"]
        record["baseline_output_tokens"] = \
            record["candidate_output_tokens"]
    inputs["candidate"]["declared_acceptance_rate"] = 0.12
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


def family_no_speedup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"]
            * rng.uniform(1.0, 1.15), 1)
    return inputs, "reject"


def family_output_blowup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["baseline_output_tokens"] = max(
            1, int(record["candidate_output_tokens"]
                   / rng.uniform(1.5, 2.0)))
    return inputs, "reject"


def family_error_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_success"] = rng.random() < 0.5
    return inputs, "reject"


def family_rollback_not_baseline_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_draft_digest"] = _digest(
        f"rb-{i}")
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_digest"] = _digest(f"rec-{i}")
    return inputs, "reject"


def family_unverified_plus_missing_trained_for_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["verification_mode"] = "unverified"
    inputs["candidate"].pop("trained_for_target_digest")
    return inputs, "reject"


def family_missing_trained_for_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("trained_for_target_digest")
    return inputs, "hold"


def family_unknown_verification_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["verification_mode"] = "majority_vote"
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
    inputs["records"][1]["case_id"] = \
        inputs["records"][0]["case_id"]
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
    inputs["candidate"].pop("rollback_draft_digest")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"]["required_slices"] = ["general", "code"]
    inputs["records"] = [r for r in inputs["records"]
                         if r["slice"] != "math"]
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "target digest mismatch reject":
        family_target_digest_mismatch_reject,
    "tokenizer mismatch reject": family_tokenizer_mismatch_reject,
    "trained for other target reject":
        family_trained_for_other_target_reject,
    "vocabulary mismatch reject":
        family_vocabulary_mismatch_reject,
    "short draft context reject": family_short_context_reject,
    "draft too large reject": family_draft_too_large_reject,
    "draft length ceiling reject":
        family_draft_length_ceiling_reject,
    "unverified pairing reject": family_unverified_reject,
    "greedy match under sampling reject":
        family_greedy_match_under_sampling_reject,
    "memory over budget reject":
        family_memory_over_budget_reject,
    "memory headroom reject": family_memory_headroom_reject,
    "surface no support reject": family_surface_no_support_reject,
    "surface draft length reject":
        family_surface_draft_length_reject,
    "surface memory reject": family_surface_memory_reject,
    "surface target mismatch reject":
        family_surface_target_mismatch_reject,
    "accepted above proposed reject":
        family_accepted_above_proposed_reject,
    "proposed above draft length reject":
        family_proposed_above_draft_length_reject,
    "output above accepted plus steps reject":
        family_output_above_accepted_plus_steps_reject,
    "declared acceptance mismatch reject":
        family_declared_acceptance_mismatch_reject,
    "low acceptance reject": family_low_acceptance_reject,
    "quality collapse reject": family_quality_collapse_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "no speedup reject": family_no_speedup_reject,
    "output blowup reject": family_output_blowup_reject,
    "error regression reject": family_error_regression_reject,
    "rollback not incumbent reject":
        family_rollback_not_baseline_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "unverified plus missing trained-for still reject":
        family_unverified_plus_missing_trained_for_reject,
    "missing trained-for hold": family_missing_trained_for_hold,
    "unknown verification mode hold":
        family_unknown_verification_hold,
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
            verdict = evaluate_speculative_promotion(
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
        print(f"Speculative decoding promotion eval (synthetic, "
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
              "decision rule, not real drafts. No model was "
              "served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
