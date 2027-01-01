"""Seeded synthetic eval for the prompt cache promotion gate.

Builds candidate and incumbent prefix identities, serving
surfaces, and paired records from synthetic templates with
seeded jitter, then checks the verdict for each scenario
family: a clean candidate prefix promotes, measured violations
(model or tokenizer mismatch, a prefix below the minimum
cacheable length, an unaligned tail past its ceiling, a time to
live past its ceiling, a shared cache in a multi tenant
deployment, a cached price that saves nothing, expected reads
below the pricing break even, a surface without support, prefix
room, time to live room, or cache capacity, token accounting
that cannot describe the request, cached tokens past the block
aligned prefix or below the minimum cacheable length, a read
from another namespace, an expired entry read, a declared cost
or hit rate the records do not support, low hit rate, no cost
savings, quality or slice collapse, no speedup, output length
or error rate regression, a rollback prefix that is not the
incumbent, a record digest mismatch) reject, and missing,
stale, unpinned, duplicated, or thin evidence holds instead of
reading as promotion. Two families pin the interval rule: a
quality difference straddling the margin holds, and a slice
collapse rejects even when the overall average stays inside its
margin. One family pins precedence: a shared cache rejects even
when the namespace is also missing. One family pins a documented
limit: a slice nobody declared or required promotes, because the
gate judges the declared slices and cannot see traffic that was
never recorded. Whether the scores mean anything, whether the
namespace was enforced by the serving stack, and whether the
token counts were counted the same way on every surface are
stated limits no family here can measure: every template starts
from the same synthetic prefix, so agreement, arithmetic, and
capacity are all that is judged.

All data here is synthetic. No model was served and no cache was
read, and verdict counts say something about the decision rule,
nothing about real hit rates or real savings.

Run: python3 eval/run_prompt_cache_gate_eval.py [--json]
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

from fde_toolkit.prompt_cache_gate import (  # noqa: E402
    evaluate_prompt_cache_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_prompt_cache_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate with jittered record values."""
    inputs = copy.deepcopy(synthetic_prompt_cache_gate_inputs())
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


def family_model_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["model_digest"] = _digest(f"other-{i}")
    return inputs, "reject"


def family_tokenizer_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["tokenizer_digest"] = _digest(f"tok-{i}")
    return inputs, "reject"


def family_prefix_below_minimum_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["prefix_tokens"] = rng.choice(
        [256, 512, 768])
    return inputs, "reject"


def family_unaligned_tail_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["prefix_tokens"] = rng.choice(
        [3400, 3450, 3500])
    inputs["thresholds"]["max_unaligned_fraction"] = 0.01
    return inputs, "reject"


def family_ttl_ceiling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["ttl_seconds"] = rng.choice(
        [100000, 200000, 604800])
    for surface in inputs["surfaces"]:
        surface["max_ttl_seconds"] = 1000000
    return inputs, "reject"


def family_shared_cache_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["cache_isolation"] = "shared"
    return inputs, "reject"


def family_cached_price_no_saving_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["cached_input_price_per_1m"] = rng.choice(
        [3.0, 3.5, 4.0])
    return inputs, "reject"


def family_reads_below_break_even_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["expected_reads_per_write"] = rng.choice(
        [0, 0.1, 0.2])
    return inputs, "reject"


def family_surface_no_support_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["supports_prompt_caching"] = False
    return inputs, "reject"


def family_surface_prefix_room_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_prefix_tokens"] = rng.choice(
        [1024, 2048, 3072])
    return inputs, "reject"


def family_surface_ttl_room_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_ttl_seconds"] = rng.choice(
        [600, 1800, 3000])
    return inputs, "reject"


def family_surface_capacity_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["cache_capacity_tokens"] = rng.choice(
        [50000, 52000, 53000])
    return inputs, "reject"


def family_accounting_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["uncached_input_tokens"] += rng.choice(
        [10, 100, 256])
    return inputs, "reject"


def family_cached_past_aligned_prefix_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["cacheable_prefix_tokens"] = 3200
    record["cached_tokens"] = rng.choice([3100, 3200])
    record["uncached_input_tokens"] = (
        record["prompt_tokens"] - record["cached_tokens"])
    return inputs, "reject"


def family_cached_below_minimum_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["cacheable_prefix_tokens"] = 512
    record["cached_tokens"] = 512
    record["uncached_input_tokens"] = record["prompt_tokens"] - 512
    return inputs, "reject"


def family_other_namespace_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["cache_namespace"] = f"other-{i}"
    return inputs, "reject"


def family_expired_entry_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["prefix_age_seconds"] = rng.choice(
        [3601, 7200, 86400])
    return inputs, "reject"


def family_declared_cost_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_input_cost_usd"] *= rng.choice(
        [0.5, 0.8, 1.5])
    return inputs, "reject"


def family_declared_hit_rate_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_cache_hit_rate"] = rng.choice(
        [0.1, 0.95, 1.0])
    return inputs, "reject"


def family_low_hit_rate_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["cached_tokens"] = 256
        record["uncached_input_tokens"] = (
            record["prompt_tokens"] - 256)
        record["cache_write_tokens"] = 0
        record["candidate_input_cost_usd"] = round((
            256 * 0.3 + record["uncached_input_tokens"] * 3.0)
            / 1_000_000, 8)
    inputs["candidate"]["declared_cache_hit_rate"] = 0.06
    return inputs, "reject"


def family_no_savings_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["baseline_input_cost_usd"] = \
            record["candidate_input_cost_usd"]
    return inputs, "reject"


def family_quality_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_score"] = max(
            0.0, record["baseline_score"] - 0.1)
    return inputs, "reject"


def family_slice_collapse_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        if record["slice"] == "math":
            record["candidate_score"] = max(
                0.0, record["baseline_score"] - 0.1)
    return inputs, "reject"


def family_no_speedup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * rng.choice(
                [1.0, 1.05, 1.2]), 1)
    return inputs, "reject"


def family_output_blowup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_output_tokens"] = int(
            record["baseline_output_tokens"] * 1.5)
    return inputs, "reject"


def family_error_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_success"] = False
    return inputs, "reject"


def family_rollback_not_baseline_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_prefix_digest"] = _digest(
        f"rollback-{i}")
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_digest"] = _digest(
        f"record-{i}")
    return inputs, "reject"


def family_shared_plus_missing_namespace_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["cache_isolation"] = "shared"
    inputs["candidate"].pop("cache_namespace")
    return inputs, "reject"


def family_missing_namespace_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"].pop("cache_namespace")
    return inputs, "hold"


def family_unknown_isolation_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["cache_isolation"] = "best_effort"
    return inputs, "hold"


def family_missing_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"] = None
    return inputs, "hold"


def family_quality_straddle_hold(rng, i):
    inputs = base_inputs(rng)
    for index, record in enumerate(inputs["records"]):
        delta = 0.05 if index % 2 == 0 else -0.07
        record["candidate_score"] = round(min(1.0, max(0.0,
            record["baseline_score"] + delta)), 4)
    return inputs, "hold"


def family_thin_records_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["records"] = inputs["records"][:10]
    return inputs, "hold"


def family_unpinned_records_hold(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_version"] = "0.9.0"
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
    inputs["candidate"].pop("rollback_prefix_digest")
    return inputs, "hold"


def family_undeclared_slice_promote(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"]["required_slices"] = ["general", "code"]
    inputs["records"] = [r for r in inputs["records"]
                         if r["slice"] != "math"]
    return inputs, "promote"


FAMILIES = {
    "clean promote": family_clean_promote,
    "model digest mismatch reject":
        family_model_digest_mismatch_reject,
    "tokenizer mismatch reject": family_tokenizer_mismatch_reject,
    "prefix below minimum cacheable reject":
        family_prefix_below_minimum_reject,
    "unaligned tail reject": family_unaligned_tail_reject,
    "ttl ceiling reject": family_ttl_ceiling_reject,
    "shared cache multi tenant reject": family_shared_cache_reject,
    "cached price no saving reject":
        family_cached_price_no_saving_reject,
    "reads below break even reject":
        family_reads_below_break_even_reject,
    "surface no support reject": family_surface_no_support_reject,
    "surface prefix room reject":
        family_surface_prefix_room_reject,
    "surface ttl room reject": family_surface_ttl_room_reject,
    "surface capacity reject": family_surface_capacity_reject,
    "accounting mismatch reject":
        family_accounting_mismatch_reject,
    "cached past aligned prefix reject":
        family_cached_past_aligned_prefix_reject,
    "cached below minimum reject":
        family_cached_below_minimum_reject,
    "other namespace read reject": family_other_namespace_reject,
    "expired entry read reject": family_expired_entry_reject,
    "declared cost mismatch reject":
        family_declared_cost_mismatch_reject,
    "declared hit rate mismatch reject":
        family_declared_hit_rate_mismatch_reject,
    "low hit rate reject": family_low_hit_rate_reject,
    "no cost savings reject": family_no_savings_reject,
    "quality collapse reject": family_quality_collapse_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "no speedup reject": family_no_speedup_reject,
    "output blowup reject": family_output_blowup_reject,
    "error regression reject": family_error_regression_reject,
    "rollback not incumbent reject":
        family_rollback_not_baseline_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "shared plus missing namespace still reject":
        family_shared_plus_missing_namespace_reject,
    "missing namespace hold": family_missing_namespace_hold,
    "unknown isolation hold": family_unknown_isolation_hold,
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
            verdict = evaluate_prompt_cache_promotion(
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
        print(f"Prompt cache promotion eval (synthetic, "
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
              "decision rule, not real caches. No model was "
              "served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
