"""Seeded synthetic eval for the scheduler promotion gate.

Builds candidate and incumbent scheduler identities, serving
surfaces, and paired records from synthetic templates with
seeded jitter, then checks the verdict for each scenario
family: a clean candidate configuration promotes, measured
violations (model, tokenizer, or context length mismatch, a
token budget below the sequence cap or below the longest
unchunked prompt, a prefill chunk that starves decode, memory
arithmetic with no room for the KV cache or a declared capacity
or block count the bytes do not imply, a watermark or memory
fraction past its ceiling, overcommit past its ceiling, swap
space below one full length sequence, priority aging past its
ceiling, a surface without support, sequence or token budget
room, block size support, or GPU memory, peak measurements past
the caps they claim to run under, resident state the blocks
cannot hold, queue wait past time to first token, a declared
throughput gain the records do not support, no throughput gain,
latency, slice latency, time to first token, or queue wait
regression, a preemption storm, quality or slice collapse,
output length or error rate regression, a rollback configuration
that is not the incumbent, a record digest mismatch) reject, and
missing, stale, unpinned, duplicated, or thin evidence holds
instead of reading as promotion. Two families pin the interval
rule: a quality difference straddling the margin holds, and a
slice latency starvation rejects even when the overall latency
ratio stays inside its bound. One family pins precedence: a
prefill chunk that starves decode rejects even when priority
aging is also missing. One family pins a documented limit: a
slice nobody declared or required promotes, because the gate
judges the declared slices and cannot see traffic that was
never recorded. Whether the caps were enforced by the serving
stack, whether the KV bytes per token describe the loaded
attention layout, and whether the load shape covers production
traffic are stated limits no family here can measure: every
template starts from the same synthetic configuration, so
agreement, arithmetic, and capacity are all that is judged.

All data here is synthetic. No model was served and no
scheduler ran, and verdict counts say something about the
decision rule, nothing about real throughput or real latency.

Run: python3 eval/run_scheduler_gate_eval.py [--json]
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

from fde_toolkit.scheduler_gate import (  # noqa: E402
    evaluate_scheduler_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_scheduler_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic candidate with jittered record values."""
    inputs = copy.deepcopy(synthetic_scheduler_gate_inputs())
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


def family_context_length_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["baseline"]["max_model_len"] = rng.choice(
        [2048, 4096, 16384])
    return inputs, "reject"


def family_budget_below_sequence_cap_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["max_num_seqs"] = rng.choice(
        [16384, 32768])
    for surface in inputs["surfaces"]:
        surface["max_num_seqs_supported"] = 65536
    return inputs, "reject"


def family_unchunked_prompt_past_budget_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["chunked_prefill"] = False
    inputs["candidate"]["max_num_batched_tokens"] = rng.choice(
        [2048, 4096])
    return inputs, "reject"


def family_prefill_chunk_starves_decode_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["max_prefill_tokens_per_step"] = \
        rng.choice([8000, 8192, 16384])
    return inputs, "reject"


def family_no_kv_room_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["model_weights_bytes"] = rng.choice(
        [70_000_000_000, 72_000_000_000])
    return inputs, "reject"


def family_declared_capacity_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_kv_capacity_tokens"] = \
        rng.choice([300000, 500000, 1000000])
    return inputs, "reject"


def family_declared_blocks_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_num_gpu_blocks"] = rng.choice(
        [20000, 30000, 49600])
    return inputs, "reject"


def family_watermark_ceiling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["watermark_fraction"] = rng.choice(
        [0.2, 0.5])
    return inputs, "reject"


def family_overcommit_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["p95_sequence_tokens"] = rng.choice(
        [4096, 6144, 8192])
    return inputs, "reject"


def family_swap_space_too_small_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["preemption_mode"] = "swap"
    inputs["candidate"]["swap_space_bytes"] = rng.choice(
        [0, 100_000_000, 500_000_000])
    return inputs, "reject"


def family_priority_aging_ceiling_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scheduling_policy"] = "priority"
    inputs["candidate"]["priority_aging_seconds"] = rng.choice(
        [600, 3600])
    return inputs, "reject"


def family_surface_no_support_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["supports_continuous_batching"] = False
    return inputs, "reject"


def family_surface_sequence_cap_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_num_seqs_supported"] = rng.choice(
        [64, 128, 255])
    return inputs, "reject"


def family_surface_token_budget_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_num_batched_tokens_supported"] = \
        rng.choice([2048, 4096])
    return inputs, "reject"


def family_surface_block_size_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["supported_block_sizes"] = [8, 32]
    return inputs, "reject"


def family_surface_gpu_too_small_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["gpu_memory_bytes"] = rng.choice(
        [24_000_000_000, 40_000_000_000])
    return inputs, "reject"


def family_peak_seqs_past_cap_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["peak_running_seqs"] = rng.choice(
        [257, 300, 512])
    return inputs, "reject"


def family_peak_batched_past_budget_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["peak_batched_tokens"] = rng.choice(
        [8193, 9000, 16384])
    return inputs, "reject"


def family_resident_past_capacity_reject(rng, i):
    inputs = base_inputs(rng)
    record = inputs["records"][0]
    record["peak_kv_resident_tokens"] = 395000
    record["peak_kv_blocks"] = 24700
    return inputs, "reject"


def family_blocks_cannot_hold_resident_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["peak_kv_blocks"] = rng.choice(
        [100, 1000, 5000])
    return inputs, "reject"


def family_queue_wait_past_ttft_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_queue_wait_ms"] = rng.choice(
        [1000, 9999])
    return inputs, "reject"


def family_declared_gain_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["declared_throughput_gain_fraction"] = \
        rng.choice([0.0, 0.9, 2.0])
    return inputs, "reject"


def family_no_throughput_gain_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_throughput_tokens_per_second"] = round(
            record["baseline_throughput_tokens_per_second"]
            * rng.choice([0.9, 1.0, 1.02]), 1)
    inputs["candidate"]["declared_throughput_gain_fraction"] = 0.0
    return inputs, "reject"


def family_latency_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * rng.choice(
                [1.2, 1.5]), 1)
    return inputs, "reject"


def family_slice_starvation_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        factor = 1.15 if record["slice"] == "math" else 0.7
        record["candidate_latency_ms"] = round(
            record["baseline_latency_ms"] * factor, 1)
    return inputs, "reject"


def family_ttft_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_ttft_ms"] = round(
            record["baseline_ttft_ms"] * rng.choice([1.2, 1.5]), 1)
        record["candidate_queue_wait_ms"] = 10
    return inputs, "reject"


def family_queue_wait_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_queue_wait_ms"] = round(
            record["baseline_queue_wait_ms"] * rng.choice(
                [1.5, 2.0]), 1)
    return inputs, "reject"


def family_preemption_storm_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["preemptions"] = rng.choice([1, 3, 5])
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


def family_output_blowup_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_output_tokens"] = int(
            record["baseline_output_tokens"] * 1.5)
        record["prompt_tokens"] = 1024
    return inputs, "reject"


def family_error_regression_reject(rng, i):
    inputs = base_inputs(rng)
    for record in inputs["records"]:
        record["candidate_success"] = False
    return inputs, "reject"


def family_rollback_not_baseline_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["rollback_config_digest"] = _digest(
        f"rollback-{i}")
    return inputs, "reject"


def family_record_digest_mismatch_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["records"][0]["candidate_digest"] = _digest(
        f"record-{i}")
    return inputs, "reject"


def family_starving_chunk_plus_missing_aging_reject(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scheduling_policy"] = "priority"
    inputs["candidate"]["max_prefill_tokens_per_step"] = 8000
    return inputs, "reject"


def family_missing_aging_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scheduling_policy"] = "priority"
    return inputs, "hold"


def family_unknown_policy_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["candidate"]["scheduling_policy"] = "shortest_first"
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
    inputs["candidate"].pop("rollback_config_digest")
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
    "context length mismatch reject":
        family_context_length_mismatch_reject,
    "budget below sequence cap reject":
        family_budget_below_sequence_cap_reject,
    "unchunked prompt past budget reject":
        family_unchunked_prompt_past_budget_reject,
    "prefill chunk starves decode reject":
        family_prefill_chunk_starves_decode_reject,
    "no kv room reject": family_no_kv_room_reject,
    "declared capacity mismatch reject":
        family_declared_capacity_mismatch_reject,
    "declared blocks mismatch reject":
        family_declared_blocks_mismatch_reject,
    "watermark ceiling reject": family_watermark_ceiling_reject,
    "overcommit reject": family_overcommit_reject,
    "swap space too small reject":
        family_swap_space_too_small_reject,
    "priority aging ceiling reject":
        family_priority_aging_ceiling_reject,
    "surface no support reject": family_surface_no_support_reject,
    "surface sequence cap reject":
        family_surface_sequence_cap_reject,
    "surface token budget reject":
        family_surface_token_budget_reject,
    "surface block size reject": family_surface_block_size_reject,
    "surface gpu too small reject":
        family_surface_gpu_too_small_reject,
    "peak seqs past cap reject": family_peak_seqs_past_cap_reject,
    "peak batched past budget reject":
        family_peak_batched_past_budget_reject,
    "resident past capacity reject":
        family_resident_past_capacity_reject,
    "blocks cannot hold resident reject":
        family_blocks_cannot_hold_resident_reject,
    "queue wait past ttft reject":
        family_queue_wait_past_ttft_reject,
    "declared gain mismatch reject":
        family_declared_gain_mismatch_reject,
    "no throughput gain reject": family_no_throughput_gain_reject,
    "latency regression reject": family_latency_regression_reject,
    "slice starvation reject": family_slice_starvation_reject,
    "ttft regression reject": family_ttft_regression_reject,
    "queue wait regression reject":
        family_queue_wait_regression_reject,
    "preemption storm reject": family_preemption_storm_reject,
    "quality collapse reject": family_quality_collapse_reject,
    "slice collapse reject": family_slice_collapse_reject,
    "output blowup reject": family_output_blowup_reject,
    "error regression reject": family_error_regression_reject,
    "rollback not incumbent reject":
        family_rollback_not_baseline_reject,
    "record digest mismatch reject":
        family_record_digest_mismatch_reject,
    "starving chunk plus missing aging still reject":
        family_starving_chunk_plus_missing_aging_reject,
    "missing aging hold": family_missing_aging_hold,
    "unknown policy hold": family_unknown_policy_hold,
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
            verdict = evaluate_scheduler_promotion(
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
        print(f"Scheduler promotion eval (synthetic, "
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
              "decision rule, not real schedulers. No model was "
              "served.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
