"""Seeded synthetic eval for the inference budget gate.

Builds per task candidate records from synthetic templates with
seeded jitter, then checks the verdict for each scenario family: a
clean candidate sits within budget, clear blowouts on cost, tail
latency, cache hit rate, and success rate go over budget, and the
families that justify the statistical guardrail hold instead of
guessing. In one, cost per successful task is bimodal with its mean
on the budget, so the interval straddles it and a point estimate
comparison would flip a coin. Missing cache fields, unpriced
records, duplicate task ids, an undersized sample, and a run with
no budgets configured also hold.

All data here is synthetic, including the price table. Verdict
counts say something about the decision rule, nothing about real
deployments, real models, or real prices.

Run: python3 eval/run_inference_budget_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.inference_budget import evaluate_inference_budget  # noqa: E402

SEED = 42
SCENARIOS = 40
PRICING = {"input_per_1m": 0.80, "cached_input_per_1m": 0.20,
           "output_per_1m": 4.00}
BUDGETS = {
    "max_cost_per_successful_task_usd": 0.006,
    "max_p95_latency_ms": 2200.0,
    "max_mean_total_tokens": 3800.0,
    "max_mean_output_tokens": 500.0,
    "min_kv_cache_hit_rate": 0.55,
    "min_success_rate": 0.95,
    "min_records": 200,
}


def synthetic_records(rng: random.Random, n: int = 400) -> list[dict]:
    """Clean candidate records: long cached prefix, short output.

    Failures are a fixed 1 in 100 pattern rather than a coin flip,
    so the clean family tests the decision rule, not sampling luck
    on the success floor.
    """
    records = []
    for i in range(n):
        input_tokens = int(rng.uniform(2400, 3600))
        records.append({
            "task_id": f"syn-{i:04d}",
            "success": i % 100 != 0,
            "latency_ms": round(rng.uniform(700, 1900), 1),
            "input_tokens": input_tokens,
            "output_tokens": int(rng.uniform(250, 550)),
            "cached_tokens": int(input_tokens * rng.uniform(0.62, 0.78)),
        })
    return records


# Each family returns (evaluate_inference_budget kwargs, expected).
def family_clean_within_budget(rng, i):
    return {"records": synthetic_records(rng), "thresholds": BUDGETS,
            "pricing": PRICING}, "within_budget"


def family_output_blowout_over_budget(rng, i):
    records = synthetic_records(rng)
    for record in records:
        record["output_tokens"] = int(record["output_tokens"]
                                      * rng.uniform(3.5, 4.5))
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "over_budget"


def family_latency_tail_over_budget(rng, i):
    records = synthetic_records(rng)
    for record in records:
        record["latency_ms"] = round(
            record["latency_ms"] * rng.uniform(1.8, 2.2), 1)
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "over_budget"


def family_cache_collapse_over_budget(rng, i):
    records = synthetic_records(rng)
    for record in records:
        record["cached_tokens"] = int(
            record["input_tokens"] * rng.uniform(0.05, 0.15))
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "over_budget"


def family_cheap_failures_over_budget(rng, i):
    # Cheap because it fails: cost passes, the success floor does not.
    records = synthetic_records(rng)
    for record in records:
        record["success"] = rng.random() >= 0.30
        record["output_tokens"] = int(rng.uniform(20, 60))
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "over_budget"


def family_bimodal_cost_at_budget_holds(rng, i):
    # Half the tasks cost almost nothing, half cost double the
    # budget: the mean sits on the budget and the interval straddles
    # it. A point estimate comparison would flip a coin.
    records = synthetic_records(rng, n=200)
    for index, record in enumerate(records):
        record["success"] = True
        record["cost_usd"] = round(
            (0.001 if index % 2 == 0 else 0.011)
            + rng.uniform(-0.0002, 0.0002), 6)
    budgets = {**BUDGETS, "max_cost_per_successful_task_usd": 0.006}
    return {"records": records, "thresholds": budgets,
            "pricing": PRICING}, "hold"


def family_missing_cache_fields_hold(rng, i):
    records = synthetic_records(rng)
    for record in records:
        del record["cached_tokens"]
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "hold"


def family_unpriced_records_hold(rng, i):
    return {"records": synthetic_records(rng), "thresholds": BUDGETS,
            "pricing": None}, "hold"


def family_duplicate_task_ids_hold(rng, i):
    records = synthetic_records(rng)
    records.append(copy.deepcopy(records[0]))
    return {"records": records, "thresholds": BUDGETS,
            "pricing": PRICING}, "hold"


def family_no_budgets_hold(rng, i):
    return {"records": synthetic_records(rng),
            "thresholds": {"min_records": 200},
            "pricing": PRICING}, "hold"


def family_undersized_hold(rng, i):
    return {"records": synthetic_records(rng, n=80),
            "thresholds": BUDGETS, "pricing": PRICING}, "hold"


FAMILIES = {
    "clean candidate within budget": family_clean_within_budget,
    "output token blowout over budget": family_output_blowout_over_budget,
    "latency tail blowout over budget": family_latency_tail_over_budget,
    "KV cache collapse over budget": family_cache_collapse_over_budget,
    "cheap failures over budget": family_cheap_failures_over_budget,
    "bimodal cost at the budget holds":
        family_bimodal_cost_at_budget_holds,
    "missing cache fields hold": family_missing_cache_fields_hold,
    "unpriced records hold": family_unpriced_records_hold,
    "duplicate task ids hold": family_duplicate_task_ids_hold,
    "no budgets configured holds": family_no_budgets_hold,
    "undersized sample holds": family_undersized_hold,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"within_budget": 0, "hold": 0, "over_budget": 0}
        correct = 0
        for i in range(scenarios):
            kwargs, expected = family(rng, i)
            verdict = evaluate_inference_budget(**kwargs)["verdict"]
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
        print(f"inference budget gate eval (synthetic, seed "
              f"{report['seed']}, {report['scenarios_per_family']} "
              f"scenarios per family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the decision "
              "rule, not real traffic.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
