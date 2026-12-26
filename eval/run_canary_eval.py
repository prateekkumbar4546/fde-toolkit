"""Seeded synthetic eval for the canary rollout decision.

Builds baseline and canary summaries from synthetic templates with
seeded jitter, then checks the verdict for each scenario family:
a clean canary promotes, mild regressions hold, severe regressions
roll back, and missing or undersized evidence holds instead of
promoting. One family pins the precedence rule: a severe error
regression measured on an undersized canary sample holds rather
than rolling back, because a rollback verdict needs an adequate
sample. Another pins the opposite edge: a severe error regression
on an adequate sample rolls back even when the RAG evidence is
missing, since holding would keep a known-bad canary serving.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real deployments or real traffic.

Run: python3 eval/run_canary_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.canary import evaluate_canary  # noqa: E402

SEED = 42
SCENARIOS = 40


def synthetic_side(rng: random.Random, n_traces: int) -> dict:
    """One side shaped like summarize_traces and rag eval output."""
    jitter = lambda span: rng.uniform(-span, span)  # noqa: E731
    return {
        "traces": {
            "n_traces": n_traces,
            "overall": {
                "n": n_traces,
                "error_rate": round(0.02 + jitter(0.002), 4),
                "latency_ms": {"p95": 1800.0 + jitter(60)},
                "cost_usd": {
                    "mean": round(0.006 + jitter(0.0002), 6),
                    "priced_traces": n_traces,
                    "unpriced_traces": 0,
                },
            },
        },
        "rag": {
            "n_cases": 50,
            "retrieval": {
                "recall_at_k": {"5": round(0.90 + jitter(0.005), 4)}},
            "mean_faithfulness_score": round(0.90 + jitter(0.005), 4),
        },
    }


def make_pair(rng: random.Random):
    baseline = synthetic_side(rng, 2000)
    canary = synthetic_side(rng, 500)
    return baseline, canary


def overall(side: dict) -> dict:
    return side["traces"]["overall"]


# Each family returns (baseline, canary, expected_verdict).
def family_clean_promote(rng, i):
    baseline, canary = make_pair(rng)
    return baseline, canary, "promote"


def family_mild_error_hold(rng, i):
    baseline, canary = make_pair(rng)
    overall(canary)["error_rate"] = (
        overall(baseline)["error_rate"] + rng.uniform(0.015, 0.025))
    return baseline, canary, "hold"


def family_error_rollback(rng, i):
    baseline, canary = make_pair(rng)
    overall(canary)["error_rate"] = (
        overall(baseline)["error_rate"] + rng.uniform(0.05, 0.08))
    return baseline, canary, "rollback"


def family_latency_hold(rng, i):
    baseline, canary = make_pair(rng)
    overall(canary)["latency_ms"]["p95"] = (
        overall(baseline)["latency_ms"]["p95"] * rng.uniform(1.30, 1.40))
    return baseline, canary, "hold"


def family_latency_rollback(rng, i):
    baseline, canary = make_pair(rng)
    overall(canary)["latency_ms"]["p95"] = (
        overall(baseline)["latency_ms"]["p95"] * rng.uniform(1.70, 1.90))
    return baseline, canary, "rollback"


def family_cost_rollback(rng, i):
    baseline, canary = make_pair(rng)
    overall(canary)["cost_usd"]["mean"] = (
        overall(baseline)["cost_usd"]["mean"] * rng.uniform(1.70, 1.90))
    return baseline, canary, "rollback"


def family_faithfulness_rollback(rng, i):
    baseline, canary = make_pair(rng)
    canary["rag"]["mean_faithfulness_score"] = (
        baseline["rag"]["mean_faithfulness_score"]
        - rng.uniform(0.11, 0.14))
    return baseline, canary, "rollback"


def family_recall_hold(rng, i):
    baseline, canary = make_pair(rng)
    canary["rag"]["retrieval"]["recall_at_k"]["5"] = (
        baseline["rag"]["retrieval"]["recall_at_k"]["5"]
        - rng.uniform(0.045, 0.06))
    return baseline, canary, "hold"


def family_undersized_hold(rng, i):
    baseline, canary = make_pair(rng)
    canary = copy.deepcopy(canary)
    n = rng.randint(10, 50)
    canary["traces"]["n_traces"] = n
    overall(canary)["n"] = n
    overall(canary)["cost_usd"]["priced_traces"] = n
    return baseline, canary, "hold"


def family_undersized_severe_error_hold(rng, i):
    # A huge error delta on a tiny sample must not roll back: the
    # sample is too small to tell regression from noise.
    baseline, canary = make_pair(rng)
    canary = copy.deepcopy(canary)
    canary["traces"]["n_traces"] = 20
    overall(canary)["n"] = 20
    overall(canary)["cost_usd"]["priced_traces"] = 20
    overall(canary)["error_rate"] = (
        overall(baseline)["error_rate"] + rng.uniform(0.15, 0.25))
    return baseline, canary, "hold"


def family_missing_evidence_hold(rng, i):
    baseline, canary = make_pair(rng)
    if i % 2 == 0:
        del canary["rag"]
    else:
        del baseline["traces"]
    return baseline, canary, "hold"


def family_missing_rag_error_rollback(rng, i):
    # Missing RAG evidence holds its own guardrails, but a severe
    # error regression on an adequate trace sample still rolls back.
    baseline, canary = make_pair(rng)
    del canary["rag"]
    overall(canary)["error_rate"] = (
        overall(baseline)["error_rate"] + rng.uniform(0.05, 0.08))
    return baseline, canary, "rollback"


FAMILIES = {
    "clean canary promotes": family_clean_promote,
    "mild error regression holds": family_mild_error_hold,
    "severe error regression rolls back": family_error_rollback,
    "latency regression holds": family_latency_hold,
    "severe latency regression rolls back": family_latency_rollback,
    "severe cost regression rolls back": family_cost_rollback,
    "faithfulness drop rolls back": family_faithfulness_rollback,
    "recall drop holds": family_recall_hold,
    "undersized canary holds": family_undersized_hold,
    "undersized severe error holds, no rollback on noise":
        family_undersized_severe_error_hold,
    "missing evidence holds": family_missing_evidence_hold,
    "missing RAG plus severe error still rolls back":
        family_missing_rag_error_rollback,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"promote": 0, "hold": 0, "rollback": 0}
        correct = 0
        for i in range(scenarios):
            baseline, canary, expected = family(rng, i)
            verdict = evaluate_canary(
                baseline=baseline, canary=canary)["verdict"]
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
        print(f"canary rollout eval (synthetic, seed {report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per family)")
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
