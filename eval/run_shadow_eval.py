"""Seeded synthetic eval for the shadow mode comparison.

Builds paired baseline and candidate records from synthetic templates
with seeded jitter, then checks the verdict for each scenario family:
a clean candidate advances, clear regressions reject, and the two
families that justify the statistical guardrail hold instead of
guessing. In one, the error point estimate sits inside the margin
but its confidence interval straddles it, so a point estimate
comparison would advance on noise. In the other, the point estimate
sits beyond the margin but the interval still straddles it, so a
point estimate comparison would reject on noise. Shadow traffic is
cheap, so both hold for more pairs. Broken joins (duplicates, low
match rate), missing quality, partial cost coverage, and undersized
samples also hold.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real deployments or real traffic.

Run: python3 eval/run_shadow_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.shadow import evaluate_shadow  # noqa: E402

SEED = 42
SCENARIOS = 40


def synthetic_pairs(rng: random.Random, n: int = 600) -> list[dict]:
    """Clean paired records: candidate a little better on every axis."""
    pairs = []
    for i in range(n):
        latency = rng.uniform(900, 2600)
        quality = min(0.99, max(0.55, rng.gauss(0.88, 0.06)))
        is_error = rng.random() < 0.02
        pairs.append({
            "request_id": f"syn-{i:04d}",
            "baseline": {
                "error": is_error,
                "latency_ms": round(latency, 1),
                "cost_usd": round(rng.uniform(0.004, 0.009), 6),
                "quality": round(quality, 4),
            },
            "candidate": {
                "error": is_error,
                "latency_ms": round(latency * rng.uniform(0.90, 0.99), 1),
                "cost_usd": round(rng.uniform(0.0038, 0.0085), 6),
                "quality": round(
                    min(0.99, quality + rng.uniform(0.0, 0.02)), 4),
            },
        })
    return pairs


def add_candidate_errors(rng, pairs, count):
    """Flip exactly ``count`` clean pairs to candidate only errors."""
    clean = [p for p in pairs if not p["baseline"]["error"]]
    for pair in rng.sample(clean, count):
        pair["candidate"]["error"] = True
    return pairs


# Each family returns (evaluate_shadow kwargs, expected_verdict).
def family_clean_advance(rng, i):
    return {"pairs": synthetic_pairs(rng)}, "advance"


def family_identical_advance(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        pair["candidate"] = copy.deepcopy(pair["baseline"])
    return {"pairs": pairs}, "advance"


def family_error_reject(rng, i):
    pairs = add_candidate_errors(rng, synthetic_pairs(rng), 48)
    return {"pairs": pairs}, "reject"


def family_error_point_inside_interval_straddles_hold(rng, i):
    # 1 extra error in 200 pairs: delta 0.005 inside the 0.01
    # margin, interval straddling it. Point estimates would advance.
    pairs = add_candidate_errors(rng, synthetic_pairs(rng, n=200), 1)
    return {"pairs": pairs}, "hold"


def family_error_point_beyond_interval_straddles_hold(rng, i):
    # 6 extra errors in 200 pairs: delta 0.03 beyond the 0.01
    # margin, interval straddling it. Point estimates would reject.
    pairs = add_candidate_errors(rng, synthetic_pairs(rng, n=200), 6)
    return {"pairs": pairs}, "hold"


def family_latency_reject(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        pair["candidate"]["latency_ms"] = round(
            pair["baseline"]["latency_ms"] * rng.uniform(1.55, 1.70), 1)
    return {"pairs": pairs}, "reject"


def family_latency_noisy_at_margin_hold(rng, i):
    pairs = synthetic_pairs(rng, n=400)
    for index, pair in enumerate(pairs):
        pair["baseline"]["latency_ms"] = 1000.0
        pair["candidate"]["latency_ms"] = (
            500.0 if index % 2 == 0 else 1900.0) + rng.uniform(-20, 20)
    return {"pairs": pairs}, "hold"


def family_cost_reject(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        pair["candidate"]["cost_usd"] = round(
            pair["baseline"]["cost_usd"] * rng.uniform(1.7, 1.9), 6)
    return {"pairs": pairs}, "reject"


def family_quality_reject(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        pair["candidate"]["quality"] = round(
            max(0.0, pair["baseline"]["quality"]
                - rng.uniform(0.09, 0.12)), 4)
    return {"pairs": pairs}, "reject"


def family_quality_small_drop_advance(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        pair["candidate"]["quality"] = round(
            max(0.0, pair["baseline"]["quality"]
                - rng.uniform(0.005, 0.015)), 4)
    return {"pairs": pairs}, "advance"


def family_missing_quality_hold(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs:
        del pair["candidate"]["quality"]
    return {"pairs": pairs}, "hold"


def family_partial_cost_coverage_hold(rng, i):
    pairs = synthetic_pairs(rng)
    for pair in pairs[:150]:
        del pair["candidate"]["cost_usd"]
    return {"pairs": pairs}, "hold"


def family_duplicate_ids_hold(rng, i):
    pairs = synthetic_pairs(rng)
    pairs.append(copy.deepcopy(pairs[0]))
    return {"pairs": pairs}, "hold"


def family_low_match_rate_hold(rng, i):
    pairs = synthetic_pairs(rng)
    baseline = [dict(p["baseline"], request_id=p["request_id"])
                for p in pairs]
    candidate = [dict(p["candidate"], request_id=p["request_id"])
                 for p in pairs[:450]]
    return {"baseline": baseline, "candidate": candidate}, "hold"


def family_undersized_hold(rng, i):
    return {"pairs": synthetic_pairs(rng, n=80)}, "hold"


FAMILIES = {
    "clean candidate advances": family_clean_advance,
    "identical candidate advances": family_identical_advance,
    "severe error regression rejects": family_error_reject,
    "error point inside margin, interval straddles, holds":
        family_error_point_inside_interval_straddles_hold,
    "error point beyond margin, interval straddles, holds":
        family_error_point_beyond_interval_straddles_hold,
    "latency regression rejects": family_latency_reject,
    "noisy latency at the margin holds":
        family_latency_noisy_at_margin_hold,
    "cost regression rejects": family_cost_reject,
    "quality drop rejects": family_quality_reject,
    "small quality drop advances": family_quality_small_drop_advance,
    "missing quality holds": family_missing_quality_hold,
    "partial cost coverage holds": family_partial_cost_coverage_hold,
    "duplicate request ids hold": family_duplicate_ids_hold,
    "low match rate holds": family_low_match_rate_hold,
    "undersized sample holds": family_undersized_hold,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"advance": 0, "hold": 0, "reject": 0}
        correct = 0
        for i in range(scenarios):
            kwargs, expected = family(rng, i)
            verdict = evaluate_shadow(**kwargs)["verdict"]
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
        print(f"shadow comparison eval (synthetic, seed {report['seed']}, "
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
