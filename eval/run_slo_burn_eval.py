"""Seeded synthetic eval for the SLO burn gate.

Builds burn windows from synthetic templates with seeded jitter,
then checks the verdict for each scenario family: healthy windows
stay within budget, confirmed fast and slow burns alert, and
missing, undersized, duplicated, or inconsistent evidence holds
instead of reading as health. Two families pin the interval rule:
a point estimate on the slow threshold with a wide interval holds,
and a severe burn on an undersized window holds rather than
alerting on noise. One family pins precedence the other way: a
confirmed fast burn alerts even when another window is broken.
One family pins a documented limit: a bad event definition that
counts the wrong events burns calmly, because the gate judges the
counts it is given and cannot audit what a bad event means.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real services or real traffic.

Run: python3 eval/run_slo_burn_eval.py [--json]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.slo_burn import evaluate_slo_burn  # noqa: E402

SEED = 42
SCENARIOS = 40


def healthy_windows(rng: random.Random) -> list:
    """Three calm windows at a 99.9 percent SLO, burn under 1."""
    return [
        {"name": "1h", "window_hours": 1, "total_events": 20000,
         "bad_events": rng.randint(4, 12)},
        {"name": "6h", "window_hours": 6, "total_events": 120000,
         "bad_events": rng.randint(36, 84)},
        {"name": "24h", "window_hours": 24, "total_events": 480000,
         "bad_events": rng.randint(144, 288)},
    ]


def base_inputs(rng: random.Random) -> dict:
    return {
        "windows": healthy_windows(rng),
        "thresholds": {"required_window_names": ["1h", "6h", "24h"]},
        "budget_remaining_fraction": round(rng.uniform(0.5, 0.9), 3),
    }


# Each family returns (inputs, expected_verdict).
def family_healthy_within_budget(rng, i):
    return base_inputs(rng), "within_budget"


def family_fast_burn_alerts(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][0]["bad_events"] = rng.randint(360, 480)
    return inputs, "alert"


def family_slow_burn_alerts(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][1]["bad_events"] = rng.randint(540, 720)
    return inputs, "alert"


def family_straddling_interval_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][0] = {
        "name": "1h", "window_hours": 1, "total_events": 2000,
        "bad_events": rng.randint(5, 7)}
    return inputs, "hold"


def family_undersized_severe_burn_holds(rng, i):
    # Half the events bad, but only a handful of events: the sample
    # is too small to alert on.
    inputs = base_inputs(rng)
    total = rng.randint(20, 80)
    inputs["windows"][0] = {
        "name": "1h", "window_hours": 1, "total_events": total,
        "bad_events": total // 2}
    return inputs, "hold"


def family_missing_required_window_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["windows"][0]
    return inputs, "hold"


def family_duplicate_window_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"].append(dict(inputs["windows"][0]))
    return inputs, "hold"


def family_inconsistent_counts_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][0]["good_events"] = (
        inputs["windows"][0]["total_events"]
        - inputs["windows"][0]["bad_events"] - rng.randint(1, 50))
    return inputs, "hold"


def family_unknown_field_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][0]["bad_event"] = inputs["windows"][0]["bad_events"]
    return inputs, "hold"


def family_exhausted_budget_alerts(rng, i):
    inputs = base_inputs(rng)
    inputs["budget_remaining_fraction"] = 0.0
    return inputs, "alert"


def family_invalid_remaining_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["budget_remaining_fraction"] = rng.uniform(1.1, 2.0)
    return inputs, "hold"


def family_fast_burn_plus_broken_window_alerts(rng, i):
    inputs = base_inputs(rng)
    inputs["windows"][0]["bad_events"] = rng.randint(360, 480)
    inputs["windows"][1]["total_events"] = 10
    inputs["windows"][1]["bad_events"] = 0
    return inputs, "alert"


def family_wrong_bad_event_definition_within_budget(rng, i):
    # Documented limit: if bad events are defined so narrowly that
    # real failures never count, the windows look calm and the gate
    # says within budget. It judges counts, not definitions.
    inputs = base_inputs(rng)
    for row in inputs["windows"]:
        row["bad_events"] = 0
    return inputs, "within_budget"


FAMILIES = {
    "healthy windows within budget": family_healthy_within_budget,
    "fast burn alerts": family_fast_burn_alerts,
    "slow burn alerts": family_slow_burn_alerts,
    "interval straddling slow threshold holds":
        family_straddling_interval_holds,
    "undersized severe burn holds, no alert on noise":
        family_undersized_severe_burn_holds,
    "missing required window holds":
        family_missing_required_window_holds,
    "duplicate window holds": family_duplicate_window_holds,
    "inconsistent counts hold": family_inconsistent_counts_hold,
    "unknown field holds": family_unknown_field_holds,
    "exhausted budget alerts": family_exhausted_budget_alerts,
    "invalid remaining fraction holds":
        family_invalid_remaining_holds,
    "fast burn plus broken window still alerts":
        family_fast_burn_plus_broken_window_alerts,
    "wrong bad event definition within budget, documented limit":
        family_wrong_bad_event_definition_within_budget,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"within_budget": 0, "hold": 0, "alert": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_slo_burn(**inputs)["verdict"]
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
        print(f"SLO burn eval (synthetic, seed {report['seed']}, "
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
