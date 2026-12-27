"""Seeded synthetic eval for the checkpoint promotion gate.

Builds fine-tuned checkpoint inputs from synthetic templates with
seeded jitter, then checks the verdict for each scenario family: a
clean checkpoint promotes; overall and slice regressions, leaked
eval cases (exact, embedded, shared id, shared group), and lineage
mismatches reject; and the families that justify the guardrails
hold instead of guessing, including an interval straddling the
regression margin and an eval run that loaded the baseline twice.
One family pins a documented limit: paraphrased contamination is
lexically invisible and promotes, which is why the module docs say
the text check catches copies and light edits, not rewrites.

All data here is synthetic, including the lineage digests. Verdict
counts say something about the decision rule, nothing about real
checkpoints, datasets, or training runs.

Run: python3 eval/run_checkpoint_gate_eval.py [--json]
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

from fde_toolkit.checkpoint_gate import (  # noqa: E402
    evaluate_checkpoint_promotion,
)
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_checkpoint_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def synthetic_inputs(rng: random.Random) -> dict:
    """Clean checkpoint inputs with seeded score jitter.

    Records and lineage come from the synthetic demo inputs; scores
    are redrawn per scenario so families test the decision rule,
    not one fixed sample. The candidate improves a little on every
    slice, so the clean family promotes.
    """
    data = copy.deepcopy(synthetic_checkpoint_gate_inputs(
        seed=rng.randrange(1_000_000)))
    for row in data["scores"]:
        baseline = min(0.98, max(0.45, rng.gauss(0.82, 0.07)))
        row["baseline_score"] = round(baseline, 4)
        row["candidate_score"] = round(min(
            0.99, max(0.45, baseline + rng.gauss(0.015, 0.03))), 4)
    return data


# Each family returns (evaluate_checkpoint_promotion kwargs, expected).
def family_clean_promotes(rng, i):
    return synthetic_inputs(rng), "promote"


def family_overall_regression_rejects(rng, i):
    data = synthetic_inputs(rng)
    for row in data["scores"]:
        row["candidate_score"] = round(
            max(0.05, row["baseline_score"] - rng.uniform(0.05, 0.08)), 4)
    return data, "reject"


def family_slice_collapse_rejects(rng, i):
    # Headline improves, billing collapses: forgetting ships unless
    # the slice check rejects it.
    data = synthetic_inputs(rng)
    for row in data["scores"]:
        delta = rng.uniform(-0.14, -0.10) if row["slice"] == "billing" \
            else rng.uniform(0.07, 0.11)
        row["candidate_score"] = round(min(
            0.99, max(0.05, row["baseline_score"] + delta)), 4)
    return data, "reject"


def family_straddle_holds(rng, i):
    # Mean change on the allowed regression, wide spread, small
    # eval set: the interval straddles the margin.
    data = synthetic_inputs(rng)
    data["scores"] = data["scores"][:100]
    data["eval_records"] = data["eval_records"][:100]
    for index, row in enumerate(data["scores"]):
        row["baseline_score"] = 0.80
        swing = rng.uniform(0.17, 0.21)
        row["candidate_score"] = round(
            0.80 - 0.01 + (swing if index % 2 == 0 else -swing), 4)
    data["thresholds"] = {}
    return data, "hold"


def family_exact_contamination_rejects(rng, i):
    data = synthetic_inputs(rng)
    for index in range(5):
        leaked = data["eval_records"][index]["text"]
        data["train_records"][index]["text"] = leaked.upper() + "!!!"
    return data, "reject"


def family_embedded_contamination_rejects(rng, i):
    data = synthetic_inputs(rng)
    filler = " ".join(f"filler{index}" for index in range(120))
    for index in range(3):
        leaked = data["eval_records"][index]["text"]
        data["train_records"][index]["text"] = \
            f"{filler} {leaked} {filler}"
    return data, "reject"


def family_shared_record_id_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["train_records"][0]["id"] = data["eval_records"][0]["id"]
    return data, "reject"


def family_group_leakage_rejects(rng, i):
    data = synthetic_inputs(rng)
    for index in range(4):
        data["train_records"][index]["group_id"] = \
            data["eval_records"][index]["group_id"]
    return data, "reject"


def family_tokenizer_mismatch_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["candidate"]["tokenizer_digest"] = hashlib.sha256(
        f"other-tokenizer-{i}".encode("utf-8")).hexdigest()
    return data, "reject"


def family_parent_mismatch_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["candidate"]["parent_checkpoint_id"] = f"other-parent-{i}"
    return data, "reject"


def family_missing_lineage_holds(rng, i):
    data = synthetic_inputs(rng)
    del data["candidate"]["training_run_id"]
    return data, "hold"


def family_undersized_eval_holds(rng, i):
    data = synthetic_inputs(rng)
    data["scores"] = data["scores"][:40]
    data["eval_records"] = data["eval_records"][:40]
    return data, "hold"


def family_missing_train_records_hold(rng, i):
    data = synthetic_inputs(rng)
    data["train_records"] = []
    return data, "hold"


def family_duplicate_case_ids_hold(rng, i):
    data = synthetic_inputs(rng)
    data["scores"].append(dict(data["scores"][0]))
    return data, "hold"


def family_baseline_loaded_twice_holds(rng, i):
    data = synthetic_inputs(rng)
    for row in data["scores"]:
        row["candidate_score"] = row["baseline_score"]
    return data, "hold"


def family_manifest_mismatch_holds(rng, i):
    data = synthetic_inputs(rng)
    data["candidate"]["train_record_count"] = 2000
    return data, "hold"


def family_missing_required_slice_holds(rng, i):
    data = synthetic_inputs(rng)
    data["thresholds"] = {
        **data["thresholds"],
        "required_slices": ["billing", "retention"]}
    return data, "hold"


def family_paraphrase_not_detected_promotes(rng, i):
    # Documented limit: a rewritten eval case is lexically
    # invisible to the text check.
    data = synthetic_inputs(rng)
    data["train_records"][0]["text"] = (
        "A rewritten version covering the same billing question "
        "with entirely different wording and structure throughout "
        "the whole passage from start to finish here.")
    return data, "promote"


FAMILIES = {
    "clean checkpoint promotes": family_clean_promotes,
    "overall regression rejects": family_overall_regression_rejects,
    "slice collapse rejects": family_slice_collapse_rejects,
    "interval straddling margin holds": family_straddle_holds,
    "exact contamination rejects": family_exact_contamination_rejects,
    "embedded contamination rejects":
        family_embedded_contamination_rejects,
    "shared record id rejects": family_shared_record_id_rejects,
    "group leakage rejects": family_group_leakage_rejects,
    "tokenizer mismatch rejects": family_tokenizer_mismatch_rejects,
    "parent mismatch rejects": family_parent_mismatch_rejects,
    "missing lineage holds": family_missing_lineage_holds,
    "undersized eval holds": family_undersized_eval_holds,
    "missing train records hold": family_missing_train_records_hold,
    "duplicate case ids hold": family_duplicate_case_ids_hold,
    "baseline loaded twice holds": family_baseline_loaded_twice_holds,
    "manifest mismatch holds": family_manifest_mismatch_holds,
    "missing required slice holds":
        family_missing_required_slice_holds,
    "paraphrase not detected promotes (documented limit)":
        family_paraphrase_not_detected_promotes,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"promote": 0, "hold": 0, "reject": 0}
        correct = 0
        for i in range(scenarios):
            kwargs, expected = family(rng, i)
            verdict = evaluate_checkpoint_promotion(**kwargs)["verdict"]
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
        print(f"checkpoint promotion gate eval (synthetic, seed "
              f"{report['seed']}, {report['scenarios_per_family']} "
              f"scenarios per family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the decision "
              "rule, not real checkpoints.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
