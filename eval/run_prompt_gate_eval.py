"""Seeded synthetic eval for the prompt and config promotion gate.

Builds prompt promotion inputs from synthetic templates with seeded
jitter, then checks the verdict for each scenario family: a clean
candidate promotes; a regression beyond tolerance, evidence pinned
to an older version or a different digest, a rollback target that
is the candidate, and identity mismatches reject; and the families
that justify the guardrails hold instead of guessing, including an
interval straddling the tolerance, missing or undersized evidence,
a score with no interval, fabricated interval precision, and no
rollback target recorded. One family pins a documented limit: a
suite that measures the wrong thing still promotes, because the
gate judges the evidence attached, not whether the suite resembles
production traffic.

All data here is synthetic, including the content digests. Verdict
counts say something about the decision rule, nothing about real
prompts, configs, or eval suites.

Run: python3 eval/run_prompt_gate_eval.py [--json]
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

from fde_toolkit.prompt_gate import evaluate_prompt_promotion  # noqa: E402
from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_prompt_gate_inputs,
)

SEED = 42
SCENARIOS = 40


def _passes(rng: random.Random, n: int, rate: float) -> int:
    """Seeded pass count near a rate, normal approximation."""
    spread = (n * rate * (1.0 - rate)) ** 0.5
    return max(0, min(n, round(rng.gauss(n * rate, spread))))


def synthetic_inputs(rng: random.Random) -> dict:
    """Clean promotion inputs with seeded pass count jitter.

    Identities and pins come from the synthetic demo inputs; pass
    counts are redrawn per scenario so families test the decision
    rule, not one fixed sample. The candidate improves on both
    pass rate suites, so the clean family promotes.
    """
    data = copy.deepcopy(synthetic_prompt_gate_inputs())
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {"n": 600, "passes": _passes(rng, 600, 0.93)}
    suites[0]["incumbent"] = {"n": 600, "passes": _passes(rng, 600, 0.86)}
    suites[1]["candidate"] = {
        "n": 1000, "passes": _passes(rng, 1000, 0.99)}
    suites[1]["incumbent"] = {
        "n": 1000, "passes": _passes(rng, 1000, 0.96)}
    return data


# Each family returns (evaluate_prompt_promotion kwargs, expected).
def family_clean_promotes(rng, i):
    return synthetic_inputs(rng), "promote"


def family_clean_config_promotes(rng, i):
    data = synthetic_inputs(rng)
    for side in ("candidate", "incumbent", "rollback"):
        data[side]["kind"] = "config"
        data[side]["name"] = "support-routing-config"
    return data, "promote"


def family_regression_rejects(rng, i):
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {"n": 600, "passes": _passes(rng, 600, 0.75)}
    return data, "reject"


def family_error_rate_regression_rejects(rng, i):
    data = synthetic_inputs(rng)
    error = data["eval_evidence"]["suites"][2]
    error["candidate"] = {
        "n": 2000, "score": 0.060, "ci_low": 0.050,
        "ci_high": 0.070, "confidence": 0.95}
    return data, "reject"


def family_straddle_holds(rng, i):
    # Change near the tolerated drop on a small sample: the interval
    # straddles the tolerance.
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {
        "n": 200, "passes": 170 + rng.randint(-2, 2)}
    suites[0]["incumbent"] = {"n": 200, "passes": 172}
    return data, "hold"


def family_missing_evidence_holds(rng, i):
    data = synthetic_inputs(rng)
    data["eval_evidence"] = None
    return data, "hold"


def family_undersized_sample_holds(rng, i):
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {"n": 50, "passes": 49}
    return data, "hold"


def family_score_without_interval_holds(rng, i):
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {"n": 600, "score": 0.93}
    return data, "hold"


def family_fabricated_precision_holds(rng, i):
    # An interval far narrower than the sample supports.
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["candidate"] = {
        "n": 600, "score": 0.93, "ci_low": 0.9295,
        "ci_high": 0.9305, "confidence": 0.95}
    return data, "hold"


def family_low_confidence_interval_holds(rng, i):
    data = synthetic_inputs(rng)
    error = data["eval_evidence"]["suites"][2]
    error["candidate"]["confidence"] = 0.80
    return data, "hold"


def family_duplicate_suite_holds(rng, i):
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites.append(copy.deepcopy(suites[0]))
    return data, "hold"


def family_missing_required_suite_holds(rng, i):
    data = synthetic_inputs(rng)
    data["thresholds"]["required_suites"] = [
        "synthetic-support-eval", "synthetic-billing-eval"]
    return data, "hold"


def family_evidence_on_older_version_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["eval_evidence"]["candidate_version"] = "1.1.0"
    return data, "reject"


def family_evidence_digest_mismatch_rejects(rng, i):
    # Same version label, edited after the eval ran.
    data = synthetic_inputs(rng)
    data["eval_evidence"]["candidate_digest"] = hashlib.sha256(
        f"edited-{i}".encode("utf-8")).hexdigest()
    return data, "reject"


def family_unpinned_evidence_holds(rng, i):
    data = synthetic_inputs(rng)
    del data["eval_evidence"]["candidate_version"]
    return data, "hold"


def family_missing_rollback_holds(rng, i):
    data = synthetic_inputs(rng)
    data["rollback"] = None
    return data, "hold"


def family_rollback_without_digest_holds(rng, i):
    data = synthetic_inputs(rng)
    del data["rollback"]["content_digest"]
    return data, "hold"


def family_rollback_is_candidate_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["rollback"] = dict(data["candidate"])
    return data, "reject"


def family_same_digest_as_incumbent_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["candidate"]["content_digest"] = \
        data["incumbent"]["content_digest"]
    data["eval_evidence"]["candidate_digest"] = \
        data["incumbent"]["content_digest"]
    return data, "reject"


def family_version_not_increasing_rejects(rng, i):
    data = synthetic_inputs(rng)
    data["candidate"]["version"] = "1.0.0"
    data["eval_evidence"]["candidate_version"] = "1.0.0"
    data["rollback"]["version"] = "0.9.0"
    data["rollback"]["content_digest"] = hashlib.sha256(
        b"older").hexdigest()
    return data, "reject"


def family_wrong_suite_still_promotes(rng, i):
    # Documented limit: the gate judges the evidence attached. A
    # suite that does not resemble production traffic is invisible
    # to it, which is why required suites are the caller's call.
    data = synthetic_inputs(rng)
    suites = data["eval_evidence"]["suites"]
    suites[0]["suite"] = "synthetic-trivial-suite"
    data["thresholds"]["required_suites"] = ["synthetic-safety-eval"]
    return data, "promote"


FAMILIES = {
    "clean prompt promotes": family_clean_promotes,
    "clean config promotes": family_clean_config_promotes,
    "regression beyond tolerance rejects": family_regression_rejects,
    "error rate regression rejects":
        family_error_rate_regression_rejects,
    "interval straddling tolerance holds": family_straddle_holds,
    "missing evidence holds": family_missing_evidence_holds,
    "undersized sample holds": family_undersized_sample_holds,
    "score without interval holds":
        family_score_without_interval_holds,
    "fabricated interval precision holds":
        family_fabricated_precision_holds,
    "low confidence interval holds":
        family_low_confidence_interval_holds,
    "duplicate suite evidence holds": family_duplicate_suite_holds,
    "missing required suite holds":
        family_missing_required_suite_holds,
    "evidence on older version rejects":
        family_evidence_on_older_version_rejects,
    "evidence digest mismatch rejects":
        family_evidence_digest_mismatch_rejects,
    "unpinned evidence holds": family_unpinned_evidence_holds,
    "missing rollback holds": family_missing_rollback_holds,
    "rollback without digest holds":
        family_rollback_without_digest_holds,
    "rollback is candidate rejects":
        family_rollback_is_candidate_rejects,
    "same digest as incumbent rejects":
        family_same_digest_as_incumbent_rejects,
    "version not increasing rejects":
        family_version_not_increasing_rejects,
    "wrong suite still promotes (documented limit)":
        family_wrong_suite_still_promotes,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"promote": 0, "hold": 0, "reject": 0}
        correct = 0
        for i in range(scenarios):
            kwargs, expected = family(rng, i)
            verdict = evaluate_prompt_promotion(**kwargs)["verdict"]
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
        print(f"prompt promotion gate eval (synthetic, seed "
              f"{report['seed']}, {report['scenarios_per_family']} "
              f"scenarios per family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the decision "
              "rule, not real prompts or configs.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
