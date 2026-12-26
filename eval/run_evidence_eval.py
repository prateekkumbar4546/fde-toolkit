"""Seeded synthetic eval for gate evidence bundles.

Builds bundles from synthetic gate signals, then measures three
things: legitimate bundles verify (no false alarms, including after
key reordering and reformatting), post-hoc edits are detected, and
the known limit holds exactly where the docs say it does. An unsigned
bundle that is fully rebuilt from altered inputs is self-consistent
and verifies; that family is expected to go undetected and is
reported as a limit, not hidden. The same rebuild against a signed
bundle must be detected, because the forger does not hold the key.

All data here is synthetic templates with seeded jitter. Detection
rates say something about the mechanism, nothing about real
deployments or real attackers.

Run: python3 eval/run_evidence_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.evidence import (  # noqa: E402
    build_evidence_bundle,
    verify_evidence_bundle,
)

SEED = 42
SCENARIOS = 40
CREATED_AT = "2026-12-26T00:00:00+00:00"
KEY = "synthetic-eval-signing-key"
WRONG_KEY = "synthetic-eval-wrong-key"


def synthetic_signals(rng: random.Random, should_pass: bool) -> dict:
    """Gate inputs near the default thresholds, pass or fail by design."""
    jitter = lambda span: rng.uniform(-span, span)  # noqa: E731
    if should_pass:
        readiness_score = 0.90 + jitter(0.04)
        error_rate = 0.02 + abs(jitter(0.02))
        faithfulness = 0.88 + jitter(0.05)
    else:
        readiness_score = 0.70 + jitter(0.08)
        error_rate = 0.09 + abs(jitter(0.04))
        faithfulness = 0.65 + jitter(0.08)
    return {
        "readiness": {"score": round(readiness_score, 4), "blockers": []},
        "traces": {
            "n_traces": 200,
            "overall": {
                "n": 200,
                "error_rate": round(error_rate, 4),
                "latency_ms": {"p95": 1800.0 + jitter(400)},
                "cost_usd": {"priced_traces": 200, "unpriced_traces": 0},
            },
        },
        "rag": {
            "n_cases": 50,
            "retrieval": {"recall_at_k": {"5": 0.90 + jitter(0.04)}},
            "mean_faithfulness_score": round(faithfulness, 4),
            "mean_citation_coverage": 0.88 + jitter(0.05),
        },
    }


def make_bundle(rng: random.Random, index: int, signed: bool = False):
    signals = synthetic_signals(rng, should_pass=index % 2 == 0)
    bundle = build_evidence_bundle(
        **signals,
        metadata={"environment": "synthetic", "scenario": index},
        created_at=CREATED_AT,
        signing_key=KEY if signed else None,
    )
    return signals, bundle


def reversed_keys(value):
    if isinstance(value, dict):
        return {key: reversed_keys(value[key])
                for key in reversed(list(value))}
    if isinstance(value, list):
        return [reversed_keys(item) for item in value]
    return value


# Each family returns (bundle_to_verify, key_to_verify_with, expected_valid).
def family_unsigned_valid(rng, i):
    _, bundle = make_bundle(rng, i)
    return bundle, None, True


def family_reformatted(rng, i):
    _, bundle = make_bundle(rng, i)
    text = json.dumps(reversed_keys(bundle), indent=4)
    return json.loads(text), None, True


def family_signed_valid(rng, i):
    _, bundle = make_bundle(rng, i, signed=True)
    return bundle, KEY, True


def family_verdict_flip(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["gate"]["verdict"] = (
        "fail" if bundle["gate"]["verdict"] == "pass" else "pass")
    bundle["gate"]["passed"] = not bundle["gate"]["passed"]
    return bundle, None, False


def family_observed_edit(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    check = bundle["gate"]["checks"][0]
    check["observed"] = (check["observed"] or 0) + 0.01
    return bundle, None, False


def family_input_metric_edit(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["inputs"]["readiness"]["score"] = min(
        0.99, bundle["inputs"]["readiness"]["score"] + 0.05)
    return bundle, None, False


def family_threshold_loosen(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["thresholds"]["min_readiness_score"] -= 0.10
    return bundle, None, False


def family_section_delete(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    del bundle["inputs"]["rag"]
    return bundle, None, False


def family_metadata_edit(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["metadata"]["environment"] = "production"
    return bundle, None, False


def family_digest_replace(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["digests"]["gate"] = "0" * 64
    return bundle, None, False


def family_created_at_edit(rng, i):
    _, bundle = make_bundle(rng, i)
    bundle = copy.deepcopy(bundle)
    bundle["created_at"] = "2026-12-20T00:00:00+00:00"
    return bundle, None, False


def family_signed_input_edit(rng, i):
    _, bundle = make_bundle(rng, i, signed=True)
    bundle = copy.deepcopy(bundle)
    bundle["inputs"]["traces"]["overall"]["error_rate"] = 0.0
    return bundle, KEY, False


def family_wrong_key(rng, i):
    _, bundle = make_bundle(rng, i, signed=True)
    return bundle, WRONG_KEY, False


def family_signed_no_key(rng, i):
    _, bundle = make_bundle(rng, i, signed=True)
    return bundle, None, False


def _rebuilt_passing_bundle(rng, i, signing_key):
    """Forge: alter inputs until the gate passes, rebuild from scratch."""
    signals, _ = make_bundle(rng, i)
    signals = copy.deepcopy(signals)
    signals["readiness"]["score"] = 0.99
    signals["traces"]["overall"]["error_rate"] = 0.0
    signals["rag"]["mean_faithfulness_score"] = 0.99
    return build_evidence_bundle(
        **signals,
        metadata={"environment": "synthetic", "scenario": i},
        created_at=CREATED_AT,
        signing_key=signing_key,
    )


def family_full_rebuild_unsigned(rng, i):
    # Known limit: self-consistent, so it verifies. Expected valid.
    return _rebuilt_passing_bundle(rng, i, None), None, True


def family_full_rebuild_signed(rng, i):
    # Forger signs with a key they control; verifier holds the real key.
    forged = _rebuilt_passing_bundle(rng, i, WRONG_KEY)
    return forged, KEY, False


FAMILIES = {
    "legitimate: unsigned bundle": family_unsigned_valid,
    "legitimate: reformatted, keys reordered": family_reformatted,
    "legitimate: signed bundle, right key": family_signed_valid,
    "tamper: verdict flipped": family_verdict_flip,
    "tamper: observed value edited": family_observed_edit,
    "tamper: input metric edited": family_input_metric_edit,
    "tamper: threshold loosened": family_threshold_loosen,
    "tamper: input section deleted": family_section_delete,
    "tamper: metadata edited": family_metadata_edit,
    "tamper: section digest replaced": family_digest_replace,
    "tamper: created_at backdated": family_created_at_edit,
    "tamper: signed bundle input edited": family_signed_input_edit,
    "tamper: signed bundle, wrong key": family_wrong_key,
    "tamper: signed bundle, no key supplied": family_signed_no_key,
    "limit: full rebuild, unsigned (undetectable by design)":
        family_full_rebuild_unsigned,
    "tamper: full rebuild against signed bundle":
        family_full_rebuild_signed,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        correct = 0
        for i in range(scenarios):
            bundle, key, expected_valid = family(rng, i)
            report = verify_evidence_bundle(bundle, signing_key=key)
            if report["valid"] == expected_valid:
                correct += 1
        results[name] = {"correct": correct, "scenarios": scenarios}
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
        print(f"evidence bundle eval (synthetic, seed {report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per family)")
        for name, row in report["families"].items():
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  "as expected")
        print("The unsigned full-rebuild family is the documented limit: "
              "digests give integrity, the signature gives authenticity.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
