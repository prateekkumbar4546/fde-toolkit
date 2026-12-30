"""Seeded synthetic eval for the embedding promotion gate.

Builds candidate index inputs from synthetic templates with seeded
jitter, then checks the verdict for each scenario family: a clean
migration and a same model reindex promote, writer and reader skew
on model, dimension, normalization, and metric reject, an in-place
model swap under the incumbent version rejects, recall regression
overall and on one slice rejects, and missing, undersized,
duplicated, or unfinished evidence holds instead of promoting. One
family pins precedence: a confirmed skew rejects even when the
backfill is also incomplete. One family pins a documented limit: a
recall suite over easy queries promotes, because the gate judges
the evidence it is given and cannot audit whether the judged
queries resemble production queries.

All data here is synthetic. Verdict counts say something about the
decision rule, nothing about real indexes or real embeddings. The
probe vectors are random unit vectors at a toy dimension.

Run: python3 eval/run_embedding_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.embedding_gate import (  # noqa: E402
    evaluate_embedding_promotion,
)

SEED = 42
SCENARIOS = 40


def probe_vectors(rng: random.Random, n: int = 64,
                  dimension: int = 16) -> list:
    vectors = []
    for index in range(n):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
        norm = sum(value * value for value in raw) ** 0.5
        vectors.append({
            "id": f"syn-doc-{index:04d}",
            "vector": [round(value / norm, 6) for value in raw],
        })
    return vectors


def base_inputs(rng: random.Random) -> dict:
    candidate = {
        "index_name": "support-docs",
        "index_version": "12",
        "embedding_model": "embed-model-b",
        "dimension": 16,
        "normalization": "unit",
        "distance_metric": "cosine",
    }
    incumbent = {
        "index_name": "support-docs",
        "index_version": "11",
        "embedding_model": "embed-model-a",
        "dimension": 12,
        "normalization": "unit",
        "distance_metric": "cosine",
    }
    return {
        "candidate": candidate,
        "incumbent": incumbent,
        "writer": dict(candidate),
        "reader": dict(candidate),
        "recall_evidence": {
            "candidate_index_version": "12",
            "incumbent_index_version": "11",
            "candidate_embedding_model": "embed-model-b",
            "suites": [
                {
                    "suite": "synthetic-support-recall",
                    "k": 10,
                    "candidate": {"n": 600,
                                  "hits": 558 + rng.randint(-2, 2)},
                    "incumbent": {"n": 600,
                                  "hits": 540 + rng.randint(-2, 2)},
                },
                {
                    "suite": "synthetic-support-recall",
                    "k": 10,
                    "slice": "billing",
                    "candidate": {"n": 2000,
                                  "hits": 1860 + rng.randint(-10, 10)},
                    "incumbent": {"n": 2000,
                                  "hits": 1820 + rng.randint(-10, 10)},
                },
            ],
        },
        "coverage": {
            "indexed_documents": 9950 + rng.randint(-40, 40),
            "expected_documents": 10000,
            "stale_documents": 40 + rng.randint(-20, 20),
        },
        "probe_vectors": probe_vectors(rng),
        "rollback": dict(incumbent),
        "thresholds": {
            "required_suites": ["synthetic-support-recall"],
        },
    }


# Each family returns (inputs, expected_verdict).
def family_clean_migration_promotes(rng, i):
    return base_inputs(rng), "promote"


def family_same_model_reindex_promotes(rng, i):
    inputs = base_inputs(rng)
    for party in ("candidate", "writer", "reader"):
        inputs[party]["embedding_model"] = "embed-model-a"
        inputs[party]["dimension"] = 12
    inputs["recall_evidence"]["candidate_embedding_model"] = \
        "embed-model-a"
    inputs["probe_vectors"] = probe_vectors(rng, dimension=12)
    return inputs, "promote"


def family_reader_model_skew_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["reader"]["embedding_model"] = "embed-model-a"
    return inputs, "reject"


def family_writer_dimension_skew_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["writer"]["dimension"] = 12
    return inputs, "reject"


def family_reader_normalization_skew_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["reader"]["normalization"] = "none"
    return inputs, "reject"


def family_writer_metric_skew_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["writer"]["distance_metric"] = "dot_product"
    return inputs, "reject"


def family_in_place_mutation_rejects(rng, i):
    inputs = base_inputs(rng)
    for party in ("candidate", "writer", "reader"):
        inputs[party]["index_version"] = "11"
    inputs["recall_evidence"]["candidate_index_version"] = "11"
    inputs["rollback"]["index_version"] = "10"
    return inputs, "reject"


def family_recall_regression_rejects(rng, i):
    inputs = base_inputs(rng)
    suite = inputs["recall_evidence"]["suites"][0]
    suite["candidate"]["hits"] = 480 + rng.randint(-5, 5)
    return inputs, "reject"


def family_slice_collapse_rejects(rng, i):
    inputs = base_inputs(rng)
    suite = inputs["recall_evidence"]["suites"][1]
    suite["candidate"]["hits"] = 1700 + rng.randint(-10, 10)
    return inputs, "reject"


def family_straddling_recall_holds(rng, i):
    inputs = base_inputs(rng)
    suite = inputs["recall_evidence"]["suites"][0]
    suite["candidate"] = {"n": 400, "hits": 360 + rng.randint(-3, 3)}
    suite["incumbent"] = {"n": 400, "hits": 364 + rng.randint(-3, 3)}
    return inputs, "hold"


def family_missing_recall_evidence_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["recall_evidence"] = None
    return inputs, "hold"


def family_undersized_recall_holds(rng, i):
    inputs = base_inputs(rng)
    suite = inputs["recall_evidence"]["suites"][0]
    suite["candidate"] = {"n": 50, "hits": 47}
    suite["incumbent"] = {"n": 50, "hits": 45}
    return inputs, "hold"


def family_incomplete_backfill_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["coverage"]["indexed_documents"] = \
        9000 + rng.randint(-100, 100)
    return inputs, "hold"


def family_stale_fraction_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["coverage"]["stale_documents"] = 500 + rng.randint(-50, 50)
    return inputs, "hold"


def family_probe_norm_violation_rejects(rng, i):
    # Vectors stored raw while the identity claims unit length.
    inputs = base_inputs(rng)
    for item in inputs["probe_vectors"]:
        item["vector"] = [value * 2.0 for value in item["vector"]]
    return inputs, "reject"


def family_zero_vector_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["probe_vectors"][0]["vector"] = [0.0] * 16
    return inputs, "reject"


def family_probe_dimension_mismatch_rejects(rng, i):
    # Probe read from the incumbent index, not the candidate.
    inputs = base_inputs(rng)
    for item in inputs["probe_vectors"]:
        item["vector"] = item["vector"][:12]
    return inputs, "reject"


def family_missing_writer_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["writer"] = None
    return inputs, "hold"


def family_duplicate_suite_holds(rng, i):
    inputs = base_inputs(rng)
    suites = inputs["recall_evidence"]["suites"]
    suites.append(copy.deepcopy(suites[0]))
    return inputs, "hold"


def family_evidence_pin_mismatch_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["recall_evidence"]["candidate_index_version"] = "99"
    return inputs, "reject"


def family_missing_rollback_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["rollback"] = None
    return inputs, "hold"


def family_skew_plus_incomplete_backfill_rejects(rng, i):
    inputs = base_inputs(rng)
    inputs["reader"]["embedding_model"] = "embed-model-a"
    inputs["coverage"]["indexed_documents"] = 9000
    return inputs, "reject"


def family_wrong_suite_promotes(rng, i):
    # Documented limit: recall measured on easy queries that do not
    # resemble production traffic promotes. The gate judges the
    # evidence supplied, not the queries behind it.
    inputs = base_inputs(rng)
    inputs["recall_evidence"]["suites"] = [{
        "suite": "easy-queries",
        "k": 10,
        "candidate": {"n": 600, "hits": 595},
        "incumbent": {"n": 600, "hits": 540},
    }]
    inputs["thresholds"] = {}
    return inputs, "promote"


FAMILIES = {
    "clean migration promotes": family_clean_migration_promotes,
    "same model reindex promotes": family_same_model_reindex_promotes,
    "reader model skew rejects": family_reader_model_skew_rejects,
    "writer dimension skew rejects":
        family_writer_dimension_skew_rejects,
    "reader normalization skew rejects":
        family_reader_normalization_skew_rejects,
    "writer metric skew rejects": family_writer_metric_skew_rejects,
    "in-place mutation under incumbent version rejects":
        family_in_place_mutation_rejects,
    "recall regression rejects": family_recall_regression_rejects,
    "slice collapse under a passing headline rejects":
        family_slice_collapse_rejects,
    "recall interval straddling tolerance holds":
        family_straddling_recall_holds,
    "missing recall evidence holds":
        family_missing_recall_evidence_holds,
    "undersized recall evidence holds":
        family_undersized_recall_holds,
    "incomplete backfill holds": family_incomplete_backfill_holds,
    "stale fraction above cap holds": family_stale_fraction_holds,
    "probe norms violate unit claim, rejects":
        family_probe_norm_violation_rejects,
    "zero probe vector rejects": family_zero_vector_rejects,
    "probe dimension mismatch rejects":
        family_probe_dimension_mismatch_rejects,
    "missing writer declaration holds": family_missing_writer_holds,
    "duplicate recall suite holds": family_duplicate_suite_holds,
    "recall evidence pinned to another version rejects":
        family_evidence_pin_mismatch_rejects,
    "missing rollback target holds": family_missing_rollback_holds,
    "skew plus incomplete backfill still rejects":
        family_skew_plus_incomplete_backfill_rejects,
    "wrong recall suite promotes, documented limit":
        family_wrong_suite_promotes,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"promote": 0, "hold": 0, "reject": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_embedding_promotion(**inputs)["verdict"]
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
        print(f"Embedding gate eval (synthetic, seed {report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the decision "
              "rule, not real indexes.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
