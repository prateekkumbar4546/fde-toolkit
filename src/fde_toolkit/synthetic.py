"""Deterministic synthetic data for the demo and the tests.

Everything produced here is synthetic: invented questions, documents,
prompts, and traces. It exists so the toolkit can be tried end to end
with no customer data and no API keys. Never report numbers computed
from this module as if they measured a real system.
"""

from __future__ import annotations

import hashlib
import math
import random

from .prompt_registry import EvalRun, PromptRegistry, PromptVersion
from .rag_eval import RagCase
from .traces import Trace

SYNTHETIC_LABEL = "SYNTHETIC DATA (invented for demo purposes, not a real system)"


def synthetic_rag_cases() -> list[RagCase]:
    """Four synthetic RAG cases, including two with planted flaws."""
    return [
        RagCase(
            case_id="syn-rag-1",
            question="How long is the refund window?",
            answer="The refund window is 30 days from purchase [policy-refunds].",
            retrieved_ids=["policy-refunds", "policy-shipping", "faq-general"],
            relevant_ids=["policy-refunds"],
            contexts=[
                "Refunds are available within 30 days from purchase with a receipt.",
                "Standard shipping takes 3 to 5 business days.",
                "Support is available on weekdays.",
            ],
        ),
        RagCase(
            case_id="syn-rag-2",
            question="What does the enterprise plan cost?",
            # Planted flaw: the 499 figure is not in any context.
            answer="The enterprise plan costs 499 dollars per month [pricing].",
            retrieved_ids=["pricing", "policy-refunds"],
            relevant_ids=["pricing"],
            contexts=[
                "The enterprise plan is priced per seat with annual billing.",
                "Refunds are available within 30 days from purchase.",
            ],
        ),
        RagCase(
            case_id="syn-rag-3",
            question="How do I reset my password?",
            # Planted flaws: no citation, and a citation to a missing source.
            answer=(
                "Open account settings and choose reset password. "
                "A reset link expires after 24 hours [missing-doc]."
            ),
            retrieved_ids=["faq-general", "account-help", "policy-shipping"],
            relevant_ids=["account-help"],
            contexts=[
                "Support is available on weekdays.",
                "To reset a password, open account settings and choose reset "
                "password. The reset link expires after 24 hours.",
                "Standard shipping takes 3 to 5 business days.",
            ],
        ),
        RagCase(
            case_id="syn-rag-4",
            question="Which regions have data residency?",
            answer=(
                "Data residency is available in the EU and US regions "
                "[security-overview]."
            ),
            retrieved_ids=["security-overview", "pricing"],
            relevant_ids=["security-overview"],
            contexts=[
                "Data residency is available in the EU and US regions for "
                "enterprise plans.",
                "The enterprise plan is priced per seat with annual billing.",
            ],
        ),
    ]


def synthetic_registry() -> PromptRegistry:
    """A registry with two versions of one prompt and evals for both."""
    registry = PromptRegistry()
    registry.register(
        PromptVersion(
            name="support-answer",
            version="1.0.0",
            template=(
                "Answer the question using the context.\n"
                "Context: {context}\nQuestion: {question}"
            ),
            description="Synthetic baseline prompt.",
            model_hint="model-a",
            tags=["synthetic"],
        )
    )
    registry.register(
        PromptVersion(
            name="support-answer",
            version="1.1.0",
            template=(
                "Answer the question using only the context. "
                "Cite every sentence with its source id in brackets. "
                "If the context does not answer the question, say so.\n"
                "Context: {context}\nQuestion: {question}"
            ),
            description="Synthetic candidate with citation instruction.",
            model_hint="model-a",
            tags=["synthetic"],
        )
    )
    registry.record_eval(
        EvalRun(
            prompt_name="support-answer",
            prompt_version="1.0.0",
            dataset="synthetic-support-eval",
            metrics={
                "recall_at_5": 0.82,
                "mrr": 0.71,
                "faithfulness": 0.78,
                "citation_coverage": 0.41,
                "p95_latency_ms": 2400.0,
            },
            n_cases=120,
            model="model-a",
            notes="Synthetic eval numbers.",
        )
    )
    registry.record_eval(
        EvalRun(
            prompt_name="support-answer",
            prompt_version="1.1.0",
            dataset="synthetic-support-eval",
            metrics={
                "recall_at_5": 0.82,
                "mrr": 0.71,
                "faithfulness": 0.88,
                "citation_coverage": 0.93,
                "p95_latency_ms": 2650.0,
            },
            n_cases=120,
            model="model-a",
            notes="Synthetic eval numbers.",
        )
    )
    return registry


def synthetic_traces(n: int = 60, seed: int = 0) -> list[Trace]:
    """Synthetic traces across two models and two prompt versions."""
    rng = random.Random(seed)
    traces: list[Trace] = []
    for index in range(n):
        model = "model-a" if index % 3 else "model-b"
        version = "1.1.0" if index % 2 else "1.0.0"
        is_error = rng.random() < 0.05
        traces.append(
            Trace(
                trace_id=f"syn-trace-{index:03d}",
                model=model,
                prompt_name="support-answer",
                prompt_version=version,
                operation="rag_answer",
                latency_ms=round(rng.uniform(600, 3200), 1),
                input_tokens=rng.randint(800, 2400),
                output_tokens=rng.randint(80, 420),
                status="error" if is_error else "ok",
                error_type="timeout" if is_error else "",
                timestamp="2026-01-01T00:00:00Z",
                metadata={"synthetic": True},
            )
        )
    return traces


# Illustrative prices only, for the synthetic demo. Replace with the
# current price list of the actual provider before using cost output.
SYNTHETIC_PRICING = {
    "model-a": {"input_per_1m": 3.0, "output_per_1m": 15.0},
    "model-b": {"input_per_1m": 0.8, "output_per_1m": 4.0},
}


def synthetic_readiness_answers() -> dict[str, str]:
    """A mostly-ready synthetic deployment with one blocker left."""
    return {
        "use_case_owner": "done",
        "success_metric": "done",
        "user_workflow": "done",
        "human_fallback": "partial",
        "data_access": "done",
        "data_quality": "done",
        "data_refresh": "partial",
        "pii_handling": "done",
        "eval_set": "done",
        "eval_thresholds": "done",
        "regression_gate": "partial",
        "failure_review": "done",
        "authn_authz": "done",
        "secrets": "done",
        "prompt_injection": "partial",
        "data_retention": "done",
        "timeouts_retries": "done",
        "rollback": "missing",
        "load_test": "partial",
        "vendor_fallback": "partial",
        "tracing": "done",
        "alerts": "done",
        "feedback_loop": "partial",
        "cost_model": "done",
        "budget_alert": "done",
        "runbook": "partial",
        "training": "partial",
        "handoff_owner": "done",
    }


def synthetic_canary_signals() -> dict:
    """Baseline and canary summaries for the demo, invented numbers.

    Shaped like ``summarize_traces`` and ``evaluate_rag_dataset``
    output so the canary decision reads them the same way it reads
    real summaries. The canary is slightly better on every guardrail,
    so the demo verdict is promote.
    """

    def side(n_traces, error_rate, p95, mean_cost, recall, faithfulness):
        return {
            "traces": {
                "n_traces": n_traces,
                "overall": {
                    "n": n_traces,
                    "error_rate": error_rate,
                    "latency_ms": {"p95": p95},
                    "cost_usd": {
                        "mean": mean_cost,
                        "priced_traces": n_traces,
                        "unpriced_traces": 0,
                    },
                },
            },
            "rag": {
                "n_cases": 50,
                "retrieval": {"recall_at_k": {"5": recall}},
                "mean_faithfulness_score": faithfulness,
            },
        }

    return {
        "baseline": side(2000, 0.020, 1800.0, 0.0060, 0.90, 0.90),
        "canary": side(500, 0.018, 1750.0, 0.0058, 0.91, 0.91),
    }


def synthetic_shadow_pairs(n: int = 400, seed: int = 7) -> list[dict]:
    """Paired baseline and candidate shadow records, invented numbers.

    The candidate is a little faster, a little cheaper, and scores a
    little higher on quality on the same requests, with the same
    error pattern, so the demo verdict is advance. Quality here is a
    made up 0 to 1 score standing in for a per request faithfulness
    or judge score.
    """
    rng = random.Random(seed)
    pairs = []
    for index in range(n):
        base_latency = rng.uniform(900, 2600)
        base_quality = min(0.99, max(0.55, rng.gauss(0.88, 0.06)))
        is_error = rng.random() < 0.02
        pairs.append({
            "request_id": f"syn-shadow-{index:04d}",
            "baseline": {
                "error": is_error,
                "latency_ms": round(base_latency, 1),
                "cost_usd": round(rng.uniform(0.004, 0.009), 6),
                "quality": round(base_quality, 4),
            },
            "candidate": {
                "error": is_error,
                "latency_ms": round(base_latency * rng.uniform(0.90, 0.99), 1),
                "cost_usd": round(rng.uniform(0.0038, 0.0085), 6),
                "quality": round(
                    min(0.99, base_quality + rng.uniform(0.0, 0.02)), 4),
            },
        })
    return pairs


SYNTHETIC_INFERENCE_PRICING = {
    "input_per_1m": 0.80,
    "cached_input_per_1m": 0.20,
    "output_per_1m": 4.00,
}


def synthetic_inference_records(n: int = 400, seed: int = 11) -> list[dict]:
    """Per task candidate records for the budget gate, invented numbers.

    A long shared prefix means most input tokens are served from the
    KV cache, output stays short, and about 2 percent of tasks fail,
    so the demo verdict is within budget under the synthetic budgets
    below. Prices are invented too; see SYNTHETIC_INFERENCE_PRICING.
    """
    rng = random.Random(seed)
    records = []
    for index in range(n):
        input_tokens = int(rng.uniform(2400, 3600))
        cached_tokens = int(input_tokens * rng.uniform(0.62, 0.78))
        records.append({
            "task_id": f"syn-task-{index:04d}",
            "model": "model-b",
            "success": rng.random() >= 0.02,
            "latency_ms": round(rng.uniform(700, 1900), 1),
            "input_tokens": input_tokens,
            "output_tokens": int(rng.uniform(250, 550)),
            "cached_tokens": cached_tokens,
        })
    return records


def synthetic_inference_thresholds() -> dict:
    """Budgets the synthetic candidate clears, invented numbers."""
    return {
        "max_cost_per_successful_task_usd": 0.006,
        "max_p95_latency_ms": 2200.0,
        "max_mean_total_tokens": 3800.0,
        "max_mean_output_tokens": 500.0,
        "min_kv_cache_hit_rate": 0.55,
        "min_success_rate": 0.95,
        "min_records": 200,
    }


def _synthetic_digest(label: str) -> str:
    return hashlib.sha256(
        f"synthetic-{label}".encode("utf-8")).hexdigest()


def synthetic_checkpoint_gate_inputs(
        n_train: int = 200, n_eval: int = 240,
        seed: int = 13) -> dict:
    """Checkpoint promotion inputs, invented lineage and records.

    The candidate improves a little overall and on every slice, its
    lineage points at the baseline with a matching tokenizer, and
    no eval record appears in training, so the demo verdict is
    promote. Record text is templated support prose with a unique
    reference code per record; digests are hashes of synthetic
    labels, not of any real dataset or checkpoint.
    """
    rng = random.Random(seed)
    topics = ("billing", "account", "howto")
    train_records = []
    for index in range(n_train):
        topic = topics[index % len(topics)]
        train_records.append({
            "id": f"syn-train-{index:04d}",
            "group_id": f"syn-train-doc-{index:04d}",
            "text": (
                f"Training example {index} for the {topic} queue "
                f"with reference code trainref{index} explains how "
                f"the {topic} workflow step {index % 17} is handled "
                f"for plan tier {index % 5} in region "
                f"{index % 9} with the standard checklist."),
        })
    eval_records = []
    scores = []
    for index in range(n_eval):
        topic = topics[index % len(topics)]
        case_id = f"syn-eval-{index:04d}"
        eval_records.append({
            "id": case_id,
            "group_id": f"syn-eval-doc-{index:04d}",
            "text": (
                f"Evaluation case {index} for the {topic} queue "
                f"with reference code evalref{index} asks how the "
                f"{topic} workflow step {index % 13} is handled "
                f"for plan tier {index % 4} in region "
                f"{index % 7} under the current policy."),
        })
        baseline = min(0.98, max(0.45, rng.gauss(0.82, 0.07)))
        candidate = min(
            0.99, max(0.45, baseline + rng.gauss(0.015, 0.03)))
        scores.append({
            "case_id": case_id,
            "slice": topic,
            "baseline_score": round(baseline, 4),
            "candidate_score": round(candidate, 4),
        })
    return {
        "candidate": {
            "checkpoint_id": "syn-checkpoint-candidate",
            "parent_checkpoint_id": "syn-checkpoint-baseline",
            "training_run_id": "syn-run-001",
            "dataset_digest": _synthetic_digest("training-data"),
            "config_digest": _synthetic_digest("training-config"),
            "tokenizer_digest": _synthetic_digest("tokenizer"),
            "eval_dataset_digest": _synthetic_digest("eval-data"),
            "step": 1200,
            "train_record_count": n_train,
        },
        "baseline": {
            "checkpoint_id": "syn-checkpoint-baseline",
            "tokenizer_digest": _synthetic_digest("tokenizer"),
        },
        "scores": scores,
        "train_records": train_records,
        "eval_records": eval_records,
        "thresholds": {
            "required_slices": list(topics),
            "min_candidate_score": 0.75,
        },
    }


def synthetic_prompt_gate_inputs() -> dict:
    """Prompt promotion inputs, invented identities and eval counts.

    The candidate improves on the support suite, holds the safety
    suite, and does not raise the error rate, with evidence pinned
    to the candidate and incumbent versions and the incumbent
    recorded as the rollback target, so the demo verdict is
    promote. Digests are hashes of synthetic labels, not of any
    real prompt.
    """
    candidate_digest = _synthetic_digest("support-answer-1.2.0")
    incumbent_digest = _synthetic_digest("support-answer-1.1.0")
    incumbent = {
        "kind": "prompt",
        "name": "support-answer",
        "version": "1.1.0",
        "content_digest": incumbent_digest,
        "model": "model-a",
    }
    return {
        "candidate": {
            "kind": "prompt",
            "name": "support-answer",
            "version": "1.2.0",
            "content_digest": candidate_digest,
            "model": "model-a",
        },
        "incumbent": incumbent,
        "eval_evidence": {
            "candidate_version": "1.2.0",
            "incumbent_version": "1.1.0",
            "candidate_digest": candidate_digest,
            "model": "model-a",
            "suites": [
                {
                    "suite": "synthetic-support-eval",
                    "metric": "pass_rate",
                    "candidate": {"n": 600, "passes": 558},
                    "incumbent": {"n": 600, "passes": 516},
                },
                {
                    "suite": "synthetic-safety-eval",
                    "metric": "pass_rate",
                    "candidate": {"n": 1000, "passes": 990},
                    "incumbent": {"n": 1000, "passes": 960},
                },
                {
                    "suite": "synthetic-support-eval",
                    "metric": "error_rate",
                    "candidate": {
                        "n": 2000, "score": 0.018,
                        "ci_low": 0.013, "ci_high": 0.023,
                        "confidence": 0.95,
                    },
                    "incumbent": {
                        "n": 2000, "score": 0.020,
                        "ci_low": 0.015, "ci_high": 0.025,
                        "confidence": 0.95,
                    },
                },
            ],
        },
        "rollback": dict(incumbent),
        "thresholds": {
            "max_regression": 0.01,
            "min_sample_size": 200,
            "required_suites": [
                "synthetic-support-eval", "synthetic-safety-eval"],
        },
    }


def synthetic_slo_burn_inputs() -> dict:
    """Synthetic burn windows for a healthy service at a 99.9 SLO."""
    return {
        "windows": [
            {"name": "1h", "window_hours": 1,
             "total_events": 20000, "bad_events": 8},
            {"name": "6h", "window_hours": 6,
             "total_events": 120000, "bad_events": 60},
            {"name": "24h", "window_hours": 24,
             "total_events": 480000, "bad_events": 192},
        ],
        "thresholds": {"required_window_names": ["1h", "6h", "24h"]},
        "budget_remaining_fraction": 0.72,
    }


def synthetic_embedding_gate_inputs(
        n_probe: int = 64, seed: int = 17) -> dict:
    """Embedding promotion inputs, invented index and vectors.

    The candidate moves to a new embedding model at a larger
    dimension, writer and reader both declare the candidate, the
    backfill is 99.5 percent complete with a small stale share,
    probe vectors are unit length at the declared dimension, and
    recall improves on the overall suite and holds on the billing
    slice, so the demo verdict is promote. Vectors are random unit
    vectors at a toy dimension, not embeddings of anything.
    """
    rng = random.Random(seed)
    dimension = 16
    probe_vectors = []
    for index in range(n_probe):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
        norm = sum(value * value for value in raw) ** 0.5
        probe_vectors.append({
            "id": f"syn-doc-{index:04d}",
            "vector": [round(value / norm, 6) for value in raw],
        })
    candidate = {
        "index_name": "support-docs",
        "index_version": "12",
        "embedding_model": "embed-model-b",
        "dimension": dimension,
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
                    "candidate": {"n": 600, "hits": 558},
                    "incumbent": {"n": 600, "hits": 540},
                },
                {
                    "suite": "synthetic-support-recall",
                    "k": 10,
                    "slice": "billing",
                    "candidate": {"n": 2000, "hits": 1860},
                    "incumbent": {"n": 2000, "hits": 1820},
                },
            ],
        },
        "coverage": {
            "indexed_documents": 9950,
            "expected_documents": 10000,
            "stale_documents": 40,
        },
        "probe_vectors": probe_vectors,
        "rollback": dict(incumbent),
        "thresholds": {
            "required_suites": ["synthetic-support-recall"],
        },
    }


def synthetic_rollback_gate_inputs() -> dict:
    """Rollback readiness inputs, invented model and rehearsal ledger.

    Six pinned rehearsals restore the incumbent from the candidate
    and all succeed, the slowest in 640 seconds inside the 900
    second budget, the latest two days before the evaluation time
    with every smoke check passing and no records lost. The
    candidate writes a reversible config change, a compensating
    cache format change with a verified compensation, and an
    irreversible schema change covered by a verified snapshot
    restore, so the demo verdict is ready. Digests are hashes of
    synthetic labels, not of any real model.
    """
    incumbent_digest = _synthetic_digest("support-model-1.4.0")
    incumbent = {
        "kind": "model",
        "name": "support-model",
        "version": "1.4.0",
        "digest": incumbent_digest,
    }
    smoke = [
        {"name": "health", "passed": True},
        {"name": "golden-answers", "passed": True},
        {"name": "index-reads", "passed": True},
        {"name": "tool-calls", "passed": True},
    ]
    rehearsals = []
    for index, (day, duration) in enumerate([
            (8, 512), (11, 588), (15, 640),
            (19, 545), (23, 601), (27, 573)]):
        rehearsals.append({
            "rehearsal_id": f"syn-rehearsal-{index + 1}",
            "from_version": "2.0.0",
            "to_version": "1.4.0",
            "environment": "production-like",
            "completed_at": f"2026-12-{day:02d}T09:00:00Z",
            "duration_seconds": duration,
            "outcome": "success",
            "smoke_checks": [dict(row) for row in smoke],
            "data_loss_records": 0,
        })
    return {
        "candidate": {
            "kind": "model",
            "name": "support-model",
            "version": "2.0.0",
            "digest": _synthetic_digest("support-model-2.0.0"),
        },
        "incumbent": incumbent,
        "rollback_target": {**incumbent, "artifact_available": True},
        "state_changes": [
            {"name": "serving-config", "kind": "config",
             "reversibility": "reversible"},
            {"name": "cache-format", "kind": "cache",
             "reversibility": "compensating",
             "compensation_verified": True},
            {"name": "conversation-schema", "kind": "schema",
             "reversibility": "irreversible",
             "compensation_verified": True},
        ],
        "rehearsals": rehearsals,
        "evaluated_at": "2026-12-29T09:00:00Z",
        "thresholds": {
            "required_smoke_checks": ["health", "golden-answers"],
            "required_state_changes": ["conversation-schema"],
            "required_environment": "production-like",
        },
    }


def synthetic_flag_gate_inputs() -> dict:
    """Flag readiness inputs, invented flag, surfaces, and drills.

    Six pinned drills flip the flag to the safe state and all
    succeed, the slowest propagating in 118 seconds inside the
    300 second budget, the latest two days before the evaluation
    time observing the safe state on every declared surface. The
    surfaces read the flag dynamically or with a short cache, fall
    back to the safe state, and agree on the configuration digest,
    so the demo verdict is ready. The digest is a hash of a
    synthetic label, not of any real configuration.
    """
    digest = _synthetic_digest("support-model-v2-flag-config")
    surface_names = ["support-api", "support-worker", "admin-console"]
    drills = []
    for index, (day, propagation) in enumerate([
            (8, 64), (11, 92), (15, 118),
            (19, 71), (23, 88), (27, 79)]):
        drills.append({
            "drill_id": f"syn-drill-{index + 1}",
            "flag_name": "support-model-v2",
            "environment": "production",
            "config_digest": digest,
            "completed_at": f"2026-12-{day:02d}T09:00:00Z",
            "propagation_seconds": propagation,
            "outcome": "success",
            "observed_state": "incumbent",
            "verified_surfaces": list(surface_names),
            "failed_surfaces": [],
        })
    return {
        "flag": {
            "name": "support-model-v2",
            "environment": "production",
            "config_digest": digest,
            "owner": "support-platform",
            "enabled_state": "candidate",
            "safe_state": "incumbent",
            "default_state": "incumbent",
            "expires_at": "2027-03-31T00:00:00Z",
        },
        "surfaces": [
            {"name": "support-api",
             "flag_name": "support-model-v2",
             "environment": "production",
             "config_digest": digest,
             "evaluation_mode": "dynamic",
             "fallback_state": "incumbent"},
            {"name": "support-worker",
             "flag_name": "support-model-v2",
             "environment": "production",
             "config_digest": digest,
             "evaluation_mode": "cached",
             "cache_ttl_seconds": 60,
             "fallback_state": "incumbent"},
            {"name": "admin-console",
             "flag_name": "support-model-v2",
             "environment": "production",
             "config_digest": digest,
             "evaluation_mode": "dynamic",
             "fallback_state": "incumbent"},
        ],
        "drills": drills,
        "evaluated_at": "2026-12-29T09:00:00Z",
        "thresholds": {
            "required_surfaces": ["support-api", "support-worker"],
            "required_environment": "production",
        },
    }


def synthetic_tokenizer_gate_inputs() -> dict:
    """Tokenizer pinning inputs, invented model, surfaces, probes.

    Six pinned probes tokenize the golden prompts on every
    declared surface and all succeed, the latest two days before
    the evaluation time, with the observed golden token digest,
    end of sequence id, and vocabulary size matching the model
    identity. Every surface agrees on the tokenizer name,
    version, pinned revision, both digests, vocabulary size,
    special token ids, and stop token set, so the demo verdict
    is ready. The digests are hashes of synthetic labels, not of
    any real tokenizer or template files.
    """
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    template_digest = _synthetic_digest("support-chat-template")
    golden_digest = _synthetic_digest("support-golden-token-ids")
    surface_names = ["support-api", "support-worker", "batch-scorer"]
    pairing = {
        "tokenizer_name": "support-tokenizer",
        "tokenizer_version": "2.1.0",
        "tokenizer_revision": "9f31c2a",
        "tokenizer_digest": tokenizer_digest,
        "chat_template_digest": template_digest,
        "vocab_size": 128256,
        "bos_token_id": 128000,
        "eos_token_id": 128001,
        "pad_token_id": 128004,
        "stop_token_ids": [128001, 128009],
        "max_context_tokens": 131072,
    }
    probes = []
    for index, day in enumerate((8, 11, 15, 19, 23, 27)):
        probes.append({
            "probe_id": f"syn-probe-{index + 1}",
            "model_name": "support-model",
            "model_version": "2.0.0",
            "environment": "production",
            "tokenizer_digest": tokenizer_digest,
            "chat_template_digest": template_digest,
            "completed_at": f"2026-12-{day:02d}T09:00:00Z",
            "outcome": "success",
            "verified_surfaces": list(surface_names),
            "failed_surfaces": [],
            "observed_eos_token_id": 128001,
            "observed_vocab_size": 128256,
            "expected_token_digest": golden_digest,
            "observed_token_digest": golden_digest,
        })
    return {
        "model": {
            "name": "support-model",
            "version": "2.0.0",
            "environment": "production",
            **pairing,
        },
        "surfaces": [
            {"name": name, "model_name": "support-model",
             "model_version": "2.0.0", "environment": "production",
             **pairing}
            for name in surface_names
        ],
        "probes": probes,
        "evaluated_at": "2026-12-29T09:00:00Z",
        "thresholds": {
            "required_surfaces": ["support-api", "support-worker"],
            "required_environment": "production",
            "required_context_tokens": 32768,
        },
    }


def synthetic_quantization_gate_inputs() -> dict:
    """Quantization promotion inputs, invented artifacts and records.

    An int4 GPTQ candidate of an invented 8 billion parameter
    model replaces its fp16 baseline. Sixty paired synthetic
    records across three slices show a small quality delta
    inside the margin, lower latency, near-equal output length,
    and no extra errors; the declared size matches the bit
    width arithmetic, calibration is named and disjoint from
    the eval cases, and the baseline is the rollback artifact,
    so the demo verdict is promote. Every number is invented;
    no model was quantized or measured.
    """
    base_digest = _synthetic_digest("support-base-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-model-int4-2.0.0")
    baseline_digest = _synthetic_digest("support-model-fp16-2.0.0")
    records = []
    slices = ("general", "code", "math")
    for index in range(60):
        baseline_score = 0.80 + ((index * 7) % 13) * 0.008
        delta = -0.002 + ((index * 5) % 7 - 3) * 0.001
        baseline_latency = 900.0 + ((index * 11) % 17) * 25.0
        baseline_tokens = 180 + ((index * 3) % 11) * 9
        records.append({
            "case_id": f"syn-quant-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "2.0.0-int4",
            "baseline_version": "2.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "baseline_score": round(baseline_score, 4),
            "candidate_score": round(baseline_score + delta, 4),
            "baseline_latency_ms": baseline_latency,
            "candidate_latency_ms": round(baseline_latency * 0.72, 1),
            "baseline_output_tokens": baseline_tokens,
            "candidate_output_tokens": baseline_tokens + (index % 3 - 1),
            "baseline_success": index % 30 != 29,
            "candidate_success": index % 30 != 29,
        })
    identity = {
        "environment": "production",
        "base_model_name": "support-model",
        "base_model_version": "2.0.0",
        "base_model_digest": base_digest,
        "tokenizer_digest": tokenizer_digest,
        "parameter_count": 8_000_000_000,
    }
    return {
        "candidate": {
            "name": "support-model",
            "version": "2.0.0-int4",
            **identity,
            "artifact_digest": candidate_digest,
            "method": "gptq",
            "bits": 4,
            "group_size": 128,
            "scheme": "weight_only",
            "weight_bytes": 4_600_000_000,
            "peak_memory_bytes": 6_500_000_000,
            "device_memory_bytes": 24_000_000_000,
            "calibration_dataset_digest": _synthetic_digest(
                "support-calibration-data"),
            "calibration_sample_count": 512,
            "calibration_record_ids": [
                f"syn-cal-{index + 1}" for index in range(16)],
            "eval_dataset_digest": _synthetic_digest(
                "support-quant-eval-data"),
            "measured_at": "2026-12-27T09:00:00Z",
            "rollback_artifact_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-model",
            "version": "2.0.0",
            **identity,
            "artifact_digest": baseline_digest,
            "precision": "fp16",
            "bits": 16,
            "weight_bytes": 16_000_000_000,
            "peak_memory_bytes": 19_000_000_000,
        },
        "records": records,
        "evaluated_at": "2026-12-29T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "max_p95_latency_ms": 1500,
        },
    }


def synthetic_adapter_gate_inputs() -> dict:
    """Adapter promotion inputs, invented adapters and records.

    A rank 16 candidate adapter replaces a rank 8 incumbent on
    an invented 8 billion parameter base model. Sixty paired
    synthetic records across three slices show a small quality
    gain, a two percent latency overhead inside the ceiling,
    near-equal output length, and no extra errors; the declared
    size matches the trainable parameter arithmetic, training
    records are disjoint from the eval cases, both surfaces
    accept the rank and have room for the swap, and the
    incumbent is the rollback adapter, so the demo verdict is
    promote. Every number is invented; no adapter was trained
    or served.
    """
    base_digest = _synthetic_digest("support-base-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-adapter-1.1.0")
    baseline_digest = _synthetic_digest("support-adapter-1.0.0")
    records = []
    slices = ("general", "code", "math")
    for index in range(60):
        baseline_score = 0.80 + ((index * 7) % 13) * 0.008
        delta = 0.004 + ((index * 5) % 7 - 3) * 0.001
        baseline_latency = 900.0 + ((index * 11) % 17) * 25.0
        baseline_tokens = 180 + ((index * 3) % 11) * 9
        records.append({
            "case_id": f"syn-adapter-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "baseline_score": round(baseline_score, 4),
            "candidate_score": round(baseline_score + delta, 4),
            "baseline_latency_ms": baseline_latency,
            "candidate_latency_ms": round(baseline_latency * 1.02, 1),
            "baseline_output_tokens": baseline_tokens,
            "candidate_output_tokens": baseline_tokens + (index % 3 - 1),
            "baseline_success": index % 30 != 29,
            "candidate_success": index % 30 != 29,
        })
    identity = {
        "environment": "production",
        "base_model_name": "support-model",
        "base_model_version": "2.0.0",
        "base_model_digest": base_digest,
        "tokenizer_digest": tokenizer_digest,
        "base_parameter_count": 8_000_000_000,
    }
    modules = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]
    resident = [baseline_digest,
                _synthetic_digest("support-adapter-other-a"),
                _synthetic_digest("support-adapter-other-b")]
    return {
        "candidate": {
            "name": "support-adapter",
            "version": "1.1.0",
            **identity,
            "adapter_digest": candidate_digest,
            "adapter_type": "lora",
            "merged": False,
            "rank": 16,
            "alpha": 32,
            "scaling_mode": "standard",
            "declared_scale": 2.0,
            "target_modules": modules,
            "dropout": 0.05,
            "bias": "none",
            "precision": "bf16",
            "bits": 16,
            "trainable_parameter_count": 42_000_000,
            "adapter_bytes": 88_000_000,
            "training_dataset_digest": _synthetic_digest(
                "support-adapter-training-data"),
            "training_record_ids": [
                f"syn-train-{index + 1}" for index in range(16)],
            "eval_dataset_digest": _synthetic_digest(
                "support-adapter-eval-data"),
            "measured_at": "2026-12-29T09:00:00Z",
            "rollback_adapter_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-adapter",
            "version": "1.0.0",
            **identity,
            "adapter_digest": baseline_digest,
            "adapter_type": "lora",
            "rank": 8,
            "alpha": 16,
            "scaling_mode": "standard",
            "target_modules": modules,
            "precision": "bf16",
            "bits": 16,
            "trainable_parameter_count": 21_000_000,
            "adapter_bytes": 44_000_000,
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "base_model_digest": base_digest,
                "tokenizer_digest": tokenizer_digest,
                "max_rank": 32,
                "adapter_slots": 4,
                "resident_adapter_digests": list(resident),
                "resident_adapter_bytes": 200_000_000,
                "adapter_memory_budget_bytes": 512_000_000,
            }
            for name in ("support-api", "support-worker")
        ],
        "records": records,
        "evaluated_at": "2026-12-31T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api", "support-worker"],
            "max_p95_latency_ms": 1500,
        },
    }


def synthetic_speculative_gate_inputs() -> dict:
    """Speculative promotion inputs, invented drafts and records.

    A 1 billion parameter candidate draft at draft length 5
    replaces a 0.5 billion parameter incumbent draft at draft
    length 4 for an invented 8 billion parameter target model.
    Sixty paired synthetic records across three slices show a
    small quality gain, latency at 72 percent of the incumbent
    pairing, near-equal output length, no extra errors, and
    acceptance counts that satisfy the speculation arithmetic:
    proposed tokens at five per verification step, accepted
    tokens plus one token per step equal to the output length,
    and an aggregate acceptance rate near 0.38 matching the
    declared rate. Vocabulary and context match the target,
    verification is rejection sampling under sampling, memory
    fits with headroom, both surfaces support the pairing inside
    their draft length and memory limits, and the incumbent is
    the rollback draft, so the demo verdict is promote. Every
    number is invented; no model was served.
    """
    target_digest = _synthetic_digest("support-target-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-draft-1.1.0")
    baseline_digest = _synthetic_digest("support-draft-1.0.0")
    records = []
    slices = ("general", "code", "math")
    for index in range(60):
        baseline_score = 0.80 + ((index * 7) % 13) * 0.008
        delta = 0.002 + ((index * 5) % 7 - 3) * 0.001
        baseline_latency = 1200.0 + ((index * 11) % 17) * 30.0
        steps = 56 + ((index * 3) % 11)
        accepted = round(steps * (1.75 + ((index * 5) % 7) * 0.05))
        output_tokens = accepted + steps - (index % 3)
        records.append({
            "case_id": f"syn-speculative-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "baseline_score": round(baseline_score, 4),
            "candidate_score": round(baseline_score + delta, 4),
            "baseline_latency_ms": baseline_latency,
            "candidate_latency_ms": round(baseline_latency * 0.72, 1),
            "baseline_output_tokens": output_tokens + (index % 3 - 1),
            "candidate_output_tokens": output_tokens,
            "baseline_success": index % 30 != 29,
            "candidate_success": index % 30 != 29,
            "proposed_tokens": steps * 5 - (index % 4),
            "accepted_tokens": accepted,
            "verification_steps": steps,
        })
    identity = {
        "environment": "production",
        "target_model_name": "support-model",
        "target_model_version": "2.0.0",
        "target_model_digest": target_digest,
        "tokenizer_digest": tokenizer_digest,
        "target_parameter_count": 8_000_000_000,
        "target_vocab_size": 128256,
        "target_context_tokens": 131072,
    }
    return {
        "candidate": {
            "name": "support-draft",
            "version": "1.1.0",
            **identity,
            "draft_digest": candidate_digest,
            "draft_parameter_count": 1_000_000_000,
            "draft_vocab_size": 128256,
            "draft_context_tokens": 131072,
            "trained_for_target_digest": target_digest,
            "num_speculative_tokens": 5,
            "sampling_mode": "sampling",
            "verification_mode": "rejection_sampling",
            "declared_acceptance_rate": 0.38,
            "target_weight_bytes": 16_000_000_000,
            "draft_weight_bytes": 2_000_000_000,
            "kv_cache_reserve_bytes": 8_000_000_000,
            "device_memory_budget_bytes": 32_000_000_000,
            "measured_at": "2026-12-29T09:00:00Z",
            "rollback_draft_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-draft",
            "version": "1.0.0",
            **identity,
            "draft_digest": baseline_digest,
            "draft_parameter_count": 500_000_000,
            "draft_vocab_size": 128256,
            "draft_context_tokens": 131072,
            "num_speculative_tokens": 4,
            "draft_weight_bytes": 1_000_000_000,
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "target_model_digest": target_digest,
                "tokenizer_digest": tokenizer_digest,
                "supports_speculative_decoding": True,
                "max_speculative_tokens": 8,
                "resident_draft_digests": [baseline_digest],
                "resident_bytes": 25_000_000_000,
                "memory_budget_bytes": 32_000_000_000,
            }
            for name in ("support-api", "support-worker")
        ],
        "records": records,
        "evaluated_at": "2026-12-31T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api", "support-worker"],
            "max_p95_latency_ms": 1500,
        },
    }


def synthetic_prompt_cache_gate_inputs() -> dict:
    """Prompt cache promotion inputs, invented prefix and records.

    A 3328 token candidate stable prefix in 256 token blocks
    replaces a 1024 token incumbent prefix for an invented model.
    Sixty paired synthetic records across three slices read 3072
    or 3328 cached tokens of a 3328 token cacheable prefix, so
    the aggregate hit rate sits near 0.77 and matches the declared
    rate, input cost recomputed at the stated prices saves about
    two thirds against the incumbent, latency sits at 80 percent
    of the incumbent, quality and output length are near equal,
    every read names the candidate namespace with an entry age
    inside the one hour time to live, both surfaces support the
    prefix inside their length, time to live, and capacity
    limits, and the incumbent is the rollback prefix, so the demo
    verdict is promote. Every number is invented; no model was
    served and no cache was read.
    """
    model_digest = _synthetic_digest("support-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-prefix-1.1.0")
    baseline_digest = _synthetic_digest("support-prefix-1.0.0")
    records = []
    slices = ("general", "code", "math")
    for index in range(60):
        baseline_score = 0.80 + ((index * 7) % 13) * 0.008
        delta = 0.001 + ((index * 5) % 7 - 3) * 0.001
        baseline_latency = 1200.0 + ((index * 11) % 17) * 30.0
        cacheable = 3328
        cached = 3328 if index % 4 == 3 else 3072
        prompt_tokens = cacheable + 512 + ((index * 37) % 9) * 64
        uncached = prompt_tokens - cached
        write = 256 if index % 10 == 0 else 0
        output_tokens = 180 + ((index * 13) % 11) * 8
        candidate_cost = (
            cached * 0.3 + write * 3.75
            + (uncached - write) * 3.0) / 1_000_000
        records.append({
            "case_id": f"syn-prompt-cache-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "baseline_score": round(baseline_score, 4),
            "candidate_score": round(baseline_score + delta, 4),
            "baseline_latency_ms": baseline_latency,
            "candidate_latency_ms": round(baseline_latency * 0.8, 1),
            "baseline_output_tokens": output_tokens + (index % 3 - 1),
            "candidate_output_tokens": output_tokens,
            "baseline_success": index % 30 != 29,
            "candidate_success": index % 30 != 29,
            "prompt_tokens": prompt_tokens,
            "cacheable_prefix_tokens": cacheable,
            "cached_tokens": cached,
            "cache_write_tokens": write,
            "uncached_input_tokens": uncached,
            "prefix_digest": candidate_digest,
            "cache_namespace": "support-production",
            "prefix_age_seconds": 300 + (index % 12) * 180,
            "baseline_input_cost_usd": round(
                prompt_tokens * 3.0 / 1_000_000, 8),
            "candidate_input_cost_usd": round(candidate_cost, 8),
        })
    identity = {
        "environment": "production",
        "model_name": "support-model",
        "model_version": "2.0.0",
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
    }
    return {
        "candidate": {
            "name": "support-prefix",
            "version": "1.1.0",
            **identity,
            "prefix_digest": candidate_digest,
            "prefix_tokens": 3328,
            "block_size_tokens": 256,
            "min_cacheable_prefix_tokens": 1024,
            "ttl_seconds": 3600,
            "cache_namespace": "support-production",
            "cache_isolation": "namespace",
            "multi_tenant": True,
            "input_price_per_1m": 3.0,
            "cached_input_price_per_1m": 0.3,
            "cache_write_price_per_1m": 3.75,
            "expected_reads_per_write": 20,
            "declared_cache_hit_rate": 0.77,
            "measured_at": "2026-12-30T09:00:00Z",
            "rollback_prefix_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-prefix",
            "version": "1.0.0",
            **identity,
            "prefix_digest": baseline_digest,
            "prefix_tokens": 1024,
            "block_size_tokens": 256,
            "ttl_seconds": 1800,
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "model_digest": model_digest,
                "tokenizer_digest": tokenizer_digest,
                "supports_prompt_caching": True,
                "max_prefix_tokens": 8192,
                "max_ttl_seconds": 7200,
                "resident_prefix_digests": [baseline_digest],
                "resident_cache_tokens": 50_000,
                "cache_capacity_tokens": 200_000,
            }
            for name in ("support-api", "support-worker")
        ],
        "records": records,
        "evaluated_at": "2027-01-01T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api", "support-worker"],
            "max_p95_latency_ms": 1500,
        },
    }


def synthetic_scheduler_gate_inputs() -> dict:
    """Scheduler promotion inputs, invented config and records.

    A candidate continuous batching configuration admitting 256
    sequences in 8192 token steps with chunked prefill replaces
    a 64 sequence, 2048 token incumbent for an invented model.
    The memory arithmetic (90 percent of 80 GB minus 16 GB of
    weights and 4 GB of activation reserve, at 128 KiB of KV
    state per token) implies 396728 cache tokens in 24795
    blocks of 16, and the declared numbers match. Sixty paired
    synthetic records across three slices run at 125 percent of
    the incumbent throughput with lower latency, time to first
    token, and queue wait, peak measurements inside every cap,
    two preemptions in total, and near equal quality and output
    length, and both surfaces support the configuration, so the
    demo verdict is promote. Every number is invented; no model
    was served and no scheduler ran.
    """
    model_digest = _synthetic_digest("support-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-scheduler-1.1.0")
    baseline_digest = _synthetic_digest("support-scheduler-1.0.0")
    records = []
    slices = ("general", "code", "math")
    for index in range(60):
        baseline_score = 0.80 + ((index * 7) % 13) * 0.008
        delta = 0.001 + ((index * 5) % 7 - 3) * 0.001
        baseline_latency = 1400.0 + ((index * 11) % 17) * 30.0
        baseline_ttft = 280.0 + ((index * 7) % 11) * 12.0
        baseline_queue = 110.0 + ((index * 5) % 9) * 8.0
        baseline_throughput = 2100.0 + ((index * 13) % 15) * 40.0
        output_tokens = 180 + ((index * 13) % 11) * 8
        peak_seqs = 180 + ((index * 17) % 13) * 5
        resident = 250_000 + ((index * 19) % 17) * 5_000
        records.append({
            "case_id": f"syn-scheduler-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "baseline_score": round(baseline_score, 4),
            "candidate_score": round(baseline_score + delta, 4),
            "baseline_latency_ms": baseline_latency,
            "candidate_latency_ms": round(
                baseline_latency * 0.85, 1),
            "baseline_output_tokens": output_tokens + (index % 3 - 1),
            "candidate_output_tokens": output_tokens,
            "baseline_success": index % 30 != 29,
            "candidate_success": index % 30 != 29,
            "prompt_tokens": 1024 + ((index * 37) % 9) * 256,
            "peak_running_seqs": peak_seqs,
            "peak_batched_tokens": 6000 + ((index * 23) % 11) * 180,
            "peak_kv_resident_tokens": resident,
            "peak_kv_blocks": -(-resident // 16) + peak_seqs // 2,
            "preemptions": 1 if index % 30 == 29 else 0,
            "baseline_ttft_ms": baseline_ttft,
            "candidate_ttft_ms": round(baseline_ttft * 0.8, 1),
            "baseline_queue_wait_ms": baseline_queue,
            "candidate_queue_wait_ms": round(
                baseline_queue * 0.7, 1),
            "baseline_throughput_tokens_per_second":
                baseline_throughput,
            "candidate_throughput_tokens_per_second": round(
                baseline_throughput * 1.25, 1),
        })
    identity = {
        "environment": "production",
        "model_name": "support-model",
        "model_version": "2.0.0",
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
    }
    return {
        "candidate": {
            "name": "support-scheduler",
            "version": "1.1.0",
            **identity,
            "config_digest": candidate_digest,
            "max_num_seqs": 256,
            "max_num_batched_tokens": 8192,
            "max_model_len": 8192,
            "max_prompt_tokens": 6144,
            "max_output_tokens": 1024,
            "block_size_tokens": 16,
            "chunked_prefill": True,
            "max_prefill_tokens_per_step": 4096,
            "scheduling_policy": "fcfs",
            "preemption_mode": "recompute",
            "swap_space_bytes": 0,
            "gpu_memory_utilization": 0.90,
            "gpu_total_bytes": 80_000_000_000,
            "model_weights_bytes": 16_000_000_000,
            "activation_reserve_bytes": 4_000_000_000,
            "kv_bytes_per_token": 131072,
            "declared_kv_capacity_tokens": 396728,
            "declared_num_gpu_blocks": 24795,
            "watermark_fraction": 0.01,
            "p95_sequence_tokens": 2048,
            "declared_throughput_gain_fraction": 0.25,
            "measured_at": "2026-12-30T09:00:00Z",
            "rollback_config_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-scheduler",
            "version": "1.0.0",
            **identity,
            "config_digest": baseline_digest,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 2048,
            "max_model_len": 8192,
            "block_size_tokens": 16,
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "model_digest": model_digest,
                "tokenizer_digest": tokenizer_digest,
                "supports_continuous_batching": True,
                "max_num_seqs_supported": 512,
                "max_num_batched_tokens_supported": 16384,
                "supported_block_sizes": [8, 16, 32],
                "gpu_memory_bytes": 80_000_000_000,
                "resident_config_digests": [baseline_digest],
            }
            for name in ("support-api", "support-worker")
        ],
        "records": records,
        "evaluated_at": "2027-01-01T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api", "support-worker"],
            "max_p95_latency_ms": 1800,
            "max_p95_ttft_ms": 400,
        },
    }


def synthetic_calibration_gate_inputs() -> dict:
    """Calibration promotion inputs, invented mapping and records.

    A temperature scaled candidate replaces an uncalibrated
    incumbent for an invented model. Six hundred paired
    synthetic records sit at six confidence levels (0.55 to 0.97,
    one hundred records each) with correctness counts matching each
    level closely, while the incumbent states confidence about
    ten points higher on the same answers, so the candidate
    calibration error is small, the incumbent error is not, and
    both surfaces support temperature scaling, so the demo
    verdict is promote. The declared headline numbers are
    computed from the invented records here so they recompute.
    Every number is invented; no model was served and no answer
    was scored.
    """
    model_digest = _synthetic_digest("support-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest(
        "support-calibration-1.1.0")
    baseline_digest = _synthetic_digest(
        "support-calibration-1.0.0")
    levels = ((0.55, 56), (0.65, 65), (0.75, 74), (0.85, 85),
              (0.92, 93), (0.97, 97))
    records = []
    index = 0
    for confidence, correct_count in levels:
        for position in range(100):
            index += 1
            records.append({
                "case_id": f"syn-calibration-{index}",
                "slice": "general" if index % 2 else "code",
                "candidate_version": "1.1.0",
                "baseline_version": "1.0.0",
                "environment": "production",
                "candidate_digest": candidate_digest,
                "baseline_digest": baseline_digest,
                "candidate_confidence": confidence,
                "baseline_confidence": round(
                    min(0.99, confidence + 0.10), 2),
                "correct": position < correct_count,
            })
    bins = 10
    bin_count = [0] * bins
    bin_conf = [0.0] * bins
    bin_hit = [0] * bins
    brier = 0.0
    for record in records:
        conf = record["candidate_confidence"]
        hit = int(record["correct"])
        slot = min(bins - 1, int(conf * bins))
        bin_count[slot] += 1
        bin_conf[slot] += conf
        bin_hit[slot] += hit
        brier += (conf - hit) ** 2
    total = len(records)
    ece = sum(
        (bin_count[slot] / total)
        * abs(bin_hit[slot] / bin_count[slot]
              - bin_conf[slot] / bin_count[slot])
        for slot in range(bins) if bin_count[slot])
    identity = {
        "environment": "production",
        "model_name": "support-model",
        "model_version": "2.0.0",
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
    }
    return {
        "candidate": {
            "name": "support-calibration",
            "version": "1.1.0",
            **identity,
            "config_digest": candidate_digest,
            "method": "temperature",
            "temperature": 1.35,
            "ece_bins": bins,
            "fit_dataset_digest": _synthetic_digest(
                "support-calibration-fit-data"),
            "eval_dataset_digest": _synthetic_digest(
                "support-calibration-eval-data"),
            "fit_sample_count": 2000,
            "fit_record_ids": [
                f"syn-calibration-fit-{i}" for i in range(1, 6)],
            "fitted_at": "2026-12-20T09:00:00Z",
            "measured_at": "2026-12-30T09:00:00Z",
            "declared_ece": round(ece, 6),
            "declared_brier": round(brier / total, 6),
            "declared_mean_confidence": round(
                sum(r["candidate_confidence"] for r in records)
                / total, 6),
            "declared_accuracy": round(
                sum(int(r["correct"]) for r in records) / total,
                6),
            "rollback_config_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-calibration",
            "version": "1.0.0",
            **identity,
            "config_digest": baseline_digest,
            "method": "none",
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "model_digest": model_digest,
                "tokenizer_digest": tokenizer_digest,
                "supported_methods": ["temperature", "platt",
                                      "isotonic", "binned"],
                "max_bins_supported": 20,
                "resident_config_digests": [baseline_digest],
            }
            for name in ("support-api", "support-worker")
        ],
        "records": records,
        "evaluated_at": "2027-01-01T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code"],
            "required_surfaces": ["support-api",
                                  "support-worker"],
        },
    }



def synthetic_routing_gate_inputs() -> dict:
    """Routing promotion inputs, invented configuration and records.

    A candidate routing configuration with a capacity factor of
    1.25 and aux free bias balancing replaces an incumbent at a
    capacity factor of 1.0 for an invented mixture of experts
    model with 32 routed experts, one shared expert, and top k
    of two. Sixty paired synthetic batch records of 4096 tokens
    each spread assignments near evenly over the experts with
    no dropped assignments, a small quality gain on every
    slice, and latency at about 95 percent of the incumbent,
    and both surfaces can place the experts inside their device
    memory, so the demo verdict is promote. The declared
    headline numbers are computed from the invented records
    here so they recompute. Every number is invented; no model
    was served and no token was routed.
    """
    model_digest = _synthetic_digest("support-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-routing-1.1.0")
    baseline_digest = _synthetic_digest("support-routing-1.0.0")
    offsets = [6, -4, 3, -2, 5, -6, 1, 0, -1, 4, -3, 2, -5, 6,
               -4, 3, -2, 5, -6, 1, 0, -1, 4, -3, 2, -5, 6, -4,
               3, -2, 5, -8]
    slices = ("general", "code", "math")
    records = []
    for index in range(60):
        counts = [
            256 + offsets[(expert + index) % 32]
            for expert in range(32)
        ]
        baseline_score = 0.80 + ((index * 7) % 5) * 0.002
        baseline_latency = 1000.0 + (index % 7) * 10.0
        records.append({
            "case_id": f"syn-routing-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "token_count": 4096,
            "expert_counts": counts,
            "dropped_assignments": 0,
            "candidate_score": round(
                baseline_score + 0.012 - (index % 3) * 0.001,
                6),
            "baseline_score": round(baseline_score, 6),
            "candidate_latency_ms": round(
                baseline_latency
                * (0.95 + ((index % 3) - 1) * 0.005), 3),
            "baseline_latency_ms": baseline_latency,
            "candidate_output_tokens": 512,
            "baseline_output_tokens": 512,
            "candidate_success": index % 30 != 29,
            "baseline_success": index % 30 != 29,
        })
    aggregate = [
        sum(record["expert_counts"][expert] for record in records)
        for expert in range(32)
    ]
    accepted = sum(aggregate)
    attempted = sum(
        record["token_count"] * 2 for record in records)
    shares = [value / accepted for value in aggregate]
    entropy = -sum(p * math.log(p) for p in shares if p > 0)
    identity = {
        "environment": "production",
        "model_name": "support-model",
        "model_version": "2.0.0",
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
    }
    architecture = {
        "num_experts": 32,
        "shared_experts": 1,
        "params_per_expert": 200_000_000,
        "hidden_size": 4096,
    }
    return {
        "candidate": {
            "name": "support-routing",
            "version": "1.1.0",
            **identity,
            "config_digest": candidate_digest,
            **architecture,
            "top_k": 2,
            "capacity_factor": 1.25,
            "scoring_function": "softmax",
            "normalize_router_weights": True,
            "expert_groups": 8,
            "groups_per_token": 2,
            "balancing_method": "bias_update",
            "bias_update_rate": 0.001,
            "bytes_per_param": 2,
            "reference_batch_tokens": 4096,
            "declared_expert_capacity": 320,
            "declared_total_expert_parameters": 6_600_000_000,
            "declared_active_parameters_per_token": 600_000_000,
            "declared_active_expert_fraction": round(3 / 33, 6),
            "declared_dispatch_combine_bytes_per_token": 32768,
            "declared_dropped_fraction": 0.0,
            "declared_load_imbalance_ratio": round(
                max(aggregate) / (accepted / 32), 6),
            "declared_normalized_entropy": round(
                entropy / math.log(32), 6),
            "declared_dead_expert_fraction": 0.0,
            "measured_at": "2026-12-30T09:00:00Z",
            "rollback_config_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-routing",
            "version": "1.0.0",
            **identity,
            "config_digest": baseline_digest,
            **architecture,
            "top_k": 2,
            "capacity_factor": 1.0,
            "scoring_function": "softmax",
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "model_digest": model_digest,
                "tokenizer_digest": tokenizer_digest,
                "supported_scoring_functions": ["softmax",
                                                "sigmoid"],
                "max_top_k_supported": 4,
                "expert_parallel_degree": degree,
                "device_memory_bytes": 80_000_000_000,
                "resident_non_expert_bytes": 20_000_000_000,
                "resident_config_digests": [baseline_digest],
            }
            for name, degree in (("support-api", 4),
                                 ("support-worker", 8))
        ],
        "records": records,
        "evaluated_at": "2027-01-01T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api",
                                  "support-worker"],
            "max_p95_latency_ms": 1200,
        },
    }


def synthetic_context_gate_inputs() -> dict:
    """Context promotion inputs, invented configuration and records.

    A candidate YaRN configuration widening an invented model
    from its original 8192 token context to 32768 tokens
    replaces an incumbent at the original window. Forty five
    short synthetic records inside the incumbent window show a
    small quality gain on every slice at about two percent
    latency overhead, and forty five long synthetic records
    past the incumbent window reach near the far end of the
    candidate window with retrieval scores easing from the
    first long bucket to the last, and both surfaces can hold
    their planned concurrency at the full window, so the demo
    verdict is promote. The declared headline numbers are
    computed from the invented records here so they recompute.
    Every number is invented; no model was served and no long
    prompt was run.
    """
    model_digest = _synthetic_digest("support-model-2.0.0")
    tokenizer_digest = _synthetic_digest("support-tokenizer-files")
    candidate_digest = _synthetic_digest("support-context-1.1.0")
    baseline_digest = _synthetic_digest("support-context-1.0.0")
    slices = ("general", "code", "math")
    records = []
    for index in range(45):
        baseline_score = 0.85 + ((index * 7) % 5) * 0.002
        baseline_latency = 900.0 + (index % 7) * 10.0
        records.append({
            "case_id": f"syn-context-short-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "prompt_tokens": 2000 + (index % 15) * 350,
            "answer_position_tokens": (
                500 + (index % 10) * 300) % 1900,
            "candidate_score": round(
                baseline_score + 0.006 - (index % 3) * 0.001, 6),
            "baseline_score": round(baseline_score, 6),
            "candidate_latency_ms": round(
                baseline_latency
                * (1.02 + ((index % 3) - 1) * 0.005), 3),
            "baseline_latency_ms": baseline_latency,
            "candidate_output_tokens": 256,
            "baseline_output_tokens": 256,
            "candidate_success": index % 30 != 29,
            "baseline_success": index % 30 != 29,
        })
    for index in range(45):
        prompt = 9000 + index * 530
        bucket = min(3, prompt * 4 // 32768)
        score = 0.90 - 0.02 * max(0, bucket - 1) \
            + ((index * 3) % 3) * 0.002
        records.append({
            "case_id": f"syn-context-long-{index + 1}",
            "slice": slices[index % 3],
            "candidate_version": "1.1.0",
            "baseline_version": "1.0.0",
            "environment": "production",
            "candidate_digest": candidate_digest,
            "baseline_digest": baseline_digest,
            "prompt_tokens": prompt,
            "answer_position_tokens": (index * 977) % prompt,
            "candidate_score": round(score, 6),
            "candidate_latency_ms": round(
                1800.0 + prompt * 0.04 + (index % 5) * 10.0, 3),
            "candidate_output_tokens": 256,
            "candidate_success": index % 30 != 29,
        })
    long_records = [r for r in records
                    if r["prompt_tokens"] > 8192]
    bucket_scores: dict[int, list[float]] = {}
    for record in long_records:
        bucket = min(3, record["prompt_tokens"] * 4 // 32768)
        bucket_scores.setdefault(bucket, []).append(
            record["candidate_score"])
    max_prompt = max(r["prompt_tokens"] for r in records)
    identity = {
        "environment": "production",
        "model_name": "support-model",
        "model_version": "2.0.0",
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
    }
    architecture = {
        "num_layers": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "original_context_tokens": 8192,
        "rope_theta": 500000.0,
    }
    return {
        "candidate": {
            "name": "support-context",
            "version": "1.1.0",
            **identity,
            "config_digest": candidate_digest,
            **architecture,
            "max_context_tokens": 32768,
            "scaling_method": "yarn",
            "scaling_factor": 4.0,
            "declared_effective_rope_theta": 500000.0,
            "declared_attention_factor": round(
                0.1 * math.log(4.0) + 1.0, 6),
            "overflow_policy": "reject",
            "kv_bytes_per_element": 2,
            "declared_extension_factor": 4.0,
            "declared_kv_bytes_per_token": 131072,
            "declared_kv_bytes_at_max_context": 4294967296,
            "declared_long_score_mean": round(
                sum(r["candidate_score"] for r in long_records)
                / len(long_records), 6),
            "declared_worst_bucket_score": round(
                min(sum(values) / len(values)
                    for values in bucket_scores.values()), 6),
            "declared_max_prompt_tokens": max_prompt,
            "declared_position_coverage_fraction": round(
                max_prompt / 32768, 6),
            "measured_at": "2026-12-30T09:00:00Z",
            "rollback_config_digest": baseline_digest,
        },
        "baseline": {
            "name": "support-context",
            "version": "1.0.0",
            **identity,
            "config_digest": baseline_digest,
            **architecture,
            "max_context_tokens": 8192,
            "scaling_method": "none",
            "scaling_factor": 1.0,
        },
        "surfaces": [
            {
                "name": name,
                "environment": "production",
                "model_digest": model_digest,
                "tokenizer_digest": tokenizer_digest,
                "supported_scaling_methods": [
                    "linear", "dynamic_ntk", "yarn"],
                "max_context_supported": 65536,
                "kv_block_size_tokens": 16,
                "concurrent_sequences": concurrent,
                "device_memory_bytes": 80_000_000_000,
                "resident_non_kv_bytes": 20_000_000_000,
                "resident_config_digests": [baseline_digest],
            }
            for name, concurrent in (("support-api", 8),
                                     ("support-worker", 4))
        ],
        "records": records,
        "evaluated_at": "2027-01-01T09:00:00Z",
        "thresholds": {
            "required_environment": "production",
            "required_slices": ["general", "code", "math"],
            "required_surfaces": ["support-api",
                                  "support-worker"],
            "max_p95_latency_ms": 4000,
        },
    }
