"""Forward deployed engineer toolkit for GenAI deployments.

Standard library only. Four working parts:

- ``rag_eval``: retrieval recall at k, MRR, faithfulness heuristics,
  and citation coverage.
- ``prompt_registry``: versioned prompts with eval comparison.
- ``traces``: LLM observability trace summarizer.
- ``otel``: OpenTelemetry OTLP JSON adapter into trace records.
- ``readiness``: deployment readiness checklist scorer.
- ``gate``: one go or no-go verdict combining readiness, trace, and
  RAG eval signals against thresholds, failing closed on missing data.
- ``evidence``: verifiable evidence bundles recording one gate
  decision, its inputs, thresholds, and digests, with optional HMAC
  signing.
- ``canary``: canary rollout decision (promote, hold, or roll back)
  comparing baseline and canary trace and RAG signals against
  guardrail deltas, failing closed to hold on missing evidence.
- ``templates``: customer discovery to deployment Markdown templates.
"""

from .evidence import (
    build_evidence_bundle,
    canonical_json,
    format_evidence_bundle,
    format_evidence_verification,
    load_evidence_bundle,
    verify_evidence_bundle,
    write_evidence_bundle,
)
from .canary import CanaryThresholds, evaluate_canary, format_canary
from .gate import GateThresholds, evaluate_gate, format_gate
from .prompt_registry import EvalRun, PromptRegistry, PromptVersion, compare_evals
from .rag_eval import (
    RagCase,
    check_citation_coverage,
    check_faithfulness,
    evaluate_rag_dataset,
    evaluate_retrieval,
    mean_reciprocal_rank,
    recall_at_k,
)
from .readiness import DEFAULT_CHECKLIST, score_readiness
from .otel import load_traces_otlp, traces_from_otlp
from .traces import Trace, load_traces_jsonl, summarize_traces

__version__ = "0.5.0"

__all__ = [
    "CanaryThresholds",
    "DEFAULT_CHECKLIST",
    "EvalRun",
    "GateThresholds",
    "PromptRegistry",
    "PromptVersion",
    "RagCase",
    "Trace",
    "__version__",
    "check_citation_coverage",
    "check_faithfulness",
    "compare_evals",
    "evaluate_canary",
    "evaluate_gate",
    "evaluate_rag_dataset",
    "evaluate_retrieval",
    "format_canary",
    "format_gate",
    "load_traces_jsonl",
    "load_traces_otlp",
    "mean_reciprocal_rank",
    "recall_at_k",
    "score_readiness",
    "summarize_traces",
    "traces_from_otlp",
    "build_evidence_bundle",
    "canonical_json",
    "format_evidence_bundle",
    "format_evidence_verification",
    "load_evidence_bundle",
    "verify_evidence_bundle",
    "write_evidence_bundle",
]
