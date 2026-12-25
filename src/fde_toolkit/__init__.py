"""Forward deployed engineer toolkit for GenAI deployments.

Standard library only. Four working parts:

- ``rag_eval``: retrieval recall at k, MRR, faithfulness heuristics,
  and citation coverage.
- ``prompt_registry``: versioned prompts with eval comparison.
- ``traces``: LLM observability trace summarizer.
- ``otel``: OpenTelemetry OTLP JSON adapter into trace records.
- ``readiness``: deployment readiness checklist scorer.
- ``templates``: customer discovery to deployment Markdown templates.
"""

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

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_CHECKLIST",
    "EvalRun",
    "PromptRegistry",
    "PromptVersion",
    "RagCase",
    "Trace",
    "__version__",
    "check_citation_coverage",
    "check_faithfulness",
    "compare_evals",
    "evaluate_rag_dataset",
    "evaluate_retrieval",
    "load_traces_jsonl",
    "load_traces_otlp",
    "mean_reciprocal_rank",
    "recall_at_k",
    "score_readiness",
    "summarize_traces",
    "traces_from_otlp",
]
