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
- ``shadow``: shadow mode comparison (advance, hold, or reject) on
  paired baseline and candidate records, with confidence intervals
  on the paired differences against non-inferiority margins.
- ``inference_budget``: inference budget gate (within budget, hold,
  or over budget) on per task candidate records: cost per successful
  task, p95 latency, token means, KV cache hit rate, and success
  rate against absolute budgets, each with a confidence interval.
- ``checkpoint_gate``: checkpoint promotion gate (promote, hold, or
  reject) for a fine-tuned checkpoint: lineage agreement, train and
  eval contamination and group leakage checks, and paired eval
  regression overall and per slice against non-inferiority margins.
- ``prompt_gate``: prompt and config promotion gate (promote, hold,
  or reject): identity agreement, eval evidence pinned to the
  candidate and incumbent versions with a sample size and an
  interval per suite, regression against the incumbent within a
  stated tolerance, a recorded rollback target, and a verifiable
  evidence bundle for the decision.
- ``slo_burn``: SLO burn rate and error budget gate (within budget,
  hold, or alert) over recent windows, each judged by a Wilson
  interval on its bad event rate against fast and slow burn
  thresholds, with a remaining budget floor and exhaustion
  projection.
- ``embedding_gate``: embedding and index promotion gate (promote,
  hold, or reject) for a new embedding model or index version:
  writer and reader agreement with the candidate identity, backfill
  coverage and stale fraction, probe vectors read back from the
  index checked against the declared dimension and normalization,
  and recall evidence pinned to the index versions judged against
  a regression tolerance.
- ``rollback_gate``: rollback readiness gate (ready, hold, or not
  ready) over a rehearsal ledger: target identity and availability,
  state change reversibility, and rehearsals pinned to the exact
  candidate and target versions judged on success interval, slowest
  successful restore against a budget, recency, smoke checks, and
  data loss.
- ``flag_gate``: feature flag and kill switch readiness gate
  (ready, hold, or not ready): flag identity with owner, expiry,
  and a safe default, surface agreement on flag, environment, and
  configuration digest with dynamic or short-cache evaluation and
  a safe fallback, and drills pinned to the exact flag and
  environment judged on success interval, slowest propagation
  against a budget, recency, observed safe state, and verified
  surface coverage.
- ``tokenizer_gate``: tokenizer and chat template pinning gate
  (ready, hold, or not ready) for a served model: model identity
  with a pinned tokenizer revision, both digests, vocabulary and
  special token agreement, and stop tokens including the end of
  sequence id, surface agreement on the whole pairing, and golden
  probes pinned to the exact model version and environment judged
  on success interval, golden token digest, observed identity,
  recency, and verified surface coverage.
- ``quantization_gate``: quantization promotion gate (promote,
  hold, or reject) for a compressed artifact replacing its full
  precision baseline: base model and tokenizer agreement, size
  arithmetic against the stated bit width, calibration named
  and disjoint from the eval set, and paired quality, latency,
  output length, and error evidence pinned to both versions.
- ``adapter_gate``: adapter promotion gate (promote, hold, or
  reject) for a LoRA style adapter replacing the incumbent on
  the same base model: base and tokenizer agreement, rank and
  alpha scaling arithmetic, size against trainable parameters,
  training provenance disjoint from the eval cases, serving
  surface rank, slot, and memory capacity, and paired quality,
  latency, output length, and error evidence pinned to both
  versions.
- ``speculative_gate``: speculative decoding promotion gate
  (promote, hold, or reject) for a draft model replacing the
  incumbent draft on the same target model: target and tokenizer
  agreement, draft vocabulary and context coverage, draft size
  fraction, verification mode that preserves the target
  distribution, pairing memory headroom, serving surface draft
  length and memory capacity, and paired records pinned to both
  versions judged by interval on acceptance rate, quality
  overall and per slice, latency ratio and p95, output token
  ratio, and error rate delta, with acceptance counts checked
  against the speculation arithmetic.
- ``prompt_cache_gate``: prompt cache promotion gate (promote,
  hold, or reject) for a cached prefix configuration replacing
  the incumbent on the same model: model and tokenizer agreement,
  minimum cacheable length, block alignment tail, time to live
  and isolation against multi tenant sharing, pricing break even
  reads per write, serving surface prefix length, time to live,
  and cache capacity, and paired records pinned to both versions
  judged by interval on cache hit rate, input cost savings,
  quality overall and per slice, latency ratio and p95, output
  token ratio, and error rate delta, with token accounting
  checked against the block aligned cacheable prefix, the cache
  namespace, entry age, and cost recomputed from the stated
  prices.
- ``scheduler_gate``: continuous batching scheduler promotion gate
  (promote, hold, or reject) for a scheduler configuration replacing
  the incumbent on the same model: model and tokenizer agreement,
  step arithmetic against the sequence cap and longest prompt,
  chunked prefill leaving decode room, KV capacity recomputed from
  memory arithmetic with declared capacity and block count checked
  against it, admission guarantee and overcommit against usable
  capacity, swap space and priority aging, serving surface support,
  sequence, token budget, block size, and GPU memory, and paired
  records pinned to both versions judged by interval on throughput
  ratio, latency, time to first token, queue wait, preemptions,
  quality overall and per slice, slice latency, output token
  ratio, and error rate delta, with peak measurements checked
  against the caps they claim to run under.
- ``calibration_gate``: confidence calibration promotion gate
  (promote, hold, or reject) for a recalibration replacing the
  incumbent on the same model: mapping shape and monotonicity,
  fit provenance disjoint from the eval cases, serving surface
  method support, declared ECE, Brier, mean confidence, and
  accuracy recomputed from the paired records at the declared
  bin count, ECE judged by a deterministic paired bootstrap
  interval against a ceiling, maximum bin gap, signed gap,
  per slice calibration, Brier and log loss skill against the
  base rate, confidence AUC and sharpness, selective coverage
  and covered accuracy, high confidence error rate, bin accuracy
  monotonicity, and paired ECE and Brier improvement intervals
  against the incumbent.
- ``routing_gate``: mixture of experts routing promotion gate
  (promote, hold, or reject) for a routing configuration
  replacing the incumbent on the same sparse model: model,
  tokenizer, and architecture agreement, top k and active
  expert fraction, scoring function and router weight
  normalization, group limited routing, load balancing method,
  capacity factor band and padding, declared expert capacity,
  total and active parameter counts, and dispatch combine
  payload recomputed from the declared architecture, serving
  surface scoring and top k support, expert parallel placement
  dividing the expert count, and per device resident bytes
  inside device memory, and paired batch records pinned to
  both versions with assignment accounting against tokens
  times top k and the per expert capacity, dropped fraction,
  load imbalance in aggregate and in the worst batch,
  normalized assignment entropy, dead expert fraction, declared
  routing numbers recomputed from the records, and quality
  overall and per slice, latency ratio, output token ratio,
  and error rate delta judged by interval.
- ``context_gate``: long context extension promotion gate
  (promote, hold, or reject) for a widened context window on the
  same model: model, tokenizer, and architecture agreement,
  extension factor ceiling, scaling method with the scaling
  factor matched to the extension, effective RoPE theta and
  YaRN attention factor recomputed from the method, sliding
  window and silent truncation checks, KV cache bytes per token
  and at the window recomputed from layers, KV heads, head
  dimension, and bytes per element, serving surface method and
  window support with planned concurrency at the full window
  inside device memory, and records pinned to both versions
  split into short paired regression inside the incumbent
  window and long candidate evidence past it judged on window
  coverage, position bucket coverage and worst bucket score,
  position degradation, and declared long numbers recomputed
  from the records.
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
from .checkpoint_gate import (
    CheckpointGateThresholds,
    evaluate_checkpoint_promotion,
    format_checkpoint_gate,
)
from .prompt_gate import (
    PromptGateThresholds,
    build_prompt_gate_bundle,
    content_digest,
    evaluate_prompt_promotion,
    format_prompt_gate,
    format_prompt_gate_bundle,
    format_prompt_gate_verification,
    verify_prompt_gate_bundle,
)
from .inference_budget import (
    InferenceBudgetThresholds,
    evaluate_inference_budget,
    format_inference_budget,
)
from .shadow import ShadowThresholds, evaluate_shadow, format_shadow
from .slo_burn import SloBurnThresholds, evaluate_slo_burn, format_slo_burn
from .embedding_gate import (
    EmbeddingGateThresholds,
    evaluate_embedding_promotion,
    format_embedding_gate,
)
from .rollback_gate import (
    RollbackGateThresholds,
    evaluate_rollback_readiness,
    format_rollback_readiness,
)
from .flag_gate import (
    FlagGateThresholds,
    evaluate_flag_readiness,
    format_flag_readiness,
)
from .tokenizer_gate import (
    TokenizerGateThresholds,
    evaluate_tokenizer_pinning,
    format_tokenizer_pinning,
)
from .quantization_gate import (
    QuantizationGateThresholds,
    evaluate_quantization_promotion,
    format_quantization_gate,
)
from .adapter_gate import (
    AdapterGateThresholds,
    evaluate_adapter_promotion,
    format_adapter_gate,
)
from .speculative_gate import (
    SpeculativeGateThresholds,
    evaluate_speculative_promotion,
    format_speculative_gate,
)
from .prompt_cache_gate import (
    PromptCacheGateThresholds,
    evaluate_prompt_cache_promotion,
    format_prompt_cache_gate,
)
from .scheduler_gate import (
    SchedulerGateThresholds,
    evaluate_scheduler_promotion,
    format_scheduler_gate,
)
from .calibration_gate import (
    CalibrationGateThresholds,
    evaluate_calibration_promotion,
    format_calibration_gate,
)
from .routing_gate import (
    RoutingGateThresholds,
    evaluate_routing_promotion,
    format_routing_gate,
)
from .context_gate import (
    ContextGateThresholds,
    evaluate_context_promotion,
    format_context_gate,
)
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

__version__ = "0.22.0"

__all__ = [
    "AdapterGateThresholds",
    "CalibrationGateThresholds",
    "CanaryThresholds",
    "CheckpointGateThresholds",
    "ContextGateThresholds",
    "InferenceBudgetThresholds",
    "ShadowThresholds",
    "SloBurnThresholds",
    "EmbeddingGateThresholds",
    "FlagGateThresholds",
    "TokenizerGateThresholds",
    "QuantizationGateThresholds",
    "DEFAULT_CHECKLIST",
    "EvalRun",
    "GateThresholds",
    "PromptGateThresholds",
    "RoutingGateThresholds",
    "RollbackGateThresholds",
    "SpeculativeGateThresholds",
    "PromptCacheGateThresholds",
    "SchedulerGateThresholds",
    "PromptRegistry",
    "PromptVersion",
    "RagCase",
    "Trace",
    "__version__",
    "check_citation_coverage",
    "check_faithfulness",
    "compare_evals",
    "content_digest",
    "evaluate_adapter_promotion",
    "evaluate_calibration_promotion",
    "evaluate_canary",
    "evaluate_checkpoint_promotion",
    "evaluate_context_promotion",
    "evaluate_shadow",
    "evaluate_slo_burn",
    "evaluate_embedding_promotion",
    "evaluate_flag_readiness",
    "evaluate_gate",
    "evaluate_inference_budget",
    "evaluate_prompt_cache_promotion",
    "evaluate_scheduler_promotion",
    "evaluate_prompt_promotion",
    "evaluate_rollback_readiness",
    "evaluate_speculative_promotion",
    "evaluate_tokenizer_pinning",
    "evaluate_quantization_promotion",
    "evaluate_rag_dataset",
    "evaluate_routing_promotion",
    "evaluate_retrieval",
    "format_adapter_gate",
    "format_calibration_gate",
    "format_canary",
    "format_checkpoint_gate",
    "format_context_gate",
    "format_shadow",
    "format_slo_burn",
    "format_embedding_gate",
    "format_flag_readiness",
    "format_gate",
    "format_inference_budget",
    "format_prompt_cache_gate",
    "format_scheduler_gate",
    "format_prompt_gate",
    "format_prompt_gate_bundle",
    "format_prompt_gate_verification",
    "format_rollback_readiness",
    "format_routing_gate",
    "format_speculative_gate",
    "format_tokenizer_pinning",
    "format_quantization_gate",
    "load_traces_jsonl",
    "load_traces_otlp",
    "mean_reciprocal_rank",
    "recall_at_k",
    "score_readiness",
    "summarize_traces",
    "traces_from_otlp",
    "build_evidence_bundle",
    "build_prompt_gate_bundle",
    "canonical_json",
    "format_evidence_bundle",
    "format_evidence_verification",
    "load_evidence_bundle",
    "verify_evidence_bundle",
    "verify_prompt_gate_bundle",
    "write_evidence_bundle",
]
