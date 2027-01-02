# fde-toolkit

A forward deployed engineer toolkit for GenAI deployments. Python standard
library only, no API keys, no vendor SDK. It covers the parts of a customer
deployment that decide whether a pilot survives production: evaluation,
prompt versioning, observability, readiness, one go or no-go deployment
gate over those signals, a verifiable evidence bundle for each gate
decision, a shadow mode comparison before a candidate serves anyone,
an inference budget gate that prices a candidate model against
absolute cost, latency, token, and KV cache budgets, a checkpoint
promotion gate that decides whether a fine-tuned checkpoint may
replace its baseline, a prompt and config promotion gate that
decides whether a new prompt or config version may replace the
incumbent in production, on eval evidence pinned to that exact
version and with a rollback target recorded, a canary rollout
decision once a slice is serving, an SLO burn rate gate that
watches the error budget once a deployment is live, an embedding
and index promotion gate that decides whether a new embedding
model or index version may take over from the incumbent, a rollback
readiness gate that decides whether the recorded rollback target can
actually be restored, on rehearsals pinned to the exact candidate
and target versions, a feature flag and kill switch readiness gate
that decides whether the flag can actually be pulled, on drills
pinned to the exact flag and environment and on every declared
reader evaluating it dynamically or with a short cache and a safe
fallback, a tokenizer and chat template pinning gate that decides
whether every declared serving surface is pinned to the same
tokenizer and template as the model being served, on golden
probes pinned to the exact model version and environment, a
quantization promotion gate that decides whether a compressed
artifact may replace its full precision baseline, on size
arithmetic, calibration provenance, and paired quality and
latency evidence pinned to both versions, an adapter
promotion gate that decides whether a LoRA style adapter may
replace the incumbent on the same base model, on scaling and
size arithmetic, training provenance disjoint from the eval
cases, serving surface rank, slot, and memory capacity, and
paired evidence pinned to both versions, a speculative
decoding promotion gate that decides whether a draft model may
replace the incumbent draft on the same target model, on
vocabulary and context agreement, a verification mode that
preserves the target distribution, acceptance arithmetic, and
paired evidence pinned to both versions, a prompt cache
promotion gate that decides whether a cached prefix
configuration may replace the incumbent on the same model, on
minimum cacheable length, block alignment, time to live,
tenant isolation, pricing break even, and token accounting
recomputed from the records, a continuous batching scheduler
promotion gate that decides whether a scheduler configuration
may replace the incumbent on the same model, on step arithmetic
against the sequence cap and longest prompt, chunked prefill
leaving decode room, KV capacity recomputed from memory
arithmetic, admission guarantee and overcommit, swap space,
priority aging, and peak measurements checked against the caps
they claim to run under, a confidence calibration promotion
gate that decides whether a recalibration may replace the
incumbent calibration on the same model, on mapping shape and
monotonicity, fit provenance disjoint from the eval cases,
declared calibration numbers recomputed from the paired
records at the declared bin count, expected calibration error
judged by a deterministic paired bootstrap interval, per slice
calibration, skill against the base rate, selective coverage,
and high confidence error rate, a mixture of experts routing
promotion gate that decides whether a routing configuration
may replace the incumbent on the same sparse model, on top k
and active expert fraction, scoring function and router weight
normalization, group limited routing, load balancing, capacity
factor and padding, declared capacity, parameter counts, and
dispatch combine payload recomputed from the declared
architecture, expert parallel placement and per device memory,
assignment accounting against tokens times top k and the per
expert capacity, dropped fraction, load imbalance, assignment
entropy, and dead experts, a long context extension
promotion gate that decides whether a widened context
window may replace the incumbent window on the same model,
on extension factor and scaling method arithmetic,
effective RoPE theta and YaRN attention factor recomputed
from the method, sliding window and silent truncation
checks, KV cache bytes recomputed from the architecture,
serving surface concurrency at the full window, short
paired regression inside the incumbent window, and long
evidence past it judged on window coverage, position
buckets, worst bucket score, and position degradation, and
the paper trail from discovery to handoff.

## What is inside

| Module | What it does |
| --- | --- |
| `rag_eval` | Retrieval recall@k, precision@k, hit rate, MRR, nDCG, plus faithfulness heuristic checks and citation coverage for answers |
| `prompt_registry` | Versioned prompts in a JSON file you can keep in version control, with eval runs pinned to versions and metric by metric comparison |
| `traces` | LLM observability trace summarizer: latency percentiles, cost, tokens, and error rate overall and by model, prompt, prompt version, operation, or status |
| `otel` | OpenTelemetry adapter: OTLP JSON exports (GenAI semantic conventions) converted to trace records, no vendor SDK |
| `readiness` | Deployment readiness checklist scorer across use case, data, eval, security, reliability, observability, cost, and support |
| `gate` | Deployment gate: one go or no-go verdict combining readiness, trace, and RAG eval signals against thresholds, failing closed on missing evidence |
| `evidence` | Gate evidence bundles: inputs, effective thresholds, verdict, and SHA-256 digests in one JSON record, with verification by digest check plus gate recomputation and optional HMAC signing |
| `shadow` | Shadow mode comparison: baseline and candidate records paired by request id, confidence intervals on the paired differences (error rate, latency, cost, quality) against non-inferiority margins, verdict advance, hold, or reject; an interval straddling a margin holds for more shadow traffic instead of guessing |
| `inference_budget` | Inference budget gate: per task candidate records against absolute budgets (cost per successful task, p95 latency, mean total and output tokens, KV cache hit rate floor, success rate floor), each judged by confidence interval, verdict within budget, hold, or over budget; budgets have no defaults and a run with none set holds instead of passing vacuously |
| `checkpoint_gate` | Checkpoint promotion gate: fine-tuned checkpoint lineage agreement (parent, tokenizer, dataset and config digests, declared training record count), train and eval contamination checks (shared record id, exact normalized text, near duplicate shingle containment, shared group id), and paired eval regression overall and per slice against non-inferiority margins, verdict promote, hold, or reject |
| `prompt_gate` | Prompt and config promotion gate: candidate and incumbent identity agreement (kind, name, version ordering, content digests), eval evidence pinned to the candidate and incumbent versions with a suite name, sample size, and pass rate or score with an interval per side, regression against the incumbent within a stated tolerance, a recorded rollback target, verdict promote, hold, or reject, plus a verifiable evidence bundle for the decision |
| `slo_burn` | SLO burn rate and error budget gate: recent windows (total and bad event counts) judged by a Wilson interval on the bad event rate against fast and slow burn thresholds, verdict within budget, hold, or alert, with a remaining budget floor, per window budget consumption, and an exhaustion projection; missing, undersized, duplicated, or inconsistent windows fail closed to hold |
| `embedding_gate` | Embedding and index promotion gate: writer and reader agreement with the candidate identity (index version, embedding model, dimension, normalization, distance metric), backfill coverage and stale fraction floors, probe vectors read back from the index checked against the declared dimension and unit normalization claim, and recall evidence pinned to the index versions judged per suite and slice against a regression tolerance, verdict promote, hold, or reject |
| `rollback_gate` | Rollback readiness gate: candidate, incumbent, and target identity agreement with digests, target artifact availability, state change reversibility (reversible, compensating, irreversible) with verified compensations, and a rehearsal ledger pinned to the exact candidate and target versions judged on a Wilson interval for the success rate, the slowest successful restore against a budget, rehearsal recency, named smoke checks, and data loss, verdict ready, hold, or not ready |
| `flag_gate` | Feature flag and kill switch readiness gate: flag identity with owner, expiry, and a safe default state, surface agreement on flag name, environment, and configuration digest with dynamic or short-cache evaluation and a safe fallback state, and a drill ledger pinned to the exact flag and environment judged on a Wilson interval for the success rate, the slowest successful flip against a propagation budget, drill recency, the observed safe state, and verified surface coverage, verdict ready, hold, or not ready |
| `tokenizer_gate` | Tokenizer and chat template pinning gate: model identity with a pinned tokenizer revision, tokenizer and chat template digests, vocabulary size, special token ids inside the vocabulary, and stop tokens including the end of sequence id, surface agreement on the whole pairing with a context ceiling and an optional context floor, and a golden probe ledger pinned to the exact model version and environment judged on a Wilson interval for the success rate, the expected and observed golden token digests, observed end of sequence id and vocabulary, probe recency, and verified surface coverage, verdict ready, hold, or not ready |
| `quantization_gate` | Quantization promotion gate: candidate and baseline agreement on base model, tokenizer, parameter count, and environment, declared size checked against parameter count times bits over eight, compression and peak memory ratios with device headroom, calibration named by digest and disjoint from the eval set, and paired records pinned to both versions judged by interval on quality overall and per slice, latency ratio and p95, output token ratio, and error rate delta, verdict promote, hold, or reject |
| `adapter_gate` | Adapter promotion gate: candidate and incumbent agreement on base model, tokenizer, base parameter count, and environment, merged candidates refused as checkpoints, rank and alpha scaling arithmetic under standard or rank stabilized scaling with a declared scale check and a scale ceiling, known target modules, declared size checked against trainable parameters times bytes per parameter with a trainable fraction ceiling, training dataset and record ids disjoint from the eval set, serving surfaces checked for base and tokenizer agreement, maximum rank, adapter slots, and resident memory budget after the swap, and paired records pinned to both versions judged by interval on quality overall and per slice, latency ratio and p95, output token ratio, and error rate delta, verdict promote, hold, or reject |
| `speculative_gate` | Speculative decoding promotion gate: candidate and incumbent agreement on target model, tokenizer, target parameter count, vocabulary, context, and environment, draft trained for the serving target, draft vocabulary equal to the target vocabulary and draft context covering the target context, draft parameter fraction and draft length ceilings, verification mode checked against the sampling mode so unverified output and greedy match under sampling reject, pairing memory arithmetic with a headroom floor, serving surfaces checked for speculative support, maximum draft length, and resident memory after the swap, acceptance counts checked against the speculation arithmetic (accepted at most proposed, proposed at most draft length times steps, output at most accepted plus one per step) with a declared acceptance rate matched to the records, and paired records pinned to both versions judged by interval on acceptance rate, quality overall and per slice, latency ratio against a speedup ceiling and p95, output token ratio, and error rate delta, verdict promote, hold, or reject |
| `prompt_cache_gate` | Prompt cache promotion gate: candidate and incumbent agreement on model, tokenizer, and environment, stable prefix at or past the minimum cacheable length with the unaligned block tail under a ceiling, time to live under a ceiling, shared cache refused in a multi tenant deployment, cached price below the full input price with expected reads per write clearing the pricing break even, serving surfaces checked for prompt caching support, maximum prefix length, time to live room, and cache capacity after adding the prefix, token accounting checked per record (cached plus uncached equals prompt, write at most uncached, cached at most the block aligned cacheable prefix, no cached reads below the minimum cacheable length, reads only from the candidate namespace with entry age inside the time to live, declared cost matched to cost recomputed at the stated prices, declared hit rate matched to the aggregate), and paired records pinned to both versions judged by interval on cache hit rate, input cost savings fraction, quality overall and per slice, latency ratio and p95, output token ratio, and error rate delta, verdict promote, hold, or reject |
| `scheduler_gate` | Continuous batching scheduler promotion gate: candidate and incumbent agreement on model, tokenizer, environment, and maximum model length, batched token budget covering one decode token per admitted sequence and, without chunked prefill, the longest prompt, prefill chunk cap leaving decode room, longest prompt plus output inside the context, KV capacity recomputed from memory fraction, weights, reserve, and KV bytes per token with declared capacity and block count checked against it, usable capacity after the watermark holding a guaranteed fraction of the sequence cap at full length with overcommit against p95 sequence length under a ceiling, swap space for one full length sequence under swap preemption, priority aging under a ceiling, serving surfaces checked for continuous batching support, sequence and token budget maxima, block size support, and GPU memory, peak measurements checked per record against the sequence cap, token budget, usable capacity, and block count with fragmentation past one partial block per sequence refused, queue wait inside time to first token inside latency, declared throughput gain matched to the records, and paired records pinned to both versions judged by interval on throughput ratio, latency and slice latency, time to first token, queue wait, preemptions, quality overall and per slice, output token ratio, and error rate delta, verdict promote, hold, or reject |
| `calibration_gate` | Confidence calibration promotion gate: candidate and incumbent agreement on model, tokenizer, and environment, mapping shape checked as arithmetic (temperature inside bounds and not exactly one, positive Platt slope, isotonic or binned edges strictly increasing with non-decreasing values), fit dataset and fit record ids disjoint from the eval cases with a fit sample minimum, serving surfaces checked for method support and bin limit, declared ECE, Brier, mean confidence, and accuracy recomputed from the paired records at the declared bin count, ECE judged by a deterministic paired bootstrap interval against a ceiling with a straddling interval holding for more records, maximum bin gap, signed gap, per slice ECE and signed gap, Brier and log loss skill against the base rate, confidence AUC and sharpness against a near constant mapping, selective coverage and covered accuracy at a stated threshold, high confidence error rate, bin accuracy monotonicity, and paired ECE and Brier improvement intervals against the incumbent, verdict promote, hold, or reject |
| `canary` | Canary rollout decision: baseline vs canary trace and RAG signals against guardrail deltas (error rate, p95 latency, cost, faithfulness, recall), verdict promote, hold, or rollback, failing closed to hold on missing or undersized evidence |
| `routing_gate` | Mixture of experts routing promotion gate: candidate and incumbent agreement on model, tokenizer, environment, and architecture (expert count, shared experts, parameters per expert, hidden size), top k below the expert count with the active expert fraction under a ceiling, known scoring function with router weights normalized above top k one, group limited routing dividing the expert count, a declared load balancing method with its coefficient or bias update rate inside bounds, capacity factor inside a band floored at one with padding under a ceiling, declared expert capacity at the reference batch size, total and active parameter counts, active expert fraction, and dispatch combine payload recomputed from the declared architecture, serving surfaces checked for scoring and top k support, expert parallel degree dividing the expert count, and per device resident bytes counting replicated shared experts inside device memory, and paired batch records pinned to both versions with assignment accounting (accepted plus dropped equals tokens times top k, no expert past capacity, no dropped assignments with no expert at capacity), dropped fraction, load imbalance in aggregate and in the worst batch, normalized assignment entropy, dead expert fraction, declared routing numbers recomputed from the records, and quality overall and per slice, latency ratio, output token ratio, and error rate delta judged by interval, verdict promote, hold, or reject |
| `context_gate` | Long context extension promotion gate: candidate and incumbent agreement on model, tokenizer, environment, and architecture (layer count, KV head count, head dimension, original trained context), candidate window past both the incumbent window and the original context inside an extension factor ceiling, known scaling method (linear, dynamic NTK, YaRN) with the scaling factor matched to the extension factor, declared effective RoPE theta recomputed from the method and the YaRN attention factor recomputed from the scaling factor, even head dimension, sliding window below the advertised context rejected unless the caller allows it, silent truncation overflow policies rejected, declared KV bytes per token and at the window recomputed from layers, KV heads, head dimension, and bytes per element, serving surfaces checked for scaling method and window support and planned concurrency at the full window padded to the KV block size inside device memory, and records pinned to both versions split at the incumbent window: long records judged on window coverage, position bucket coverage, long and worst bucket score by interval, position degradation from the first long bucket to the last, and declared long numbers recomputed from the records, short records judged by interval on quality overall and per slice, latency ratio, output token ratio, and error rate delta, with prompts past the window, baseline measurements on long records, and answer positions outside the prompt rejected as records that cannot describe the run, verdict promote, hold, or reject |
| `templates` | Eight Markdown templates from customer discovery to success review |
| `synthetic` | Deterministic synthetic data for the demo and tests, labelled synthetic everywhere it appears |

## Quick start

```bash
python -m pip install -e .
fde-toolkit demo
```

The demo runs every module on synthetic data and labels it as synthetic in
the output. Add `--json` for a machine readable report. Without installing,
run it from the repo root:

```bash
PYTHONPATH=src python -m fde_toolkit demo
```

## CLI

```bash
# RAG eval over a JSON list of cases
fde-toolkit rag-eval examples/synthetic-rag-cases.json

# Trace summary from JSON lines, grouped and priced
fde-toolkit traces examples/synthetic-traces.jsonl \
  --group-by model,prompt \
  --pricing examples/synthetic-pricing.json

# Prompt registry: list, compare two versions, diff two versions
fde-toolkit prompts examples/synthetic-prompt-registry.json list
fde-toolkit prompts examples/synthetic-prompt-registry.json compare \
  --name support-answer --baseline 1.0.0 --candidate 1.1.0 --tolerance 0.01
fde-toolkit prompts examples/synthetic-prompt-registry.json diff \
  --name support-answer --baseline 1.0.0 --candidate 1.1.0

# Readiness: print the checklist, or score answers (exit code 2 = not ready)
fde-toolkit readiness --checklist
fde-toolkit readiness examples/synthetic-readiness-answers.json

# Deployment gate: one verdict from readiness, trace, and RAG signals
# in a JSON config (exit code 2 = no-go, so CI can gate on it)
fde-toolkit gate examples/synthetic-gate-config.json

# Evidence bundle: record the decision so it can be audited later,
# then verify it (exit code 2 = invalid). The signing key is read
# from an environment variable, never passed on the command line.
fde-toolkit evidence build examples/synthetic-gate-config.json \
  --out bundle.json --metadata environment=staging
fde-toolkit evidence verify bundle.json
BUNDLE_KEY=... fde-toolkit evidence build \
  examples/synthetic-gate-config.json --out bundle.json \
  --signing-key-env BUNDLE_KEY
BUNDLE_KEY=... fde-toolkit evidence verify bundle.json \
  --signing-key-env BUNDLE_KEY
# Or in one step: gate --bundle-out bundle.json

# Shadow comparison: advance, hold, or reject a candidate from
# paired baseline and candidate records
# (exit code 0 = advance, 2 = hold, 3 = reject)
fde-toolkit shadow examples/synthetic-shadow-config.json

# Inference budget gate: within budget, hold, or over budget for a
# candidate model from per task records, budgets, and pricing
# (exit code 0 = within budget, 2 = hold, 3 = over budget)
fde-toolkit inference-budget examples/synthetic-inference-budget-config.json

# Canary rollout: promote, hold, or roll back from baseline and
# canary signals in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = rollback)
fde-toolkit canary examples/synthetic-canary-config.json

# Checkpoint promotion gate: promote, hold, or reject a fine-tuned
# checkpoint from lineage, paired eval scores, and train and eval
# records (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit checkpoint-gate examples/synthetic-checkpoint-gate-config.json

# Prompt and config promotion gate: promote, hold, or reject a new
# prompt or config version from candidate and incumbent identity,
# pinned eval evidence, and a rollback target in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject). Record the decision
# as an evidence bundle and verify it later (exit code 2 = invalid).
fde-toolkit prompt-gate examples/synthetic-prompt-gate-config.json
fde-toolkit prompt-gate examples/synthetic-prompt-gate-config.json \
  --bundle-out bundle.json
fde-toolkit prompt-gate-verify bundle.json

# SLO burn gate: within budget, hold, or alert from burn windows
# in a JSON config
# (exit code 0 = within budget, 2 = hold, 3 = alert)
fde-toolkit slo-burn examples/synthetic-slo-burn-config.json

# Embedding promotion gate: promote, hold, or reject a candidate
# index from writer and reader agreement, backfill coverage,
# probe vectors, and pinned recall evidence in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit embedding-gate examples/synthetic-embedding-gate-config.json

# Rollback readiness gate: ready, hold, or not ready for a recorded
# rollback from identity, state changes, and a pinned rehearsal
# ledger in a JSON config
# (exit code 0 = ready, 2 = hold, 3 = not ready)
fde-toolkit rollback-gate examples/synthetic-rollback-gate-config.json

# Flag readiness gate: ready, hold, or not ready for a kill switch
# from flag identity, declared surfaces, and a pinned drill ledger
# in a JSON config
# (exit code 0 = ready, 2 = hold, 3 = not ready)
fde-toolkit flag-gate examples/synthetic-flag-gate-config.json

# Tokenizer pinning gate: ready, hold, or not ready for a served
# model pairing from model identity, declared surfaces, and a
# pinned golden probe ledger in a JSON config
# (exit code 0 = ready, 2 = hold, 3 = not ready)
fde-toolkit tokenizer-gate examples/synthetic-tokenizer-gate-config.json

# Quantization promotion gate: promote, hold, or reject a
# compressed artifact against its full precision baseline from
# candidate and baseline identity and paired records in a JSON
# config (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit quantization-gate examples/synthetic-quantization-gate-config.json

# Adapter promotion gate: promote, hold, or reject a LoRA
# style adapter against the incumbent on the same base model
# from candidate and incumbent identity, serving surfaces, and
# paired records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit adapter-gate examples/synthetic-adapter-gate-config.json

# Speculative decoding promotion gate: promote, hold, or reject
# a draft model against the incumbent draft on the same target
# model from candidate and incumbent identity, serving
# surfaces, and paired records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit speculative-gate examples/synthetic-speculative-gate-config.json

# Prompt cache promotion gate: promote, hold, or reject a
# cached prefix configuration against the incumbent on the
# same model from candidate and incumbent identity, serving
# surfaces, and paired records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit prompt-cache-gate examples/synthetic-prompt-cache-gate-config.json

# Scheduler promotion gate: promote, hold, or reject a
# continuous batching scheduler configuration against the
# incumbent on the same model from candidate and incumbent
# identity, serving surfaces, and paired records in a JSON
# config (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit scheduler-gate examples/synthetic-scheduler-gate-config.json

# Calibration promotion gate: promote, hold, or reject a
# confidence recalibration against the incumbent calibration
# on the same model from candidate and incumbent identity,
# serving surfaces, and paired records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit calibration-gate examples/synthetic-calibration-gate-config.json

# Routing promotion gate: promote, hold, or reject a mixture
# of experts routing configuration against the incumbent on
# the same sparse model from candidate and incumbent identity,
# serving surfaces, and paired batch records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit routing-gate examples/synthetic-routing-gate-config.json

# Context promotion gate: promote, hold, or reject a long
# context configuration against the incumbent on the same
# model from candidate and incumbent identity, serving
# surfaces, and short and long records in a JSON config
# (exit code 0 = promote, 2 = hold, 3 = reject)
fde-toolkit context-gate examples/synthetic-context-gate-config.json

# Templates: list them, or render one into a project folder
fde-toolkit templates list
fde-toolkit templates show 01-customer-discovery \
  --set customer=Acme --set use_case="support answers" \
  --out project/discovery.md
```

Every file under `examples/` is synthetic. See `examples/README.md`.

## Library use

```python
from fde_toolkit import RagCase, evaluate_rag_dataset, score_readiness
from fde_toolkit.traces import load_traces_jsonl, summarize_traces

report = evaluate_rag_dataset([
    RagCase(
        case_id="case-1",
        question="How long is the refund window?",
        answer="The refund window is 30 days [policy-refunds].",
        retrieved_ids=["policy-refunds", "faq-general"],
        relevant_ids=["policy-refunds"],
        contexts=["Refunds are available within 30 days of purchase."],
    )
])
print(report["retrieval"]["recall_at_k"])
print(report["mean_faithfulness_score"], report["mean_citation_coverage"])

summary = summarize_traces(
    load_traces_jsonl("traces.jsonl"),
    group_by=("model", "prompt"),
    pricing={"model-a": {"input_per_1m": 3.0, "output_per_1m": 15.0}},
)
print(summary["overall"]["latency_ms"]["p95"])

from fde_toolkit import evaluate_gate

gate = evaluate_gate(
    readiness=score_readiness({"use_case_owner": "done"}),
    traces=summary,
    rag=report,
    thresholds={"max_error_rate": 0.02, "min_traces": 100},
)
print(gate["verdict"], gate["reasons"])

from fde_toolkit import evaluate_shadow

shadow = evaluate_shadow(
    baseline=baseline_records,   # one record per mirrored request
    candidate=candidate_records, # joined on request_id
    thresholds={"min_pairs": 500, "max_error_rate_delta": 0.005},
)
print(shadow["verdict"], shadow["reasons"])

from fde_toolkit import evaluate_inference_budget

budget = evaluate_inference_budget(
    records=candidate_records,  # one record per task attempt
    thresholds={
        "max_cost_per_successful_task_usd": 0.006,
        "max_p95_latency_ms": 2200,
        "min_kv_cache_hit_rate": 0.55,
        "min_success_rate": 0.95,
    },
    pricing={"input_per_1m": 0.8, "cached_input_per_1m": 0.2,
             "output_per_1m": 4.0},
)
print(budget["verdict"], budget["summary"])

from fde_toolkit import evaluate_checkpoint_promotion

promotion = evaluate_checkpoint_promotion(
    candidate={
        "checkpoint_id": "ckpt-candidate",
        "parent_checkpoint_id": "ckpt-baseline",
        "training_run_id": "run-001",
        "dataset_digest": "<sha256 of the training data manifest>",
        "config_digest": "<sha256 of the training config>",
        "tokenizer_digest": "<sha256 of the tokenizer files>",
        "step": 1200,
        "train_record_count": len(train_records),
    },
    baseline={"checkpoint_id": "ckpt-baseline",
              "tokenizer_digest": "<same tokenizer digest>"},
    scores=paired_scores,        # case_id, slice, baseline and
                                 # candidate score per eval case
    train_records=train_records, # id, text, optional group_id
    eval_records=eval_records,
    thresholds={"required_slices": ["billing", "retention"]},
)
print(promotion["verdict"], promotion["reasons"])

from fde_toolkit import (
    build_prompt_gate_bundle,
    content_digest,
    evaluate_prompt_promotion,
    verify_prompt_gate_bundle,
)

candidate = {
    "kind": "prompt",            # or "config"
    "name": "support-answer",
    "version": "1.2.0",
    "content_digest": content_digest(candidate_prompt_text),
    "model": "model-a",
}
incumbent = {
    "kind": "prompt",
    "name": "support-answer",
    "version": "1.1.0",
    "content_digest": content_digest(incumbent_prompt_text),
    "model": "model-a",
}
eval_evidence = {
    # Pins: the evidence names the versions it measured, so an
    # eval run on an older edit cannot promote this one.
    "candidate_version": "1.2.0",
    "incumbent_version": "1.1.0",
    "candidate_digest": candidate["content_digest"],
    "model": "model-a",
    "suites": [
        {
            "suite": "support-eval",
            "metric": "pass_rate",
            # Pass counts get a Wilson interval from the gate;
            # or supply score, ci_low, ci_high, confidence.
            "candidate": {"n": 600, "passes": 558},
            "incumbent": {"n": 600, "passes": 516},
        },
    ],
}
promotion = evaluate_prompt_promotion(
    candidate=candidate,
    incumbent=incumbent,
    eval_evidence=eval_evidence,
    rollback=incumbent,          # recorded before promotion
    thresholds={"max_regression": 0.01, "min_sample_size": 200,
                "required_suites": ["support-eval"]},
)
print(promotion["verdict"], promotion["reasons"])

bundle = build_prompt_gate_bundle(
    candidate=candidate, incumbent=incumbent,
    eval_evidence=eval_evidence, rollback=incumbent)
print(verify_prompt_gate_bundle(bundle)["valid"])

from fde_toolkit import evaluate_slo_burn

burn = evaluate_slo_burn(
    windows=[
        {"name": "1h", "window_hours": 1,
         "total_events": 20000, "bad_events": 8},
        {"name": "6h", "window_hours": 6,
         "total_events": 120000, "bad_events": 60},
    ],
    thresholds={"slo_target": 0.999,
                "required_window_names": ["1h", "6h"]},
    budget_remaining_fraction=0.72,
)
print(burn["verdict"], burn["reasons"])

from fde_toolkit import evaluate_embedding_promotion

candidate_index = {
    "index_name": "support-docs",
    "index_version": "12",
    "embedding_model": "embed-model-b",
    "dimension": 16,
    "normalization": "unit",       # or "none"
    "distance_metric": "cosine",   # or dot_product, euclidean
}
incumbent_index = {
    "index_name": "support-docs",
    "index_version": "11",
    "embedding_model": "embed-model-a",
    "dimension": 12,
    "normalization": "unit",
    "distance_metric": "cosine",
}
promotion = evaluate_embedding_promotion(
    candidate=candidate_index,
    incumbent=incumbent_index,
    writer=candidate_index,   # who embeds documents
    reader=candidate_index,   # who embeds queries
    recall_evidence={
        # Pins: the evidence names the index versions and model
        # it measured, so recall from another index rejects.
        "candidate_index_version": "12",
        "incumbent_index_version": "11",
        "candidate_embedding_model": "embed-model-b",
        "suites": [
            {
                "suite": "support-recall",
                "k": 10,
                # Hit counts get a Wilson interval from the gate;
                # or supply recall, ci_low, ci_high, confidence.
                "candidate": {"n": 600, "hits": 558},
                "incumbent": {"n": 600, "hits": 540},
            },
        ],
    },
    coverage={"indexed_documents": 9950,
              "expected_documents": 10000,
              "stale_documents": 40},
    probe_vectors=probe_sample,  # vectors read back from the index
    rollback=incumbent_index,    # kept readable until promotion
    thresholds={"required_suites": ["support-recall"]},
)
print(promotion["verdict"], promotion["reasons"])

from fde_toolkit import evaluate_rollback_readiness

readiness = evaluate_rollback_readiness(
    candidate={"kind": "model", "name": "support-model",
               "version": "2.0.0", "digest": "sha256:candidate"},
    incumbent={"kind": "model", "name": "support-model",
               "version": "1.4.0", "digest": "sha256:incumbent"},
    rollback_target={"kind": "model", "name": "support-model",
                     "version": "1.4.0", "digest": "sha256:incumbent",
                     "artifact_available": True},
    state_changes=[
        {"name": "conversation-schema", "kind": "schema",
         "reversibility": "irreversible",
         "compensation_verified": True},
    ],
    # Only rehearsals pinned to 2.0.0 restoring 1.4.0 count.
    rehearsals=rehearsal_ledger,  # records from the restore drills
    evaluated_at="2026-12-29T09:00:00Z",
    thresholds={"required_smoke_checks": ["health"],
                "max_restore_seconds": 900},
)
print(readiness["verdict"], readiness["reasons"])

from fde_toolkit import evaluate_flag_readiness

flag_readiness = evaluate_flag_readiness(
    flag={"name": "support-model-v2", "environment": "production",
          "config_digest": "sha256:flag-config",
          "owner": "support-platform",
          "enabled_state": "candidate", "safe_state": "incumbent",
          "default_state": "incumbent",
          "expires_at": "2027-03-31T00:00:00Z"},
    surfaces=[
        {"name": "support-api", "flag_name": "support-model-v2",
         "environment": "production",
         "config_digest": "sha256:flag-config",
         "evaluation_mode": "dynamic",
         "fallback_state": "incumbent"},
        {"name": "support-worker", "flag_name": "support-model-v2",
         "environment": "production",
         "config_digest": "sha256:flag-config",
         "evaluation_mode": "cached", "cache_ttl_seconds": 60,
         "fallback_state": "incumbent"},
    ],
    # Only drills pinned to this flag in production count.
    drills=drill_ledger,  # records from actually flipping it
    evaluated_at="2026-12-29T09:00:00Z",
    thresholds={"required_surfaces": ["support-api"],
                "max_propagation_seconds": 300},
)
print(flag_readiness["verdict"], flag_readiness["reasons"])

from fde_toolkit import evaluate_tokenizer_pinning

pairing = {
    "tokenizer_name": "support-tokenizer",
    "tokenizer_version": "2.1.0",
    "tokenizer_revision": "9f31c2a",  # pinned, never a branch name
    "tokenizer_digest": tokenizer_files_digest,  # 64 hex SHA-256
    "chat_template_digest": chat_template_digest,
    "vocab_size": 128256,
    "bos_token_id": 128000, "eos_token_id": 128001,
    "pad_token_id": 128004,
    "stop_token_ids": [128001, 128009],
    "max_context_tokens": 131072,
}
tokenizer_pinning = evaluate_tokenizer_pinning(
    model={"name": "support-model", "version": "2.0.0",
           "environment": "production", **pairing},
    surfaces=[
        {"name": "support-api", "model_name": "support-model",
         "model_version": "2.0.0", "environment": "production",
         **pairing},
        {"name": "support-worker", "model_name": "support-model",
         "model_version": "2.0.0", "environment": "production",
         **pairing},
    ],
    # Only probes pinned to this model version in production count.
    probes=probe_ledger,  # records from tokenizing golden prompts
    evaluated_at="2026-12-29T09:00:00Z",
    thresholds={"required_surfaces": ["support-api"],
                "required_context_tokens": 32768},
)
print(tokenizer_pinning["verdict"], tokenizer_pinning["reasons"])

from fde_toolkit import evaluate_quantization_promotion

quantization = evaluate_quantization_promotion(
    candidate={"name": "support-model", "version": "2.0.0-int4",
               "environment": "production",
               "base_model_name": "support-model",
               "base_model_version": "2.0.0",
               "base_model_digest": base_model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "artifact_digest": candidate_artifact_digest,
               "method": "gptq", "bits": 4, "group_size": 128,
               "parameter_count": 8_000_000_000,
               "weight_bytes": 4_600_000_000,
               "peak_memory_bytes": 6_500_000_000,
               "device_memory_bytes": 24_000_000_000,
               "calibration_dataset_digest": calibration_digest,
               "calibration_sample_count": 512,
               "eval_dataset_digest": eval_digest,
               "measured_at": "2026-12-27T09:00:00Z",
               "rollback_artifact_digest": baseline_artifact_digest},
    baseline={"name": "support-model", "version": "2.0.0",
              "environment": "production",
              "base_model_name": "support-model",
              "base_model_version": "2.0.0",
              "base_model_digest": base_model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "artifact_digest": baseline_artifact_digest,
              "precision": "fp16", "bits": 16,
              "parameter_count": 8_000_000_000,
              "weight_bytes": 16_000_000_000,
              "peak_memory_bytes": 19_000_000_000},
    # Only records pinned to both versions in production count.
    records=paired_records,  # same cases on both artifacts
    evaluated_at="2026-12-29T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"],
                "max_p95_latency_ms": 1500},
)
print(quantization["verdict"], quantization["reasons"])

from fde_toolkit import evaluate_speculative_promotion

speculative = evaluate_speculative_promotion(
    candidate={"name": "support-draft", "version": "1.1.0",
               "environment": "production",
               "target_model_name": "support-model",
               "target_model_version": "2.0.0",
               "target_model_digest": target_model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "target_parameter_count": 8_000_000_000,
               "target_vocab_size": 128256,
               "target_context_tokens": 131072,
               "draft_digest": candidate_draft_digest,
               "draft_parameter_count": 1_000_000_000,
               "draft_vocab_size": 128256,
               "draft_context_tokens": 131072,
               "trained_for_target_digest": target_model_digest,
               "num_speculative_tokens": 5,
               "sampling_mode": "sampling",
               "verification_mode": "rejection_sampling",
               "declared_acceptance_rate": 0.38,
               "target_weight_bytes": 16_000_000_000,
               "draft_weight_bytes": 2_000_000_000,
               "kv_cache_reserve_bytes": 8_000_000_000,
               "device_memory_budget_bytes": 32_000_000_000,
               "measured_at": "2026-12-29T09:00:00Z",
               "rollback_draft_digest": baseline_draft_digest},
    baseline={"name": "support-draft", "version": "1.0.0",
              "environment": "production",
              "target_model_name": "support-model",
              "target_model_version": "2.0.0",
              "target_model_digest": target_model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "target_parameter_count": 8_000_000_000,
              "target_vocab_size": 128256,
              "target_context_tokens": 131072,
              "draft_digest": baseline_draft_digest,
              "draft_parameter_count": 500_000_000,
              "draft_vocab_size": 128256,
              "draft_context_tokens": 131072,
              "num_speculative_tokens": 4,
              "draft_weight_bytes": 1_000_000_000},
    surfaces=serving_surfaces,  # support, draft length, memory
    # Only records pinned to both versions in production count.
    records=paired_records,  # same cases under both drafts
    evaluated_at="2026-12-31T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"],
                "max_p95_latency_ms": 1500},
)
print(speculative["verdict"], speculative["reasons"])

from fde_toolkit import evaluate_prompt_cache_promotion

prompt_cache = evaluate_prompt_cache_promotion(
    candidate={"name": "support-prefix", "version": "1.1.0",
               "environment": "production",
               "model_name": "support-model",
               "model_version": "2.0.0",
               "model_digest": model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "prefix_digest": candidate_prefix_digest,
               "prefix_tokens": 3328, "block_size_tokens": 256,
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
               "rollback_prefix_digest": baseline_prefix_digest},
    baseline={"name": "support-prefix", "version": "1.0.0",
              "environment": "production",
              "model_name": "support-model",
              "model_version": "2.0.0",
              "model_digest": model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "prefix_digest": baseline_prefix_digest,
              "prefix_tokens": 1024, "block_size_tokens": 256,
              "ttl_seconds": 1800},
    surfaces=serving_surfaces,  # support, prefix, ttl, capacity
    # Only records pinned to both versions in production count.
    records=paired_records,  # token accounting, namespace, age
    evaluated_at="2027-01-01T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"],
                "max_p95_latency_ms": 1500},
)
print(prompt_cache["verdict"], prompt_cache["reasons"])

from fde_toolkit import evaluate_scheduler_promotion

scheduler = evaluate_scheduler_promotion(
    candidate={"name": "support-scheduler", "version": "1.1.0",
               "environment": "production",
               "model_name": "support-model",
               "model_version": "2.0.0",
               "model_digest": model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "config_digest": candidate_scheduler_digest,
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
               "rollback_config_digest": baseline_scheduler_digest},
    baseline={"name": "support-scheduler", "version": "1.0.0",
              "environment": "production",
              "model_name": "support-model",
              "model_version": "2.0.0",
              "model_digest": model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "config_digest": baseline_scheduler_digest,
              "max_num_seqs": 64,
              "max_num_batched_tokens": 2048,
              "max_model_len": 8192,
              "block_size_tokens": 16},
    surfaces=serving_surfaces,  # support, caps, block, GPU bytes
    # Only records pinned to both versions in production count.
    records=paired_records,  # peaks, preemptions, throughput
    evaluated_at="2027-01-01T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"],
                "max_p95_latency_ms": 1800,
                "max_p95_ttft_ms": 400},
)
print(scheduler["verdict"], scheduler["reasons"])

from fde_toolkit import evaluate_calibration_promotion

calibration = evaluate_calibration_promotion(
    candidate={"name": "support-calibration", "version": "1.1.0",
               "environment": "production",
               "model_name": "support-model",
               "model_version": "2.0.0",
               "model_digest": model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "config_digest": candidate_calibration_digest,
               "method": "temperature", "temperature": 1.35,
               "ece_bins": 10,
               "fit_dataset_digest": fit_dataset_digest,
               "eval_dataset_digest": eval_dataset_digest,
               "fit_sample_count": 2000,
               "fitted_at": "2026-12-20T09:00:00Z",
               "measured_at": "2026-12-30T09:00:00Z",
               "declared_ece": 0.005, "declared_brier": 0.148,
               "declared_mean_confidence": 0.782,
               "declared_accuracy": 0.783,
               "rollback_config_digest":
                   baseline_calibration_digest},
    baseline={"name": "support-calibration", "version": "1.0.0",
              "environment": "production",
              "model_name": "support-model",
              "model_version": "2.0.0",
              "model_digest": model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "config_digest": baseline_calibration_digest,
              "method": "none"},
    surfaces=serving_surfaces,  # method support, bin limit
    # Only records pinned to both versions in production count.
    records=paired_records,  # confidence per side, correct flag
    evaluated_at="2027-01-01T09:00:00Z",
    thresholds={"required_slices": ["general", "code"]},
)
print(calibration["verdict"], calibration["reasons"])

from fde_toolkit import evaluate_routing_promotion

routing = evaluate_routing_promotion(
    candidate={"name": "support-routing", "version": "1.1.0",
               "environment": "production",
               "model_name": "support-model",
               "model_version": "2.0.0",
               "model_digest": model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "config_digest": candidate_routing_digest,
               "num_experts": 32, "shared_experts": 1,
               "params_per_expert": 200_000_000,
               "hidden_size": 4096, "top_k": 2,
               "capacity_factor": 1.25,
               "scoring_function": "softmax",
               "normalize_router_weights": True,
               "expert_groups": 8, "groups_per_token": 2,
               "balancing_method": "bias_update",
               "bias_update_rate": 0.001, "bytes_per_param": 2,
               "reference_batch_tokens": 4096,
               "declared_expert_capacity": 320,
               "declared_total_expert_parameters": 6_600_000_000,
               "declared_active_parameters_per_token": 600_000_000,
               "declared_active_expert_fraction": 0.090909,
               "declared_dispatch_combine_bytes_per_token": 32768,
               "declared_dropped_fraction": 0.0,
               "declared_load_imbalance_ratio": 1.0,
               "declared_normalized_entropy": 1.0,
               "declared_dead_expert_fraction": 0.0,
               "measured_at": "2026-12-30T09:00:00Z",
               "rollback_config_digest":
                   baseline_routing_digest},
    baseline={"name": "support-routing", "version": "1.0.0",
              "environment": "production",
              "model_name": "support-model",
              "model_version": "2.0.0",
              "model_digest": model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "config_digest": baseline_routing_digest,
              "num_experts": 32, "shared_experts": 1,
              "params_per_expert": 200_000_000,
              "hidden_size": 4096, "top_k": 2,
              "capacity_factor": 1.0,
              "scoring_function": "softmax"},
    surfaces=serving_surfaces,  # scoring, top k, placement, memory
    # Only batch records pinned to both versions in production
    # count.
    records=paired_records,  # expert counts, dropped, quality
    evaluated_at="2027-01-01T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"]},
)
print(routing["verdict"], routing["reasons"])

from fde_toolkit import evaluate_context_promotion

context = evaluate_context_promotion(
    candidate={"name": "support-context", "version": "1.1.0",
               "environment": "production",
               "model_name": "support-model",
               "model_version": "2.0.0",
               "model_digest": model_digest,
               "tokenizer_digest": tokenizer_files_digest,
               "config_digest": candidate_context_digest,
               "num_layers": 32, "num_kv_heads": 8,
               "head_dim": 128,
               "original_context_tokens": 8192,
               "max_context_tokens": 32768,
               "scaling_method": "yarn",
               "scaling_factor": 4.0, "rope_theta": 500000.0,
               "declared_effective_rope_theta": 500000.0,
               "declared_attention_factor": 1.138629,
               "overflow_policy": "reject",
               "kv_bytes_per_element": 2,
               "declared_extension_factor": 4.0,
               "declared_kv_bytes_per_token": 131072,
               "declared_kv_bytes_at_max_context": 4294967296,
               "declared_long_score_mean": 0.879556,
               "declared_worst_bucket_score": 0.86,
               "declared_max_prompt_tokens": 32320,
               "declared_position_coverage_fraction": 0.986328,
               "measured_at": "2026-12-30T09:00:00Z",
               "rollback_config_digest":
                   baseline_context_digest},
    baseline={"name": "support-context", "version": "1.0.0",
              "environment": "production",
              "model_name": "support-model",
              "model_version": "2.0.0",
              "model_digest": model_digest,
              "tokenizer_digest": tokenizer_files_digest,
              "config_digest": baseline_context_digest,
              "num_layers": 32, "num_kv_heads": 8,
              "head_dim": 128,
              "original_context_tokens": 8192,
              "max_context_tokens": 8192,
              "scaling_method": "none",
              "scaling_factor": 1.0, "rope_theta": 500000.0},
    surfaces=serving_surfaces,  # method, window, concurrency
    # Short records pair against the incumbent inside its
    # window; long records past it carry candidate scores and
    # answer positions only.
    records=measured_records,
    evaluated_at="2027-01-01T09:00:00Z",
    thresholds={"required_slices": ["general", "code", "math"]},
)
print(context["verdict"], context["reasons"])

from fde_toolkit import evaluate_canary

decision = evaluate_canary(
    baseline={"traces": summary, "rag": report},
    canary={"traces": canary_summary, "rag": canary_report},
    thresholds={"min_canary_traces": 500},
)
print(decision["verdict"], decision["reasons"])
```

## Design choices worth knowing

- Faithfulness is a transparent heuristic, not a model judge. A sentence
  counts as supported when enough of its content words appear in the
  contexts and every number in it appears in the contexts. Invented figures
  are flagged strictly because they are a common and costly failure. Use
  the flags to route cases to human review or a stronger judge; a passing
  score does not prove an answer is correct.
- Citations use bracket form, for example `[policy-refunds]`. Coverage is
  cited sentences over all sentences. A citation to a source that was not
  retrieved counts as invalid.
- Prompt versions are immutable. Registering the same name and version with
  different text raises an error, so an eval result always points at
  exactly one prompt.
- Eval comparison knows which metrics are lower-is-better (latency, cost,
  error rate) and refuses a verdict when either run has too few cases.
  The default minimum is 20 cases; set it to match your eval set.
- Unpriced traces are counted, never treated as free. Cost needs a price
  table you supply, in USD per 1M input and output tokens, or an explicit
  `cost_usd` on each trace.
- Readiness blockers beat the score. A required item marked missing makes
  the verdict `not_ready` even at a 95 percent weighted score. Unanswered
  items count as missing, so an untouched checklist scores zero.
- The deployment gate fails closed. A missing or empty readiness,
  trace, or RAG section fails its checks with an explicit reason
  instead of being skipped, and every check is always reported with
  its observed value and threshold. Cost completeness is priced
  traces over all traces and defaults to requiring 1.0, so unpriced
  traces fail the gate rather than reading as free. The gate only
  proves the supplied signals met the supplied thresholds; it does
  not prove the thresholds are right or the deployment is safe.
- The canary decision compares deltas, not absolutes, and each
  guardrail has two thresholds: crossing the first holds the
  rollout, crossing the second rolls it back. Error rate,
  faithfulness, and recall deltas are absolute fractions; latency
  and cost deltas are relative to the baseline. Missing sections,
  unusable fields, unpriced traces behind a cost mean, and samples
  below the configured minimums all fail closed to hold, and a
  rollback verdict only comes from a guardrail measured on an
  adequate sample, so a handful of unlucky traces cannot trigger
  one. It is a heuristic over summary numbers, not a statistical
  test: it does not model variance, traffic mix shift, or whether
  the baseline and canary windows are comparable.
  `eval/run_canary_eval.py` measures the decision rule on seeded
  synthetic scenarios.
- The shadow comparison is paired and statistical where the canary
  decision is neither. Records join on `request_id`, so traffic mix
  and request difficulty cancel out of the paired differences. Each
  guardrail (error rate, latency, cost, quality) is a
  non-inferiority test: the confidence interval on the mean paired
  difference must sit entirely inside the margin to pass, entirely
  beyond it to reject, and an interval straddling the margin holds
  for more shadow traffic. That means a point estimate inside the
  margin can still hold, and a point estimate beyond it can hold
  instead of rejecting; both are the sample saying it cannot tell
  yet, and shadow traffic is cheap. Join integrity fails closed and
  outranks a rejection: duplicate ids, a low match rate, missing
  fields, partial cost or quality coverage, and undersized samples
  all hold, because a candidate that is not serving users never
  needs a verdict on a broken join. Intervals are normal
  approximations with no multiple comparison correction, and
  repeatedly checking as pairs accumulate makes the stated
  confidence optimistic; the docs in the module say so plainly.
  `eval/run_shadow_eval.py` measures the decision rule on seeded
  synthetic scenarios, including both straddle cases.
- The inference budget gate is absolute where shadow and canary
  are relative. Cost is per successful task: failed attempts stay
  in the numerator and only successes count in the denominator, so
  a candidate that is cheap because it fails does not look
  efficient, and the success rate floor guards the same trick from
  the other side. KV cache hit rate is token weighted (cached
  input tokens over input tokens), so many small cached prompts
  cannot hide one huge uncached one, and cached tokens are billed
  at the cached price only when the price table gives one; a table
  without a cache price never invents a discount. Every budget is
  judged by confidence interval (delta method for the two ratios,
  order statistics for p95, Wilson for success rate): the whole
  interval inside the budget passes, entirely beyond it fails, and
  straddling it holds for more records. Budgets have no defaults,
  because an absolute dollar or millisecond figure belongs to the
  deployment, and a run with no budget set holds instead of
  passing vacuously. Duplicate task ids, cached tokens above
  input tokens, unknowable success, partial field coverage, and
  unpriced records all hold, and integrity holds outrank an over
  budget verdict. `eval/run_inference_budget_eval.py` measures the
  decision rule on seeded synthetic scenarios, including a bimodal
  cost distribution whose mean sits on the budget.
- The checkpoint promotion gate decides before serving, where the
  shadow, budget, and canary gates cannot see the failure modes of
  a fine-tune. Contamination is checked four ways: a shared record
  id, exact text after case, punctuation, and whitespace
  normalization, near duplicate text by word shingle containment
  (so an eval case embedded in a longer training document counts,
  while boilerplate shingles shared by much of the training set
  are excluded so a shared template does not make every pair look
  alike), and a shared group id, which catches a source document
  split across train and eval when no single record matches.
  Record ids must be globally unique across both splits; prefix
  them per split if each split numbers its own rows. Eval
  regression is paired and per slice, because a headline gain can
  hide a collapsing slice, which is how forgetting ships. Missing
  lineage, missing records, partial text coverage, a manifest
  count that disagrees with the records supplied, scored cases
  that are not the eval records checked, duplicate ids, and an
  interval straddling a margin all hold. A measured violation
  rejects even when other evidence is missing, because a leaked
  eval case or a tokenizer mismatch is definitive on its own.
  Text comparison is lexical: a paraphrased or translated eval
  case will not be flagged, and neither will contamination that
  arrived through base model pretraining data, which the gate
  never sees. `eval/run_checkpoint_gate_eval.py` measures the
  decision rule on seeded synthetic scenarios, including the
  paraphrase family that promotes as a documented limit.
- The prompt and config promotion gate decides at promotion time,
  where the registry only versions and compares and the serving
  gates only judge live signals. Promotion requires attached eval
  evidence: a suite name, a sample size per side, and a pass rate
  or score with an interval per side. Pass counts get a Wilson
  interval computed by the gate; a supplied interval must state its
  confidence level, contain its own score, and, for a pass rate,
  not claim precision far beyond what the sample size supports.
  Evidence is pinned to the candidate and incumbent versions, and
  to the candidate content digest when recorded, so an eval run on
  an older edit rejects instead of promoting the current one.
  Duplicate suite records hold, because two records for one suite
  is how a worse run gets dropped. Regression is a non-inferiority
  test per suite against a stated tolerance: the whole interval
  for the change inside the tolerance passes, entirely beyond it
  rejects, and straddling it holds for a larger eval set. The
  rollback target is recorded before promotion, with name, version,
  and digest, and must not be the candidate itself. Missing
  evidence, undersized samples, a missing required suite, and no
  rollback target all hold; a measured violation rejects even when
  other evidence is missing. The decision records as an evidence
  bundle in the same style as the deployment gate bundle, verified
  by digest check plus gate recomputation, with optional HMAC
  signing. Evidence is aggregate, so the change interval treats the
  sides as independent samples and is wider than a paired analysis;
  that errs toward holding. The gate cannot tell whether the suite
  resembles production traffic. `eval/run_prompt_gate_eval.py`
  measures the decision rule on seeded synthetic scenarios,
  including the wrong suite family that promotes as a documented
  limit.
- The SLO burn gate watches the error budget after launch, where
  the canary decision only compares a candidate against a baseline
  and the inference budget gate only prices a candidate. Burn rate
  is the observed bad event rate over the rate the SLO allows, so
  1 spends the budget exactly as fast as the SLO window permits.
  Each window is judged by a Wilson interval scaled into burn
  units: the whole interval at or above the fast threshold (14.4
  by default) or the slow threshold (3 by default) alerts, the
  whole interval below the slow threshold is within budget, and a
  straddling interval holds for more events instead of paging on
  a guess. That means a point estimate above the fast threshold
  can still hold on a small window. No windows, a missing required
  window, duplicate names, unknown fields, inconsistent counts,
  and undersized windows all hold; a confirmed burn still alerts
  when another window is broken. A supplied remaining budget
  fraction is checked against a floor (zero by default, so an
  exhausted budget alerts) and projected per window into hours
  until exhaustion if that burn continues. Windows usually
  overlap, so per window consumption must not be summed.
  `eval/run_slo_burn_eval.py` measures the decision rule on seeded
  synthetic scenarios, including the wrong bad event definition
  family that stays within budget as a documented limit.
- The embedding promotion gate decides at index takeover time,
  where the RAG eval only scores retrieval quality and the prompt
  gate only versions prompts. Index failures are mostly agreement
  failures: a writer embedding documents with one model while the
  reader embeds queries with another returns neighbours that mean
  nothing and raises no error, and the same holds for a dimension,
  normalization, or distance metric shipped to one side first, or
  a model swapped in place under the incumbent index version so
  no record shows the space changed. The gate checks writer and
  reader agreement with the candidate identity field by field, and
  a measured disagreement rejects. Backfill coverage and the stale
  fraction hold instead of rejecting, because an unfinished
  re-embedding can finish, while promoting before it does silently
  drops the unindexed tail from results. Probe vectors read back
  from the candidate index turn declared dimension and unit
  normalization from claims into evidence: a dimension mismatch, a
  non-finite value, a zero vector, or norms far from 1 under a
  unit claim reject. Recall evidence is pinned to the candidate
  and incumbent index versions and the candidate model, judged per
  suite and slice as a non-inferiority test against a stated
  tolerance, with hit counts getting a Wilson interval from the
  gate. The rollback target is recorded before promotion and must
  not be the candidate itself. Missing declarations, missing or
  undersized recall evidence, duplicate suite records, and a
  straddling interval all hold; a measured violation rejects even
  when other evidence is missing. The gate cannot prove the writer
  and reader declarations describe the deployed code, that the
  probe sample came from the whole index rather than one healthy
  shard, or that the judged queries resemble production queries.
  `eval/run_embedding_gate_eval.py` measures the decision rule on
  seeded synthetic scenarios, including the wrong suite family
  that promotes as a documented limit.
- The rollback readiness gate decides whether the rollback target
  the other gates record can actually be restored. A recorded
  target fails in quiet ways: retention deletes the artifact, the
  rehearsal on file restored a different pair of versions, the
  restore takes longer than the incident budget, or the candidate
  wrote state the incumbent cannot read. The gate checks identity
  agreement across candidate, incumbent, and target with digests,
  target availability, and state change reversibility, where an
  irreversible change without a verified compensation is not ready
  because restoring the artifact cannot undo it. Rehearsals count
  only when pinned to the exact candidate and target versions, the
  success rate is judged by a Wilson interval against a floor (so
  three clean rehearsals hold instead of reading as proof), the
  slowest successful restore is judged against the budget rather
  than the fastest or the mean, and the latest rehearsal must have
  succeeded recently, in the required environment when one is set,
  with named smoke checks passing and no records lost. Missing,
  stale, duplicated, or unpinned evidence holds; a measured
  violation is not ready even when other evidence is missing. The
  gate cannot prove the rehearsals ran where the records claim or
  that the state change list is complete; an undeclared schema
  change is invisible to it. `eval/run_rollback_gate_eval.py`
  measures the decision rule on seeded synthetic scenarios,
  including the undeclared state change family that reads ready as
  a documented limit.
- The flag readiness gate decides whether the kill switch can be
  pulled, where the rollback gate decides whether the target can
  be restored. A flag fails in quiet ways: a surface reads it only
  at startup, caches it longer than the incident budget, falls
  back to the enabled state when the flag service is unreachable,
  or reads the same flag name in another environment, and the
  flag itself may have no owner, no expiry date, a non-safe
  default, or a safe state equal to the enabled state. The gate
  checks flag identity with owner and expiry, surface agreement
  on flag, environment, and configuration digest, evaluation mode
  and cache lifetime against the propagation budget, and fallback
  state. Drills count only when pinned to the exact flag and
  environment, the success rate is judged by a Wilson interval
  against a floor (so three clean drills hold instead of reading
  as proof), the slowest successful flip is judged against the
  budget rather than the fastest or the mean, and the latest drill
  must have succeeded recently, observed the safe state, and
  verified every declared surface. Missing, stale, duplicated, or
  unpinned evidence holds; a measured violation is not ready even
  when other evidence is missing. The gate cannot prove the
  drills ran where the records claim or that the surface list
  names every reader; an undeclared reader is invisible to it.
  `eval/run_flag_gate_eval.py` measures the decision rule on
  seeded synthetic scenarios, including the undeclared surface
  family that reads ready as a documented limit.
- The tokenizer pinning gate decides whether the serving stack
  around the weights agrees with the weights, where the checkpoint
  gate only checks that a fine-tuned checkpoint kept its baseline
  tokenizer. A pairing fails in quiet ways: a surface loads the
  tokenizer from a floating revision, renders prompts with a chat
  template from another release, stops generation on a token the
  model never emits to finish, or advertises a context past the
  model maximum so long requests truncate instead of failing. The
  gate checks model identity with a pinned revision, both digests,
  vocabulary and special token agreement, and stop tokens
  including the end of sequence id, then surface agreement on the
  whole pairing. Probes count only when pinned to the exact model
  version and environment, the success rate is judged by a Wilson
  interval against a floor (so three clean probes hold instead of
  reading as proof), and the latest successful probe must match
  the expected golden token digest, the observed end of sequence
  id and vocabulary, and verify every declared surface. Missing,
  stale, duplicated, or unpinned evidence holds; a measured
  violation is not ready even when other evidence is missing. The
  gate cannot prove the probes ran where the records claim, that
  the surface list names every place the model is served, or that
  the pinned pairing is the right one for the weights; a pairing
  can be consistently wrong, and an undeclared surface is
  invisible to it. `eval/run_tokenizer_gate_eval.py` measures the
  decision rule on seeded synthetic scenarios, including the
  undeclared surface family that reads ready as a documented
  limit.
- The quantization promotion gate decides whether a compressed
  artifact may replace its full precision baseline, where the
  inference budget gate only prices a candidate against absolute
  budgets. Compression fails in quiet ways: the artifact comes
  from a different base model or tokenizer than the baseline, so
  the comparison measures a model swap; the declared size does
  not match the stated bit width and parameter count, so the
  saving is a label; calibration ran on the eval set, so the
  quality number is memorized; quality holds on average while
  one slice collapses; or output gets longer and eats the
  latency win. The gate checks identity agreement, size
  arithmetic against parameter count times bits over eight,
  compression and peak memory ratios with device headroom, and
  calibration named by digest, sized, and disjoint from the
  eval cases. Paired records count only when pinned to both
  versions in the candidate environment, and quality, latency,
  output length, and error rate are judged by interval, quality
  per slice as well as overall. Missing, stale, duplicated, or
  unpinned evidence holds; a measured violation rejects even
  when other evidence is missing. The gate cannot prove the
  records ran on the hardware the memory numbers describe, that
  the slices cover production traffic, or that the scores mean
  anything beyond the scale they were supplied on.
  `eval/run_quantization_gate_eval.py` measures the decision
  rule on seeded synthetic scenarios, including the undeclared
  slice family that promotes as a documented limit. No model
  was quantized and no GPU was measured for that eval.
- The speculative decoding promotion gate decides whether a
  draft model may replace the incumbent draft on the same
  target model, where the inference budget gate only prices a
  candidate against absolute budgets. A pairing fails in quiet
  ways: the draft was trained for another target revision, so
  acceptance collapses; its vocabulary or context does not
  match the target, so token ids or long requests break the
  claim; the verification mode does not preserve the target
  distribution, so the deployment serves draft tokens under
  the target name; the draft is nearly target sized, so the
  speedup is spent drafting; or the acceptance rate in the
  launch note does not match the proposed and accepted counts
  in the records. The gate checks identity agreement, draft
  vocabulary and context coverage, draft size and draft length
  ceilings, verification mode against sampling mode, pairing
  memory with a headroom floor, and surface support, draft
  length, and memory after the swap. Acceptance counts must
  satisfy the speculation arithmetic, and paired records count
  only when pinned to both versions in the candidate
  environment, with acceptance rate, quality per slice as well
  as overall, latency ratio against a speedup ceiling, output
  length, and error rate judged by interval. Missing, stale,
  duplicated, or unpinned evidence holds; a measured violation
  rejects even when other evidence is missing. The gate cannot
  prove verification actually ran in the stated mode, that
  acceptance counts were counted the same way on every surface,
  or that the slices cover production traffic.
  `eval/run_speculative_gate_eval.py` measures the decision
  rule on seeded synthetic scenarios, including the undeclared
  slice family that promotes as a documented limit. No model
  was served for that eval.
- The prompt cache promotion gate decides whether a cached
  prefix configuration may replace the incumbent on the same
  model, where the inference budget gate only prices a
  candidate against absolute budgets. A cache configuration
  fails in quiet ways: the stable prefix sits below the
  minimum cacheable length, so nothing is ever stored; the
  breakpoint leaves an unaligned tail that is recomputed on
  every request; the time to live outlasts what surfaces keep,
  so reuse is claimed for expired entries; the cache is shared
  across tenants, so one tenant prefix can be read back by
  another; the write price is never repaid because the prefix
  is read too few times; or the hit rate and savings in a
  launch note do not match the token counts, because cached
  tokens cannot exceed the block aligned cacheable prefix and
  billed cost is arithmetic over cached, written, and uncached
  tokens at the stated prices. The gate checks identity
  agreement, cacheable length, block alignment, time to live,
  isolation, pricing break even, and surface support, prefix
  length, time to live, and capacity. Token accounting must
  satisfy the cache arithmetic, reads must name the candidate
  namespace with an entry age inside the time to live, and
  paired records count only when pinned to both versions in
  the candidate environment, with hit rate, cost savings,
  quality per slice as well as overall, latency ratio against
  a speedup ceiling, output length, and error rate judged by
  interval. Missing, stale, duplicated, or unpinned evidence
  holds; a measured violation rejects even when other evidence
  is missing. The gate cannot prove the cached state came from
  the prefix its digest names, that the namespace was enforced
  by the serving stack rather than merely recorded, or that
  the slices cover production traffic.
  `eval/run_prompt_cache_gate_eval.py` measures the decision
  rule on seeded synthetic scenarios, including the undeclared
  slice family that promotes as a documented limit. No model
  was served and no cache was read for that eval. A scheduler
  configuration fails in quiet ways too: the batched token
  budget sits below the sequence cap, so decode cannot give
  every running sequence its token; an unchunked prompt does
  not fit in one step; a prefill chunk eats the budget decode
  needs; the memory fraction leaves nothing for the KV cache,
  or the declared capacity and block count are not what the
  memory arithmetic implies; the sequence cap overcommits the
  usable cache until the engine lives on preemptions; swap
  space cannot hold one full length sequence; priority
  scheduling without aging starves low priority traffic; or
  peak measurements exceed the caps they claim to run under.
  The gate checks identity and context agreement, step and
  prefill arithmetic, capacity recomputed from declared bytes,
  admission guarantee and overcommit, swap and aging, and
  surface support, caps, block size, and GPU memory. Peak
  running sequences, batched tokens, resident KV tokens and
  blocks, and queue wait inside time to first token inside
  latency must satisfy the scheduler arithmetic, a declared
  throughput gain must match the records, and paired records
  count only when pinned to both versions in the candidate
  environment, with throughput ratio, latency and slice
  latency, time to first token, queue wait, preemptions,
  quality per slice as well as overall, output length, and
  error rate judged by interval. The gate cannot prove the
  serving stack enforced the declared caps, that the KV bytes
  per token describe the loaded attention layout, or that the
  load shape covers production traffic.
  `eval/run_scheduler_gate_eval.py` measures the decision rule
  on seeded synthetic scenarios, including the undeclared
  slice family that promotes as a documented limit. No model
  was served and no scheduler ran for that eval.
  A recalibration fails in quiet ways too: the mapping is
  fitted on the eval cases, so the reported calibration error
  measures memorization; the headline ECE is copied from an
  older run or computed at a bin count nobody declared, so it
  does not recompute from the records; a constant confidence
  near the base rate posts a small ECE while ranking nothing;
  one slice stays overconfident while the average looks fine;
  or high confidence answers get less reliable while the
  average gap improves. The gate checks identity agreement,
  mapping shape and monotonicity, fit provenance disjoint
  from the eval cases, and surface method support and bin
  limit. Declared ECE, Brier, mean confidence, and accuracy
  must recompute from the paired records at the declared bin
  count, ECE is judged by a deterministic paired bootstrap
  interval against a ceiling, and maximum bin gap, signed
  gap, per slice calibration, Brier and log loss skill
  against the base rate, confidence AUC and sharpness,
  selective coverage and covered accuracy, high confidence
  error rate, bin accuracy monotonicity, and paired ECE and
  Brier improvement intervals must each clear their bound.
  The gate cannot prove the correctness labels are right,
  that the fit ids supplied are the whole fit set, or that
  the eval slices cover production traffic, and ECE values
  compare only at the same bin count.
  `eval/run_calibration_gate_eval.py` measures the decision
  rule on seeded synthetic scenarios, including clean near
  misses that promote and the undeclared slice family that
  promotes as a documented limit. No model was served and
  no answer was scored for that eval.
  A routing change fails in quiet ways too: one hot expert
  saturates its capacity and tokens past the cap are dropped,
  so answers lose the expert computation they were routed to
  while latency improves because dropped tokens do less work;
  a few experts take nearly every token while the rest sit
  resident in memory and unused; the declared expert capacity
  does not match the capacity factor arithmetic, so the drop
  rate in production is not the one the launch note priced;
  router weights are left unnormalized above top k one, so
  the expert contribution scale drifts; or the expert parallel
  degree does not divide the expert count, so the placement
  the memory estimate assumed cannot be built. The gate checks
  identity and architecture agreement, routing shape, group
  limited routing, and load balancing, capacity factor and
  padding, and declared capacity, parameter counts, and
  dispatch combine payload recomputed from the declared
  architecture, plus surface scoring and top k support,
  expert parallel placement, and per device resident bytes.
  Paired batch records count only when pinned to both versions
  in the candidate environment, assignment accounting must
  reconcile accepted plus dropped against tokens times top k
  with no expert past capacity and no dropped assignments
  while no expert is full, and dropped fraction, load
  imbalance in aggregate and in the worst batch, normalized
  assignment entropy, dead expert fraction, and quality per
  slice as well as overall, latency ratio, output length, and
  error rate must each clear their bound, with declared
  routing numbers recomputed from the records. The gate cannot
  prove the assignment counts came from the declared router,
  that every layer routes like the aggregate counts, or that
  the measured batches cover production traffic, and capacity
  is checked as a uniform per expert cap.
  `eval/run_routing_gate_eval.py` measures the decision rule
  on seeded synthetic scenarios, including clean near misses
  that promote and the undeclared slice family that promotes
  as a documented limit. No model was served and no token was
  routed for that eval.
  A widened context window fails in quiet ways too: a scaling
  factor that does not match the extension leaves positions
  past the trained range encoded by a rule nobody evaluated; a
  needle test that only probes the near half of the window
  promotes a far end that was never measured, and retrieval
  degrades with position before it fails outright; the KV
  cache grows linearly with the window, so a window that fits
  one sequence refuses the concurrency the surface was sized
  for; a sliding window below the advertised context drops
  early tokens out of attention while the launch note claims
  the full span; and silent truncation turns an overlong
  prompt into a shorter prompt with material missing instead
  of an error. The gate checks identity and architecture
  agreement, extension factor against its ceiling, scaling
  method with the factor matched to the extension, effective
  RoPE theta and YaRN attention factor recomputed from the
  method, sliding window and overflow policy, and declared
  KV bytes recomputed from the architecture, plus surface
  method and window support and planned concurrency at the
  full window inside device memory. Records count only when
  pinned to both versions in the candidate environment and
  split at the incumbent window: long records must reach the
  coverage floor, cover every position bucket past the
  incumbent window, and clear long and worst bucket score
  floors with position degradation inside its bound, while
  short records must clear paired quality per slice as well
  as overall, latency ratio, output length, and error rate
  bounds, with declared long numbers recomputed from the
  records. Prompts past the window, baseline measurements on
  long records, and answer positions outside the prompt
  reject as records that cannot describe the run. The gate
  cannot prove the scores came from the declared model, that
  the long records probe material as hard as production
  documents, or that the measured prompts cover production
  traffic, and position buckets are prompt length bands, so
  answer material should sit across the prompt.
  `eval/run_context_gate_eval.py` measures the decision rule
  on seeded synthetic scenarios, including clean near misses
  that promote and the undeclared slice family that promotes
  as a documented limit. No model was served and no long
  prompt was run for that eval.
- Templates leave unfilled `{{placeholders}}` visible. A half-filled
  deployment doc should look half-filled.
- Evidence bundles make a gate decision auditable after the fact. A
  bundle records the input signals, the effective thresholds with
  defaults filled in, the gate report, caller metadata, and a SHA-256
  digest of each section over canonical JSON, so reformatting or
  reordering keys does not break verification. Verifying recomputes
  the gate from the bundled inputs and compares it with the stored
  report, so an edited verdict, observed value, input metric, or
  threshold is caught. Digests give integrity, not authenticity:
  anyone can rebuild a self-consistent bundle from altered inputs.
  The optional HMAC signature is what ties a bundle to a key holder,
  and verification fails closed when a signed bundle is checked
  without its key. A bundle of a failing gate is still valid
  evidence; verification says the record is intact, not that the
  deployment was safe. `eval/run_evidence_eval.py` measures this on
  seeded synthetic scenarios, including the unsigned full-rebuild
  case that is undetectable by design.

## Templates

The eight templates in `src/fde_toolkit/templates/` follow one engagement:

1. `01-customer-discovery` - problem, workflow, baseline, constraints
2. `02-use-case-qualification` - scored go or no-go with evidence
3. `03-data-readiness` - sources, quality, sensitivity, retrieval shape
4. `04-eval-plan` - eval set, metrics, thresholds, regression gate
5. `05-pilot-plan` - scope, success and stop criteria, feedback loop
6. `06-deployment-runbook` - release steps, rollback, common failures
7. `07-handoff` - where things live, operating rhythm, limitations
8. `08-success-review` - scoreboard against baseline and target

## Input formats

RAG eval file: a JSON list of objects with `case_id`, `question`, `answer`,
`retrieved_ids`, `relevant_ids`, `contexts`, and optional `source_ids`
(defaults to `retrieved_ids`).

OpenTelemetry file: OTLP JSON as exported by the collector file exporter
or an SDK JSON exporter. `load_traces_otlp` reads GenAI semantic
convention attributes (`gen_ai.request.model`, `gen_ai.operation.name`,
`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`; older token
spellings accepted), maps span timing to latency and error status plus
exception events to `status`/`error_type`, and skips spans without a
model attribute unless `include_non_genai=True`. Malformed spans raise
with their position in the payload, or are counted with
`skip_malformed=True`. The report includes `skipped_non_genai` and
`skipped_malformed` counts so dropped spans are never silent.

Traces file: JSON lines, one object per call with `trace_id`, `model`,
`latency_ms`, and optional `prompt_name`, `prompt_version`, `operation`,
`input_tokens`, `output_tokens`, `cost_usd`, `status`, `error_type`,
`timestamp`. `latency_s` is accepted and converted.

Readiness file: a JSON object mapping checklist item id to `done`,
`partial`, `missing`, or `na`. Run `fde-toolkit readiness --checklist`
for the item ids.

Prompt registry file: the JSON written by `PromptRegistry.save`, with
`prompts` and `evals` lists. See the synthetic example.

Evidence bundle file: the JSON written by `evidence build` or
`gate --bundle-out`, with `inputs`, `thresholds`, `gate`, `metadata`,
`digests`, and an optional `signature`. Verify it with
`evidence verify`; do not edit it by hand, since any edit is exactly
what verification detects.

Shadow config file: a JSON object with either `pairs` (pre-joined
records with `request_id` plus `baseline` and `candidate` mappings,
or flat `baseline_error` style fields) or separate `baseline` and
`candidate` record lists joined on `request_id`, plus an optional
`thresholds` object overriding any `ShadowThresholds` field. Each
record carries `error` (bool) or `status`, `latency_ms`, `cost_usd`,
and `quality` (a 0 to 1 per request score, for example
faithfulness). Missing fields and partial coverage hold the verdict:
that is the fail-closed rule working as intended.

Inference budget config file: a JSON object with `records` (one
object per task attempt: `success` or `error` or `status`,
`latency_ms`, `input_tokens`, `output_tokens`, `cached_tokens` for
input tokens served from the KV cache, optional `task_id`, and
either `cost_usd` or tokens priced by the table), an optional
`thresholds` object overriding any `InferenceBudgetThresholds`
field (the budgets; unset budgets are not checked, and none set
holds), and an optional `pricing` object: one flat row with
`input_per_1m`, `output_per_1m`, and optional
`cached_input_per_1m`, or a per model table keyed by each record
`model` field. Unpriced records hold the cost check: they are
never treated as free.

Checkpoint gate config file: a JSON object with `candidate`
lineage (`checkpoint_id`, `parent_checkpoint_id`,
`training_run_id`, `dataset_digest`, `config_digest`,
`tokenizer_digest`, optional `eval_dataset_digest`, `step`, and
`train_record_count`, the unique training record count the
manifest declares), `baseline` (`checkpoint_id` and
`tokenizer_digest`), either paired `scores` rows (`case_id`,
`slice`, `baseline_score`, `candidate_score`, scores in [0, 1])
or `baseline_scores` and `candidate_scores` lists joined on
`case_id`, `train_records` and `eval_records` (each with `id`,
`text` or prompt and completion style fields, and optional
`group_id` and `text_hash`), and an optional `thresholds` object
overriding any `CheckpointGateThresholds` field. Digests are
SHA-256 hex, with an optional `sha256:` prefix. Hash-only records
need `require_near_duplicate_check` set to false, which waives
near duplicate checking explicitly and leaves exact hash
comparison; both sides must use the same hashing. Any section may
be omitted, but omitted evidence holds the promotion: that is the
fail-closed rule working as intended.

Prompt gate config file: a JSON object with `candidate` and
`incumbent` identity (`kind` as `prompt` or `config`, `name`,
`version`, `content_digest` as full SHA-256 hex of the prompt text
or canonical config JSON, optional `model`), `eval_evidence` as
either a list of suite records or an object with a `suites` list
and pins (`candidate_version`, `incumbent_version`, optional
`candidate_digest` and `model`) applying to every suite, `rollback`
identity for the version to restore, and an optional `thresholds`
object overriding any `PromptGateThresholds` field. Each suite
record carries `suite`, optional `metric` (default `pass_rate`)
and `direction`, and `candidate` and `incumbent` sides (`baseline`
accepted for the incumbent), each with `n` and either `passes` or a
`score` with `ci_low`, `ci_high`, and `confidence`; flat
`candidate_n` style fields are accepted in place of nested sides.
Any section may be omitted, but omitted evidence holds the
promotion: that is the fail-closed rule working as intended. The
bundle written by `prompt-gate --bundle-out` is verified with
`prompt-gate-verify`; do not edit it by hand, since any edit is
exactly what verification detects.

SLO burn config file: a JSON object with `windows` (a list of
objects with `window_hours`, at least two of `total_events`,
`bad_events`, and `good_events`, and an optional `name`), an
optional `thresholds` object overriding any `SloBurnThresholds`
field (including `slo_target` and `required_window_names`), and an
optional `budget_remaining_fraction` between 0 and 1. Any window
may be omitted, but omitted or undersized windows hold the verdict:
that is the fail-closed rule working as intended.

Embedding gate config file: a JSON object with `candidate` and
`incumbent` identity (`index_name`, `index_version`,
`embedding_model`, `dimension`, `normalization` as `unit` or
`none`, `distance_metric` as `cosine`, `dot_product`, or
`euclidean`), `writer` and `reader` identity in the same shape,
`recall_evidence` as either a list of suite records or an object
with a `suites` list and pins (`candidate_index_version`,
`incumbent_index_version`, `candidate_embedding_model`) applying
to every suite, `coverage` (`indexed_documents`,
`expected_documents`, `stale_documents`), `probe_vectors` (a list
of vectors read back from the candidate index, as bare number
lists or objects with `id` and `vector`), `rollback` identity for
the index to restore, and an optional `thresholds` object
overriding any `EmbeddingGateThresholds` field. Each recall suite
record carries `suite`, `k`, optional `slice`, and `candidate` and
`incumbent` sides, each with `n` and either `hits` or a `recall`
score with `ci_low`, `ci_high`, and `confidence`. Any section may
be omitted, but omitted evidence holds the promotion: that is the
fail-closed rule working as intended.

Rollback gate config file: a JSON object with `candidate`,
`incumbent`, and `rollback_target` identity (`kind`, `name`,
dotted numeric `version`, `digest`, and `artifact_available` on the
target), `state_changes` (a list of records with `name`, optional
`kind`, `reversibility` as `reversible`, `compensating`, or
`irreversible`, and `compensation_verified`; an empty list claims
the candidate changes no state), `rehearsals` (a list of records
with `rehearsal_id`, `from_version`, `to_version`, optional
`from_digest` and `to_digest`, `environment`, `completed_at`,
`duration_seconds`, `outcome` as `success`, `failure`, or
`partial`, `smoke_checks` as named `passed` records, and
`data_loss_records`), `evaluated_at` as an ISO 8601 timestamp the
rehearsal age is judged at, and an optional `thresholds` object
overriding any `RollbackGateThresholds` field. Any section may be
omitted, but omitted evidence holds the verdict: that is the
fail-closed rule working as intended.

Flag gate config file: a JSON object with `flag` identity
(`name`, `environment`, `config_digest`, `owner`, `enabled_state`,
`safe_state`, `default_state`, `expires_at`), `surfaces` (a list of
records with `name`, `flag_name`, `environment`, `config_digest`,
`evaluation_mode` as `dynamic`, `cached`, or `startup_only`,
`cache_ttl_seconds` for cached readers, and `fallback_state`),
`drills` (a list of records with `drill_id`, `flag_name`,
`environment`, `config_digest`, `completed_at`,
`propagation_seconds`, `outcome` as `success`, `failure`, or
`partial`, `observed_state`, `verified_surfaces`, and
`failed_surfaces`), `evaluated_at` as an ISO 8601 timestamp the
drill age and flag expiry are judged at, and an optional
`thresholds` object overriding any `FlagGateThresholds` field. Any
section may be omitted, but omitted evidence holds the verdict:
that is the fail-closed rule working as intended.

Tokenizer gate config file: a JSON object with `model` identity
(`name`, `version`, `environment`, `tokenizer_name`,
`tokenizer_version`, `tokenizer_revision`, `tokenizer_digest` and
`chat_template_digest` as 64 character SHA-256 hex digests,
`vocab_size`, `bos_token_id`, `eos_token_id`, `pad_token_id`,
`stop_token_ids`, `max_context_tokens`), `surfaces` (a list of
records with `name`, `model_name`, `model_version`, and the same
pairing fields), `probes` (a list of records with `probe_id`,
`model_name`, `model_version`, `environment`, both digests,
`completed_at`, `outcome` as `success`, `failure`, or `partial`,
`verified_surfaces`, `failed_surfaces`, `observed_eos_token_id`,
`observed_vocab_size`, `expected_token_digest`, and
`observed_token_digest`), `evaluated_at` as an ISO 8601 timestamp
the probe age is judged at, and an optional `thresholds` object
overriding any `TokenizerGateThresholds` field. Any section may
be omitted, but omitted evidence holds the verdict: that is the
fail-closed rule working as intended.

Quantization gate config file: a JSON object with `candidate`
identity (`name`, `version`, `environment`, `base_model_name`,
`base_model_version`, `base_model_digest`, `tokenizer_digest`,
`artifact_digest` as 64 character SHA-256 hex digests, `method`,
`bits`, `group_size`, `scheme`, `parameter_count`,
`weight_bytes`, `peak_memory_bytes`, `device_memory_bytes`,
`calibration_dataset_digest`, `calibration_sample_count`,
`calibration_record_ids`, `eval_dataset_digest`, `measured_at`,
`rollback_artifact_digest`), `baseline` identity (the same base
fields plus `precision`, `bits`, `weight_bytes`,
`peak_memory_bytes`), `records` (paired rows with `case_id`,
`slice`, `candidate_version`, `baseline_version`, `environment`,
both artifact digests, `baseline_score` and `candidate_score`
on a zero to one scale, both latencies in milliseconds, both
output token counts, and both success flags), `evaluated_at`
as an ISO 8601 timestamp the measurement age is judged at, and
an optional `thresholds` object overriding any
`QuantizationGateThresholds` field. Any section may be
omitted, but omitted evidence holds the verdict: that is the
fail-closed rule working as intended.

Canary config file: a JSON object with `baseline` and `canary`
sections, each holding `traces` (a `summarize_traces` result) and
`rag` (an `evaluate_rag_dataset` result), plus an optional
`thresholds` object overriding any `CanaryThresholds` field. Flat
aliases accepted by the gate are accepted here too. Any section may
be omitted, but omitted evidence holds the rollout: that is the
fail-closed rule working as intended.

Gate config file: a JSON object with `readiness` (a `score_readiness`
result), `traces` (a `summarize_traces` result), `rag` (an
`evaluate_rag_dataset` result), and an optional `thresholds` object
overriding any `GateThresholds` field. Flat aliases such as
`error_rate`, `p95_latency_ms`, `cost_completeness`, `recall`,
`faithfulness`, and `citation_coverage` are accepted for hand-written
configs. Any section may be omitted, but omitted sections fail the
gate: that is the fail-closed rule working as intended.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Requires Python 3.10 or newer. No runtime dependencies.

## Limitations

- Heuristic faithfulness misses paraphrase level errors and subtle
  misreadings of a correct context. Pair it with sampled human review.
- Percentiles are nearest-rank, which is exact for the sample you have and
  makes no claim about the tail beyond it.
- Gate thresholds are starting points, not standards. Set them with
  the deployment owner, and raise `min_traces` and `min_rag_cases`
  so a verdict never rests on a handful of samples.
- Canary deltas are only as meaningful as the windows behind them.
  A canary slice with different traffic mix, prompt mix, or time of
  day than the baseline can pass or fail for reasons that have
  nothing to do with the change being rolled out. Segment the trace
  summaries before comparing when mix shift is plausible, and set
  the minimum samples from the traffic volume, not from habit.
- Shadow intervals describe the mean paired difference, not the
  tail. A candidate with the same mean latency and a worse p95 can
  advance here and should be caught by the canary guardrails, which
  watch p95. Read the reported median paired difference next to the
  mean when latency or cost is heavy tailed, set the margins and
  the minimum pairs before looking at the verdict, and do not keep
  re-checking until it advances; that peeking spends the confidence
  the interval claims.
- Inference budget intervals are approximations with no multiple
  comparison correction, and cost is only as honest as the price
  table: fixed serving cost, retries outside the records, and
  discounts not in the table are excluded. A cache hit says tokens
  were reused, not that reuse was correct; a stale prefix can hit
  the cache and still be wrong. Set the budgets before looking at
  the verdict, and do not keep re-checking until it passes.
- Checkpoint gate intervals are normal approximations with no
  multiple comparison correction across slices, and slices below
  the slice minimum are reported but not judged unless named in
  `required_slices`, so name every retention slice there. The
  gate checks the records supplied against the declared training
  count, but it cannot prove the supplied records are the ones
  the digest was computed over; that binding belongs to the
  training pipeline. It also says nothing about whether the
  training data was licensed or consented.
- Prompt gate evidence is aggregate, not per case, so the change
  interval treats candidate and incumbent as independent samples.
  When both sides ran the same cases, a paired analysis would be
  tighter; this gate errs toward holding, and the shadow and
  checkpoint gates are the paired tools. A supplied interval is
  taken at its stated confidence apart from the sanity checks, and
  no interval here proves the suite measures what production needs.
  Name every suite that must pass in `required_suites`, set the
  tolerance before looking at the evidence, and make sure the
  content digest is computed over the artifact that will ship.
- SLO burn thresholds are starting points, not standards, and the
  gate cannot audit what counts as a bad event: define bad events
  so real failures count, or calm windows prove nothing. The
  exhaustion projection assumes the burn rate and traffic mix stay
  put, and repeatedly re-checking as events accumulate makes the
  stated confidence optimistic. Set the thresholds and the minimum
  events with the service owner before looking at the verdict.
- Embedding gate declarations are only as honest as the systems
  reporting them. Read writer and reader identity from the running
  configuration, draw probe vectors across shards and document
  ages rather than from the newest segment, and judge recall on
  queries that resemble production, including the slices where
  retrieval is weakest. A dimension or model change needs a full
  re-embedding behind the coverage number; the gate checks the
  fraction, not which documents are missing, and the missing tail
  is rarely random.
- Rollback gate evidence is a ledger the caller supplies. The gate
  cannot prove a rehearsal ran where or when the record claims,
  that smoke checks cover what production needs, or that the state
  change list names every change the candidate makes; an undeclared
  schema change reads as no change at all. Rehearse in an
  environment that resembles production, name the smoke checks an
  incident would actually run, and set the success floor, restore
  budget, and rehearsal age limit before looking at the ledger, and
  do not keep rehearsing until the interval passes and then stop.
- Flag gate evidence is a ledger the caller supplies. The gate
  cannot prove a drill ran where or when the record claims, that
  the surface list names every reader of the flag, or that the
  safe state is itself healthy; an undeclared reader reads as no
  reader at all. Read surface declarations from the running
  configuration, drill in an environment that resembles
  production, and set the success floor, propagation budget, and
  drill age limit before looking at the ledger, and do not keep
  drilling until the interval passes and then stop.
- Tokenizer gate evidence is a ledger the caller supplies. The
  gate cannot prove a probe ran where or when the record claims,
  that the surface list names every place the model is served, or
  that the golden prompts cover the inputs production sends; an
  undeclared surface reads as no surface at all, and a pairing
  every surface agrees on can still be the wrong pairing for the
  weights. Read surface declarations from the running
  configuration, compute both digests over the files that will
  actually load, probe in an environment that resembles
  production, and set the success floor and probe age limit before
  looking at the ledger, and do not keep probing until the
  interval passes and then stop.
- Speculative gate declarations are only as honest as the
  systems reporting them. The gate checks the stated
  verification mode against the sampling mode and the
  acceptance counts against the speculation arithmetic, but it
  cannot prove verification ran in that mode, that proposed
  and accepted tokens were counted the same way on every
  surface, or that the draft weights are the ones the digest
  names. Read identity and surface limits from the running
  configuration, measure acceptance on traffic that resembles
  production including the longest contexts, and set the
  speedup ceiling and acceptance floor before looking at the
  verdict.
- Calibration gate records are only as honest as the labels
  and confidence stream supplied. The gate recomputes every
  headline number from the paired records and checks fit
  provenance as declared, but it cannot prove the correctness
  labels are right, that the fit ids supplied are the whole
  fit set, that confidence came from the declared mapping, or
  that the eval slices cover production traffic. ECE depends
  on the declared bin count, so compare ECE only at the same
  bin count; Brier and log loss skill and AUC are bin free
  cross checks. The bootstrap resamples cases as if they were
  independent, so clustered cases make its intervals
  optimistic, and slices below the slice minimum are reported
  but not judged unless named in `required_slices`. Set the
  ceilings and minimums before looking at the records.
- The readiness checklist is a starting point. Add the items your
  regulated customers require, and keep the required flags honest.
- An unsigned evidence bundle proves a record was not casually
  edited, not who produced it. Sign bundles that leave your control,
  and keep the key out of the bundle and out of version control.

## License

## Citation

If this software helps your work, please cite it:

```bibtex
@software{fdetoolkit2026,
  author = {Kumbar, Prateek Kumar},
  title = {fde-toolkit: a forward deployed engineer toolkit for GenAI},
  version = {0.14.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/fde-toolkit}
}
```

Author record: [ORCID 0009-0004-3194-6672](https://orcid.org/0009-0004-3194-6672).
Citation metadata is also in `CITATION.cff`, which GitHub renders as a
cite-this-repository panel.

## License

MIT. See `LICENSE`.
