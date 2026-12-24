# Eval plan: {{customer}} - {{use_case}}

## What is being evaluated

- System version (prompt, model, index): {{system_version}}
- Decisions this eval must support: {{decisions}}

## Eval set

- Source of cases (real tickets, logs, expert-written): {{case_source}}
- Size: {{n_cases}} cases, chosen how: {{case_selection}}
- Slices that must be represented (hard cases, rare intents, languages): {{slices}}
- Who labels ground truth, and how disagreements are resolved: {{labeling}}

## Metrics and thresholds

Set thresholds before seeing results. Record who agreed them.

| Metric | Definition | Threshold | Agreed by |
| --- | --- | --- | --- |
| Retrieval recall@5 | Relevant docs in top 5 | {{recall_threshold}} |  |
| MRR | Rank of first relevant doc |  |  |
| Faithfulness | Supported sentences over all sentences |  |  |
| Citation coverage | Cited sentences over all sentences |  |  |
| Latency p95 | End to end | {{latency_threshold}} |  |
| Cost per request | Tokens times current price list | {{cost_threshold}} |  |

## Regression gate

- Every prompt, model, or index change runs: {{gate_command}}
- A regression beyond tolerance blocks release until: {{gate_policy}}

## Failure review cadence

- Review the worst {{review_count}} failures with {{reviewers}} every {{cadence}}.
- New failure modes become new eval cases before they become new features.
