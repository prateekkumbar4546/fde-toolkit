# Changelog

## 0.3.0

- Deployment gate (`fde_toolkit.gate`): one go or no-go verdict
  combining the readiness result (score and blockers), the trace
  summary (error rate, p95 latency, cost completeness), and RAG eval
  metrics (recall at k, faithfulness, citation coverage) against
  caller-supplied thresholds with documented defaults. Every check
  reports name, observed value, threshold, pass or fail, and a
  reason. Missing or empty signal sections, missing fields, and
  samples below the configured minimum fail closed with an explicit
  reason instead of being skipped.
- `fde-toolkit gate <config.json>` CLI subcommand reading readiness,
  traces, rag, and optional thresholds sections; exit code 2 means
  no-go. The demo now includes the gate over its synthetic signals,
  where it fails on the planted blocker and weak faithfulness case.
- Synthetic gate config example under `examples/`.

## 0.2.0

- OpenTelemetry adapter (`fde_toolkit.otel`): OTLP JSON exports converted
  to trace records using GenAI semantic convention attributes, with
  error and exception mapping, non-GenAI span skipping, and malformed
  span reporting. Standard library only.

## 0.1.0

- Initial release: RAG eval, prompt registry, trace summarizer,
  readiness scorer, deployment templates, synthetic demo data.
