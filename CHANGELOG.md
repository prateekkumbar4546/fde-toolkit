# Changelog

## 0.5.0 - 2026-12-26

Canary rollout decision. The deployment gate says whether a change
may go live; nothing said what to do once a canary slice is serving
and its numbers start coming in next to the baseline.

- New `fde_toolkit.canary` module. `evaluate_canary` compares
  baseline and canary signals in the shapes the toolkit already
  produces (a `summarize_traces` summary and an
  `evaluate_rag_dataset` report per side, flat aliases accepted)
  against guardrail deltas: error rate, p95 latency, mean cost per
  trace, faithfulness, and recall at k. Error rate, faithfulness,
  and recall deltas are absolute fractions; latency and cost deltas
  are relative to the baseline. Each guardrail has a hold threshold
  and a rollback threshold, and every guardrail is always reported
  with baseline, canary, delta, both thresholds, status, and a
  reason. Sample sizes are guardrails of their own, per side.
- The verdict fails closed to hold. A missing section, a missing or
  unusable field, an out of range rate, unpriced traces behind a
  cost mean, a zero baseline behind a relative delta, or a sample
  below the configured minimum all hold with an explicit reason
  instead of promoting. Rollback only comes from a guardrail breach
  measured on an adequate sample, so a severe error delta on a
  handful of canary traces holds rather than rolling back on noise.
  A severe breach on an adequate sample still rolls back even when
  another evidence family is missing. This is a heuristic over
  summary numbers, not a statistical test: no variance, traffic mix,
  or window comparability modelling, and the docs say so.
- CLI: `fde-toolkit canary <config.json>` reading baseline, canary,
  and optional thresholds sections; exit code 0 means promote, 2
  means hold, 3 means rollback, so CI can tell the verdicts apart.
  The demo now includes the canary decision over synthetic baseline
  and canary summaries, where it promotes. Synthetic canary config
  example under `examples/`.
- New seeded eval, `eval/run_canary_eval.py`: 12 families, 40
  synthetic scenarios each, seed 42. Clean canaries promote 40/40.
  Mild error, latency, and recall regressions hold 40/40 each.
  Severe error, latency, cost, and faithfulness regressions roll
  back 40/40 each. Undersized canaries hold 40/40, including a
  severe error delta on 20 traces, which holds 40/40 rather than
  rolling back on noise. Missing evidence holds 40/40, and missing
  RAG evidence next to a severe error regression still rolls back
  40/40. Synthetic templates only; counts describe the decision
  rule, not real traffic.
- Test suite grows from 141 to 176 tests.

## 0.4.0 - 2026-12-26

Gate evidence bundles. A gate verdict quoted in a handoff doc could
not be audited later: nothing recorded which signals and thresholds
produced it, or whether the quoted numbers were the ones the gate
saw.

- New `fde_toolkit.evidence` module. `build_evidence_bundle` packages
  the readiness, trace, and RAG inputs exactly as supplied, the
  effective thresholds with defaults filled in, the gate report
  computed from those inputs, caller metadata, and a SHA-256 digest
  of each section plus the whole bundle. Digests run over canonical
  JSON (sorted keys, tight separators, non-finite numbers and
  non-JSON values rejected), so reformatting or reordering keys does
  not change them. A bundle of a failing gate is valid evidence: it
  records the absence or weakness faithfully.
- `verify_evidence_bundle` reports every check instead of raising on
  malformed bundles: structure, timestamp, provenance, each section
  digest, the bundle digest, and gate recomputation. Recomputation
  compares the stored report with what the bundled inputs and
  thresholds actually produce, so editing a verdict, an observed
  value, an input metric, or a threshold is detected even if one
  section digest is recomputed to match.
- Optional HMAC-SHA256 signing over the bundle digest. Digests give
  integrity, not authenticity: a fully rebuilt unsigned bundle is
  self-consistent and verifies, which the docs and eval state plainly
  as the limit. Signing ties a bundle to a key holder. Verification
  fails closed for a signed bundle checked without a key, and for a
  key supplied against an unsigned bundle.
- CLI: `fde-toolkit evidence build <gate-config> --out bundle.json`
  with `--metadata key=value`, `--created-at`, and
  `--signing-key-env VAR`; `fde-toolkit evidence verify bundle.json`
  exits 2 on an invalid bundle. Keys are read from the environment,
  never from the command line. `gate --bundle-out` writes a bundle in
  the same run. The demo builds and verifies a bundle over its
  synthetic signals.
- New seeded eval, `eval/run_evidence_eval.py`: 16 families, 40
  synthetic scenarios each, seed 42. Legitimate unsigned, reformatted,
  and signed bundles verify 40/40 with no false alarms. Eleven tamper
  families (verdict flip, observed edit, input edit, threshold
  loosening, section deletion, metadata edit, digest replacement,
  backdating, signed input edit, wrong key, missing key) are each
  detected 40/40. A full rebuild against a signed bundle is detected
  40/40; a full rebuild of an unsigned bundle verifies 40/40, as
  documented. Synthetic templates only; rates describe the
  mechanism, not real deployments.
- Test suite grows from 107 to 141 tests.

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
