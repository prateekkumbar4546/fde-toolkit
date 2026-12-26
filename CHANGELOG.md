# Changelog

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
