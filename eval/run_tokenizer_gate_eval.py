"""Seeded synthetic eval for the tokenizer pinning gate.

Builds model identities, serving surfaces, and golden probe
ledgers from synthetic templates with seeded jitter, then checks
the verdict for each scenario family: a clean pinned pairing
reads ready, measured violations (floating tokenizer revision,
surface disagreement on revision, digests, vocabulary, end of
sequence id, or stop tokens, a context past the model maximum or
below the floor, a latest failed probe, a golden token digest
mismatch, an observed identity mismatch, success with failed
surfaces) read not ready, and missing, stale, unpinned,
duplicated, or thin evidence holds instead of reading as
readiness. Two families pin the interval rule: three clean probes
hold because the success interval straddles the floor, and
repeated failures read not ready only once the whole interval
sits below it. One family pins precedence: a floating revision
reads not ready even when a digest is also missing. One family
pins a documented limit: a surface nobody declared reads ready,
because the gate judges the declared surface list and cannot see
an undeclared surface. A consistently wrong pairing is the other
stated limit and no family here can measure it: every template
starts from the synthetic pairing, so agreement is all that is
judged.

All data here is synthetic. Verdict counts say something about
the decision rule, nothing about real tokenizers or real serving
stacks.

Run: python3 eval/run_tokenizer_gate_eval.py [--json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fde_toolkit.synthetic import (  # noqa: E402
    synthetic_tokenizer_gate_inputs,
)
from fde_toolkit.tokenizer_gate import (  # noqa: E402
    evaluate_tokenizer_pinning,
)

SEED = 42
SCENARIOS = 40


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_inputs(rng: random.Random) -> dict:
    """Clean synthetic pairing with jittered surface contexts."""
    inputs = copy.deepcopy(synthetic_tokenizer_gate_inputs())
    for surface in inputs["surfaces"]:
        surface["max_context_tokens"] = rng.choice(
            [32768, 65536, 131072])
    return inputs


# Each family returns (inputs, expected_verdict).
def family_clean_pairing_ready(rng, i):
    return base_inputs(rng), "ready"


def family_floating_model_revision_not_ready(rng, i):
    inputs = base_inputs(rng)
    revision = rng.choice(["main", "latest", "master", "HEAD"])
    inputs["model"]["tokenizer_revision"] = revision
    for surface in inputs["surfaces"]:
        surface["tokenizer_revision"] = revision
    return inputs, "not_ready"


def family_floating_surface_revision_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["tokenizer_revision"] = rng.choice(
        ["main", "latest", "trunk"])
    return inputs, "not_ready"


def family_surface_revision_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][1]["tokenizer_revision"] = \
        f"{rng.randint(0, 0xFFFFFF):06x}"
    return inputs, "not_ready"


def family_surface_tokenizer_digest_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["tokenizer_digest"] = _digest(
        f"other-tokenizer-{i}")
    return inputs, "not_ready"


def family_surface_template_digest_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][2]["chat_template_digest"] = _digest(
        f"other-template-{i}")
    return inputs, "not_ready"


def family_missing_model_digest_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["model"]["chat_template_digest"]
    return inputs, "hold"


def family_malformed_digest_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["model"]["tokenizer_digest"] = "sha256:short"
    return inputs, "hold"


def family_surface_other_model_version_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["model_version"] = "1.4.0"
    return inputs, "not_ready"


def family_surface_other_environment_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["environment"] = "staging"
    return inputs, "not_ready"


def family_surface_vocab_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["vocab_size"] = rng.choice(
        [32000, 50257, 128000])
    return inputs, "not_ready"


def family_surface_eos_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["eos_token_id"] = 128009
    return inputs, "not_ready"


def family_stop_tokens_without_eos_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["model"]["stop_token_ids"] = [128009]
    for surface in inputs["surfaces"]:
        surface["stop_token_ids"] = [128009]
    return inputs, "not_ready"


def family_surface_stop_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["stop_token_ids"] = [128001]
    return inputs, "not_ready"


def family_eos_outside_vocab_not_ready(rng, i):
    inputs = base_inputs(rng)
    eos = inputs["model"]["vocab_size"] + rng.randint(0, 1000)
    inputs["model"]["eos_token_id"] = eos
    inputs["model"]["stop_token_ids"] = [eos]
    for surface in inputs["surfaces"]:
        surface["eos_token_id"] = eos
        surface["stop_token_ids"] = [eos]
    for probe in inputs["probes"]:
        probe["observed_eos_token_id"] = eos
    return inputs, "not_ready"


def family_context_past_model_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_context_tokens"] = rng.choice(
        [262144, 524288])
    return inputs, "not_ready"


def family_context_below_floor_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["max_context_tokens"] = rng.choice(
        [4096, 8192, 16384])
    return inputs, "not_ready"


def family_omitted_surfaces_hold(rng, i):
    inputs = base_inputs(rng)
    del inputs["surfaces"]
    return inputs, "hold"


def family_duplicate_surface_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][1]["name"] = "support-api"
    return inputs, "hold"


def family_unpinned_ledger_holds(rng, i):
    inputs = base_inputs(rng)
    for probe in inputs["probes"]:
        probe["environment"] = "staging"
    return inputs, "hold"


def family_probe_digest_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["chat_template_digest"] = _digest(
        f"probe-template-{i}")
    return inputs, "not_ready"


def family_three_clean_probes_hold(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"] = inputs["probes"][-3:]
    return inputs, "hold"


def family_latest_failure_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["outcome"] = "failure"
    return inputs, "not_ready"


def family_latest_partial_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["outcome"] = "partial"
    return inputs, "not_ready"


def family_repeated_failures_not_ready(rng, i):
    inputs = base_inputs(rng)
    for probe in inputs["probes"]:
        probe["outcome"] = "failure"
    return inputs, "not_ready"


def family_golden_digest_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["observed_token_digest"] = _digest(
        f"drifted-token-ids-{i}")
    return inputs, "not_ready"


def family_golden_digest_missing_holds(rng, i):
    inputs = base_inputs(rng)
    del inputs["probes"][-1]["observed_token_digest"]
    return inputs, "hold"


def family_observed_eos_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["observed_eos_token_id"] = 128009
    return inputs, "not_ready"


def family_observed_vocab_mismatch_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["observed_vocab_size"] = 128000
    return inputs, "not_ready"


def family_unverified_surface_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["verified_surfaces"] = ["support-api"]
    return inputs, "hold"


def family_success_with_failed_surfaces_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][-1]["failed_surfaces"] = ["batch-scorer"]
    return inputs, "not_ready"


def family_stale_latest_probe_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["thresholds"]["max_probe_age_days"] = 1
    return inputs, "hold"


def family_future_probe_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
    return inputs, "hold"


def family_duplicate_probe_id_holds(rng, i):
    inputs = base_inputs(rng)
    inputs["probes"][1]["probe_id"] = inputs["probes"][0]["probe_id"]
    return inputs, "hold"


def family_floating_plus_missing_digest_not_ready(rng, i):
    inputs = base_inputs(rng)
    inputs["surfaces"][0]["tokenizer_revision"] = "main"
    del inputs["model"]["chat_template_digest"]
    return inputs, "not_ready"


def family_undeclared_surface_ready(rng, i):
    # Documented limit: the declared surfaces are the only ones
    # the gate can judge. A surface nobody declared is invisible
    # here; the surface list is only as complete as its author.
    inputs = base_inputs(rng)
    inputs["surfaces"] = inputs["surfaces"][:2]
    for row in inputs["probes"]:
        row["verified_surfaces"] = ["support-api", "support-worker"]
    return inputs, "ready"


FAMILIES = {
    "clean pinned pairing ready": family_clean_pairing_ready,
    "floating model revision not ready":
        family_floating_model_revision_not_ready,
    "floating surface revision not ready":
        family_floating_surface_revision_not_ready,
    "surface revision mismatch not ready":
        family_surface_revision_mismatch_not_ready,
    "surface tokenizer digest disagreement not ready":
        family_surface_tokenizer_digest_not_ready,
    "surface template digest disagreement not ready":
        family_surface_template_digest_not_ready,
    "missing model digest holds": family_missing_model_digest_holds,
    "malformed digest holds": family_malformed_digest_holds,
    "surface serves other model version not ready":
        family_surface_other_model_version_not_ready,
    "surface serves other environment not ready":
        family_surface_other_environment_not_ready,
    "surface vocab mismatch not ready":
        family_surface_vocab_mismatch_not_ready,
    "surface eos mismatch not ready":
        family_surface_eos_mismatch_not_ready,
    "stop tokens without eos not ready":
        family_stop_tokens_without_eos_not_ready,
    "surface stop token mismatch not ready":
        family_surface_stop_mismatch_not_ready,
    "eos outside vocab not ready": family_eos_outside_vocab_not_ready,
    "context past model maximum not ready":
        family_context_past_model_not_ready,
    "context below floor not ready":
        family_context_below_floor_not_ready,
    "omitted surfaces hold": family_omitted_surfaces_hold,
    "duplicate surface name holds": family_duplicate_surface_holds,
    "unpinned probe ledger holds": family_unpinned_ledger_holds,
    "probe digest mismatch not ready":
        family_probe_digest_mismatch_not_ready,
    "three clean probes hold on interval":
        family_three_clean_probes_hold,
    "latest probe failure not ready": family_latest_failure_not_ready,
    "latest probe partial not ready": family_latest_partial_not_ready,
    "repeated failures not ready": family_repeated_failures_not_ready,
    "golden token digest mismatch not ready":
        family_golden_digest_mismatch_not_ready,
    "golden token digest missing holds":
        family_golden_digest_missing_holds,
    "observed eos mismatch not ready":
        family_observed_eos_mismatch_not_ready,
    "observed vocab mismatch not ready":
        family_observed_vocab_mismatch_not_ready,
    "unverified surface holds": family_unverified_surface_holds,
    "success with failed surfaces not ready":
        family_success_with_failed_surfaces_not_ready,
    "stale latest probe holds": family_stale_latest_probe_holds,
    "future dated probe holds": family_future_probe_holds,
    "duplicate probe id holds": family_duplicate_probe_id_holds,
    "floating revision plus missing digest still not ready":
        family_floating_plus_missing_digest_not_ready,
    "undeclared surface ready, documented limit":
        family_undeclared_surface_ready,
}


def run_eval(scenarios: int = SCENARIOS, seed: int = SEED) -> dict:
    results = {}
    for name, family in FAMILIES.items():
        rng = random.Random(seed)
        verdicts = {"ready": 0, "hold": 0, "not_ready": 0}
        correct = 0
        for i in range(scenarios):
            inputs, expected = family(rng, i)
            verdict = evaluate_tokenizer_pinning(**inputs)["verdict"]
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
        print(f"Tokenizer pinning eval (synthetic, seed "
              f"{report['seed']}, "
              f"{report['scenarios_per_family']} scenarios per "
              "family)")
        for name, row in report["families"].items():
            counts = ", ".join(
                f"{verdict} {count}"
                for verdict, count in row["verdicts"].items() if count)
            print(f"  {name}: {row['correct']}/{row['scenarios']} "
                  f"as expected ({counts})")
        print("Synthetic templates only: counts describe the "
              "decision rule, not real tokenizers.")
    ok = all(row["correct"] == row["scenarios"]
             for row in report["families"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
