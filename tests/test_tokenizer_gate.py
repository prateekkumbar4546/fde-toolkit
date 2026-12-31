import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    TokenizerGateThresholds,
    evaluate_tokenizer_pinning,
    format_tokenizer_pinning,
)
from fde_toolkit.cli import main, run_demo
from fde_toolkit.synthetic import synthetic_tokenizer_gate_inputs


def base_inputs():
    return copy.deepcopy(synthetic_tokenizer_gate_inputs())


def verdict(inputs):
    return evaluate_tokenizer_pinning(**inputs)["verdict"]


def other_digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


class TokenizerGateVerdictTests(unittest.TestCase):
    def test_synthetic_pairing_ready(self):
        report = evaluate_tokenizer_pinning(**base_inputs())
        self.assertEqual(report["verdict"], "ready")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["summary"]["n_pinned_probes"], 6)
        self.assertEqual(report["summary"]["n_surfaces"], 3)
        self.assertEqual(report["summary"]["latest_age_days"], 2.0)
        self.assertAlmostEqual(
            report["summary"]["success_rate_ci_low"], 0.610, places=3)

    def test_no_inputs_holds(self):
        report = evaluate_tokenizer_pinning()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])

    def test_missing_model_name_holds(self):
        inputs = base_inputs()
        del inputs["model"]["name"]
        self.assertEqual(verdict(inputs), "hold")

    def test_unknown_model_field_holds(self):
        inputs = base_inputs()
        inputs["model"]["quantization"] = "int8"
        self.assertEqual(verdict(inputs), "hold")

    def test_floating_model_revision_not_ready(self):
        inputs = base_inputs()
        inputs["model"]["tokenizer_revision"] = "main"
        for surface in inputs["surfaces"]:
            surface["tokenizer_revision"] = "main"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_floating_surface_revision_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["tokenizer_revision"] = "latest"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_revision_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][1]["tokenizer_revision"] = "aaaa111"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_tokenizer_digest_holds(self):
        inputs = base_inputs()
        del inputs["model"]["tokenizer_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_digests_allowed_when_not_required(self):
        inputs = base_inputs()
        for record in [inputs["model"]] + inputs["surfaces"] \
                + inputs["probes"]:
            record.pop("tokenizer_digest", None)
            record.pop("chat_template_digest", None)
        inputs["thresholds"]["require_digests"] = False
        self.assertEqual(verdict(inputs), "ready")

    def test_malformed_digest_holds(self):
        inputs = base_inputs()
        inputs["model"]["chat_template_digest"] = "not-a-digest"
        self.assertEqual(verdict(inputs), "hold")

    def test_sha256_prefix_digest_accepted(self):
        inputs = base_inputs()
        digest = inputs["model"]["tokenizer_digest"]
        inputs["model"]["tokenizer_digest"] = f"sha256:{digest}"
        self.assertEqual(verdict(inputs), "ready")

    def test_surface_tokenizer_digest_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["tokenizer_digest"] = \
            other_digest("other-tokenizer")
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_template_digest_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][2]["chat_template_digest"] = \
            other_digest("other-template")
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_missing_digest_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["chat_template_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_surface_model_version_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["model_version"] = "1.4.0"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_environment_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["environment"] = "staging"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_tokenizer_version_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["tokenizer_version"] = "2.0.0"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_vocab_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["vocab_size"] = 32000
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_eos_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["eos_token_id"] = 128009
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_missing_bos_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["bos_token_id"]
        self.assertEqual(verdict(inputs), "hold")

    def test_eos_outside_vocab_not_ready(self):
        inputs = base_inputs()
        inputs["model"]["eos_token_id"] = 128256
        inputs["model"]["stop_token_ids"] = [128256]
        for surface in inputs["surfaces"]:
            surface["eos_token_id"] = 128256
            surface["stop_token_ids"] = [128256]
        for probe in inputs["probes"]:
            probe["observed_eos_token_id"] = 128256
        self.assertEqual(verdict(inputs), "not_ready")

    def test_stop_tokens_without_eos_not_ready(self):
        inputs = base_inputs()
        inputs["model"]["stop_token_ids"] = [128009]
        for surface in inputs["surfaces"]:
            surface["stop_token_ids"] = [128009]
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_stop_tokens_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["stop_token_ids"] = [128001]
        self.assertEqual(verdict(inputs), "not_ready")

    def test_stop_token_order_does_not_matter(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["stop_token_ids"] = [128009, 128001]
        self.assertEqual(verdict(inputs), "ready")

    def test_missing_stop_tokens_holds(self):
        inputs = base_inputs()
        del inputs["model"]["stop_token_ids"]
        self.assertEqual(verdict(inputs), "hold")

    def test_duplicate_stop_tokens_hold(self):
        inputs = base_inputs()
        inputs["model"]["stop_token_ids"] = [128001, 128001]
        self.assertEqual(verdict(inputs), "hold")

    def test_surface_context_past_model_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["max_context_tokens"] = 262144
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_context_below_floor_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["max_context_tokens"] = 8192
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_context_missing_with_floor_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["max_context_tokens"]
        self.assertEqual(verdict(inputs), "hold")

    def test_omitted_surfaces_hold(self):
        inputs = base_inputs()
        del inputs["surfaces"]
        self.assertEqual(verdict(inputs), "hold")

    def test_empty_surfaces_hold(self):
        inputs = base_inputs()
        inputs["surfaces"] = []
        self.assertEqual(verdict(inputs), "hold")

    def test_duplicate_surface_names_hold(self):
        inputs = base_inputs()
        inputs["surfaces"][1]["name"] = "support-api"
        self.assertEqual(verdict(inputs), "hold")

    def test_required_surface_missing_holds(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_surfaces"] = ["voice-api"]
        self.assertEqual(verdict(inputs), "hold")

    def test_unpinned_ledger_holds(self):
        inputs = base_inputs()
        for probe in inputs["probes"]:
            probe["environment"] = "staging"
        report = evaluate_tokenizer_pinning(**inputs)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["n_pinned_probes"], 0)

    def test_probe_digest_disagreement_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["tokenizer_digest"] = \
            other_digest("probe-tokenizer")
        self.assertEqual(verdict(inputs), "not_ready")

    def test_three_clean_probes_hold_on_interval(self):
        inputs = base_inputs()
        inputs["probes"] = inputs["probes"][-3:]
        self.assertEqual(verdict(inputs), "hold")

    def test_below_min_probes_holds(self):
        inputs = base_inputs()
        inputs["thresholds"]["min_probes"] = 8
        self.assertEqual(verdict(inputs), "hold")

    def test_latest_failure_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["outcome"] = "failure"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_latest_partial_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["outcome"] = "partial"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_repeated_failures_not_ready(self):
        inputs = base_inputs()
        for probe in inputs["probes"]:
            probe["outcome"] = "failure"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_golden_digest_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["observed_token_digest"] = \
            other_digest("drifted-token-ids")
        self.assertEqual(verdict(inputs), "not_ready")

    def test_golden_digest_missing_on_latest_holds(self):
        inputs = base_inputs()
        del inputs["probes"][-1]["observed_token_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_observed_eos_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["observed_eos_token_id"] = 128009
        self.assertEqual(verdict(inputs), "not_ready")

    def test_observed_vocab_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["observed_vocab_size"] = 128000
        self.assertEqual(verdict(inputs), "not_ready")

    def test_observed_identity_missing_holds(self):
        inputs = base_inputs()
        del inputs["probes"][-1]["observed_vocab_size"]
        self.assertEqual(verdict(inputs), "hold")

    def test_unverified_surface_holds(self):
        inputs = base_inputs()
        inputs["probes"][-1]["verified_surfaces"] = ["support-api"]
        self.assertEqual(verdict(inputs), "hold")

    def test_verified_unknown_surface_holds(self):
        inputs = base_inputs()
        inputs["probes"][-1]["verified_surfaces"].append("voice-api")
        self.assertEqual(verdict(inputs), "hold")

    def test_success_with_failed_surfaces_not_ready(self):
        inputs = base_inputs()
        inputs["probes"][-1]["failed_surfaces"] = ["batch-scorer"]
        self.assertEqual(verdict(inputs), "not_ready")

    def test_stale_latest_probe_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2026-12-31T09:00:00Z"
        inputs["thresholds"]["max_probe_age_days"] = 3
        self.assertEqual(verdict(inputs), "hold")

    def test_future_latest_probe_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_evaluated_at_holds(self):
        inputs = base_inputs()
        del inputs["evaluated_at"]
        self.assertEqual(verdict(inputs), "hold")

    def test_duplicate_probe_ids_hold(self):
        inputs = base_inputs()
        inputs["probes"][1]["probe_id"] = \
            inputs["probes"][0]["probe_id"]
        self.assertEqual(verdict(inputs), "hold")

    def test_wrong_required_environment_holds(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_environment"] = "staging"
        self.assertEqual(verdict(inputs), "hold")

    def test_not_ready_reports_next_to_hold(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["tokenizer_revision"] = "main"
        del inputs["model"]["chat_template_digest"]
        report = evaluate_tokenizer_pinning(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        self.assertTrue(any(
            "floating" in reason for reason in report["reasons"]))
        self.assertTrue(any(
            "chat_template_digest not supplied" in reason
            for reason in report["reasons"]))

    def test_undeclared_surface_is_documented_limit(self):
        # A surface nobody declared cannot be checked; the gate
        # reads ready on the declared set. This pins the limit
        # stated in the module docs, it is not a claim about the
        # undeclared surface.
        inputs = base_inputs()
        self.assertEqual(verdict(inputs), "ready")


class TokenizerGateThresholdTests(unittest.TestCase):
    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            TokenizerGateThresholds.from_dict({"min_probe": 3})

    def test_bad_threshold_values_rejected(self):
        for kwargs in (
                {"min_probes": 0},
                {"min_success_rate": 1.5},
                {"confidence": 1.0},
                {"max_probe_age_days": 0},
                {"required_surfaces": ["a", "a"]},
                {"required_context_tokens": 0},
                {"require_digests": "yes"}):
            with self.assertRaises(ValueError):
                TokenizerGateThresholds(**kwargs)

    def test_thresholds_round_trip(self):
        limits = TokenizerGateThresholds(
            required_surfaces=["support-api"])
        self.assertEqual(
            limits.to_dict()["required_surfaces"], ["support-api"])
        self.assertEqual(
            TokenizerGateThresholds.from_dict(limits.to_dict()),
            limits)

    def test_format_names_verdict(self):
        report = evaluate_tokenizer_pinning(**base_inputs())
        text = format_tokenizer_pinning(report)
        self.assertIn("Tokenizer pinning verdict: ready", text)
        self.assertIn("pinned probes: 6 of 6", text)


class TokenizerGateCliTests(unittest.TestCase):
    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["tokenizer-gate", str(path)])
            return code, out.getvalue()

    def test_cli_ready_exit_zero(self):
        code, out = self.run_cli(base_inputs())
        self.assertEqual(code, 0)
        self.assertIn("ready", out)

    def test_cli_hold_exit_two(self):
        inputs = base_inputs()
        inputs["probes"] = inputs["probes"][-3:]
        code, _ = self.run_cli(inputs)
        self.assertEqual(code, 2)

    def test_cli_not_ready_exit_three(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["tokenizer_revision"] = "main"
        code, _ = self.run_cli(inputs)
        self.assertEqual(code, 3)

    def test_cli_unknown_key_rejected(self):
        inputs = base_inputs()
        inputs["surprise"] = True
        code, _ = self.run_cli(inputs)
        self.assertEqual(code, 1)

    def test_demo_includes_tokenizer_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo()
        self.assertEqual(
            report["tokenizer_gate"]["verdict"], "ready")


if __name__ == "__main__":
    unittest.main()
