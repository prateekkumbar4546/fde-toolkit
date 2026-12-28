"""Tests for the prompt and config promotion gate."""

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fde_toolkit import (
    PromptGateThresholds,
    build_prompt_gate_bundle,
    content_digest,
    evaluate_prompt_promotion,
    format_prompt_gate,
    format_prompt_gate_bundle,
    format_prompt_gate_verification,
    verify_prompt_gate_bundle,
)
from fde_toolkit.cli import main
from fde_toolkit.synthetic import synthetic_prompt_gate_inputs


def inputs():
    return copy.deepcopy(synthetic_prompt_gate_inputs())


def check(report, name):
    return next(c for c in report["checks"] if c["name"] == name)


def suite(data, index=0):
    return data["eval_evidence"]["suites"][index]


class PromptGateTests(unittest.TestCase):
    def evaluate(self, data):
        return evaluate_prompt_promotion(**data)

    def test_clean_prompt_promotes(self):
        report = self.evaluate(inputs())
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(report["reasons"], [])
        self.assertTrue(report["summary"]["rollback_is_incumbent"])
        self.assertEqual(report["summary"]["n_suites"], 3)
        support = report["summary"]["suites"][
            "synthetic-support-eval:pass_rate"]
        self.assertAlmostEqual(support["change"], 0.07)
        self.assertGreater(support["change_ci_low"], -0.01)
        # Pass counts get a Wilson interval computed by the gate.
        self.assertLess(support["candidate"]["ci_low"], 0.93)
        self.assertGreater(support["candidate"]["ci_high"], 0.93)

    def test_clean_config_promotes(self):
        data = inputs()
        for side in ("candidate", "incumbent", "rollback"):
            data[side]["kind"] = "config"
            data[side]["name"] = "support-routing-config"
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")
        self.assertIn("config promotion gate: promote",
                      format_prompt_gate(report))

    def test_regression_beyond_tolerance_rejects(self):
        data = inputs()
        suite(data)["candidate"] = {"n": 600, "passes": 450}
        report = self.evaluate(data)
        regression = check(
            report, "regression:synthetic-support-eval:pass_rate")
        self.assertEqual(regression["status"], "fail")
        self.assertLess(regression["ci_high"], -0.01)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(
            report["summary"]["worst_regression"]["suite"],
            "synthetic-support-eval")

    def test_small_drop_inside_tolerance_promotes(self):
        # A drop smaller than the stated tolerance, measured tightly
        # enough that the whole interval sits inside it.
        data = inputs()
        suite(data)["candidate"] = {"n": 600, "passes": 510}
        suite(data)["incumbent"] = {"n": 600, "passes": 516}
        data["thresholds"]["max_regression"] = 0.05
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_interval_straddling_tolerance_holds(self):
        # Point estimate on the tolerated drop, wide interval: a
        # point estimate comparison would flip a coin.
        data = inputs()
        suite(data)["candidate"] = {"n": 200, "passes": 170}
        suite(data)["incumbent"] = {"n": 200, "passes": 172}
        report = self.evaluate(data)
        regression = check(
            report, "regression:synthetic-support-eval:pass_rate")
        self.assertEqual(regression["status"], "hold")
        self.assertLess(regression["ci_low"], -0.01)
        self.assertGreater(regression["ci_high"], -0.01)
        self.assertEqual(report["verdict"], "hold")

    def test_lower_is_better_regression_rejects(self):
        data = inputs()
        error = suite(data, 2)
        error["candidate"] = {
            "n": 2000, "score": 0.060, "ci_low": 0.050,
            "ci_high": 0.070, "confidence": 0.95}
        report = self.evaluate(data)
        regression = check(
            report, "regression:synthetic-support-eval:error_rate")
        self.assertEqual(regression["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_missing_evidence_holds(self):
        data = inputs()
        data["eval_evidence"] = None
        report = self.evaluate(data)
        self.assertEqual(check(report, "eval_evidence")["status"], "hold")
        self.assertEqual(check(report, "regression")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_empty_suite_list_holds(self):
        data = inputs()
        data["eval_evidence"]["suites"] = []
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("no eval evidence attached",
                      " ".join(report["reasons"]))

    def test_undersized_sample_holds(self):
        data = inputs()
        suite(data)["candidate"] = {"n": 50, "passes": 49}
        report = self.evaluate(data)
        self.assertEqual(check(report, "sample_size")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_missing_sample_size_holds(self):
        data = inputs()
        suite(data)["candidate"] = {"passes": 558}
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_integrity")["status"], "hold")
        self.assertIn("no sample size recorded",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_score_without_interval_holds(self):
        data = inputs()
        suite(data)["candidate"] = {"n": 600, "score": 0.93}
        report = self.evaluate(data)
        self.assertIn("no interval recorded",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_interval_without_confidence_level_holds(self):
        data = inputs()
        error = suite(data, 2)
        del error["candidate"]["confidence"]
        report = self.evaluate(data)
        self.assertIn("no confidence level",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_record_level_confidence_is_accepted(self):
        data = inputs()
        error = suite(data, 2)
        del error["candidate"]["confidence"]
        del error["incumbent"]["confidence"]
        error["confidence"] = 0.95
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_interval_below_required_confidence_holds(self):
        data = inputs()
        suite(data, 2)["candidate"]["confidence"] = 0.80
        report = self.evaluate(data)
        self.assertIn("below the required",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_score_outside_its_interval_holds(self):
        data = inputs()
        suite(data, 2)["candidate"]["score"] = 0.090
        report = self.evaluate(data)
        self.assertIn("outside its own interval",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_zero_width_interval_holds(self):
        data = inputs()
        error = suite(data, 2)
        error["candidate"]["ci_low"] = error["candidate"]["score"]
        error["candidate"]["ci_high"] = error["candidate"]["score"]
        report = self.evaluate(data)
        self.assertIn("zero width", " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_implausibly_narrow_pass_rate_interval_holds(self):
        # Fabricated precision: a pass rate on 600 cases cannot have
        # an interval a tenth of a point wide.
        data = inputs()
        suite(data)["candidate"] = {
            "n": 600, "score": 0.93, "ci_low": 0.9295,
            "ci_high": 0.9305, "confidence": 0.95}
        report = self.evaluate(data)
        self.assertIn("far narrower than a sample of 600 supports",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_passes_disagreeing_with_score_holds(self):
        data = inputs()
        suite(data)["candidate"] = {
            "n": 600, "passes": 300, "score": 0.93}
        report = self.evaluate(data)
        self.assertIn("disagrees with passes",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_passes_above_sample_size_holds(self):
        data = inputs()
        suite(data)["candidate"] = {"n": 600, "passes": 601}
        report = self.evaluate(data)
        self.assertIn("exceeds sample size",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_pass_rate_outside_unit_interval_holds(self):
        data = inputs()
        suite(data)["candidate"] = {
            "n": 600, "score": 1.40, "ci_low": 1.30,
            "ci_high": 1.50, "confidence": 0.95}
        report = self.evaluate(data)
        self.assertIn("outside [0, 1]", " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_unnamed_suite_holds(self):
        data = inputs()
        del suite(data)["suite"]
        report = self.evaluate(data)
        self.assertIn("no suite name", " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_duplicate_suite_evidence_holds(self):
        # Two records for one suite is how a worse run gets dropped.
        data = inputs()
        data["eval_evidence"]["suites"].append(
            copy.deepcopy(suite(data)))
        report = self.evaluate(data)
        self.assertIn("duplicate evidence",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_missing_required_suite_holds(self):
        data = inputs()
        data["thresholds"]["required_suites"] = [
            "synthetic-support-eval", "synthetic-billing-eval"]
        report = self.evaluate(data)
        self.assertIn("required suites missing",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "hold")

    def test_evidence_pinned_to_older_candidate_rejects(self):
        # The eval ran on 1.1.0; the candidate being promoted is
        # 1.2.0. That evidence proves nothing about this version.
        data = inputs()
        data["eval_evidence"]["candidate_version"] = "1.1.0"
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_pinning")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_evidence_pinned_to_other_incumbent_rejects(self):
        data = inputs()
        data["eval_evidence"]["incumbent_version"] = "1.0.0"
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_pinning")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_evidence_digest_mismatch_rejects(self):
        # The prompt was edited after the eval ran: same version
        # label, different content digest.
        data = inputs()
        data["eval_evidence"]["candidate_digest"] = hashlib.sha256(
            b"edited-after-eval").hexdigest()
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_pinning")["status"], "fail")
        self.assertIn("changed after the eval ran",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "reject")

    def test_unpinned_evidence_holds(self):
        data = inputs()
        del data["eval_evidence"]["candidate_version"]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_pinning")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_evidence_on_other_model_rejects(self):
        data = inputs()
        data["eval_evidence"]["model"] = "model-b"
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "evidence_pinning")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_missing_rollback_holds(self):
        data = inputs()
        data["rollback"] = None
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "rollback_target")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_rollback_to_candidate_rejects(self):
        data = inputs()
        data["rollback"] = dict(data["candidate"])
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "rollback_target")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_rollback_sharing_candidate_digest_rejects(self):
        data = inputs()
        data["rollback"]["content_digest"] = \
            data["candidate"]["content_digest"]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "rollback_target")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_rollback_without_digest_holds(self):
        data = inputs()
        del data["rollback"]["content_digest"]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "rollback_target")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_rollback_to_older_version_promotes_when_recorded(self):
        data = inputs()
        data["rollback"] = {
            "kind": "prompt",
            "name": "support-answer",
            "version": "1.0.0",
            "content_digest": hashlib.sha256(
                b"older").hexdigest(),
        }
        report = self.evaluate(data)
        self.assertFalse(report["summary"]["rollback_is_incumbent"])
        self.assertEqual(report["verdict"], "promote")

    def test_rollback_must_be_incumbent_when_required(self):
        data = inputs()
        data["rollback"]["version"] = "1.0.0"
        data["rollback"]["content_digest"] = hashlib.sha256(
            b"older").hexdigest()
        data["thresholds"]["require_rollback_is_incumbent"] = True
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "rollback_target")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_same_version_as_incumbent_rejects(self):
        data = inputs()
        data["candidate"]["version"] = "1.1.0"
        data["eval_evidence"]["candidate_version"] = "1.1.0"
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_same_digest_as_incumbent_rejects(self):
        data = inputs()
        data["candidate"]["content_digest"] = \
            data["incumbent"]["content_digest"]
        data["eval_evidence"]["candidate_digest"] = \
            data["incumbent"]["content_digest"]
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "fail")
        self.assertIn("content did not change",
                      " ".join(report["reasons"]))
        self.assertEqual(report["verdict"], "reject")

    def test_version_not_increasing_rejects(self):
        data = inputs()
        data["candidate"]["version"] = "1.0.0"
        data["eval_evidence"]["candidate_version"] = "1.0.0"
        data["rollback"]["version"] = "0.9.0"
        data["rollback"]["content_digest"] = hashlib.sha256(
            b"older").hexdigest()
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_name_mismatch_rejects(self):
        data = inputs()
        data["candidate"]["name"] = "billing-answer"
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_kind_mismatch_rejects(self):
        data = inputs()
        data["candidate"]["kind"] = "config"
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_missing_identity_fields_hold(self):
        report = evaluate_prompt_promotion()
        self.assertEqual(check(report, "identity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])

    def test_truncated_digest_holds(self):
        # The registry content hash is 16 hex characters; the gate
        # wants the full digest so the content is pinned.
        data = inputs()
        data["candidate"]["content_digest"] = \
            data["candidate"]["content_digest"][:16]
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_unorderable_versions_hold_unless_waived(self):
        data = inputs()
        data["candidate"]["version"] = "candidate-build"
        data["incumbent"]["version"] = "incumbent-build"
        data["rollback"]["version"] = "incumbent-build"
        data["eval_evidence"]["candidate_version"] = "candidate-build"
        data["eval_evidence"]["incumbent_version"] = "incumbent-build"
        report = self.evaluate(data)
        self.assertEqual(check(report, "identity")["status"], "hold")
        data["thresholds"]["require_version_increase"] = False
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_digest_waiver_is_explicit(self):
        data = inputs()
        for side in ("candidate", "incumbent", "rollback"):
            del data[side]["content_digest"]
        del data["eval_evidence"]["candidate_digest"]
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "hold")
        data["thresholds"]["require_content_digest"] = False
        data["thresholds"]["require_rollback_digest"] = False
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_rejection_outranks_missing_evidence(self):
        # A definitive violation rejects even when other evidence is
        # missing, and the reasons still name the hold.
        data = inputs()
        data["eval_evidence"]["candidate_version"] = "1.1.0"
        data["rollback"] = None
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(
            check(report, "rollback_target")["status"], "hold")
        self.assertGreaterEqual(len(report["reasons"]), 2)

    def test_flat_evidence_fields_are_accepted(self):
        data = inputs()
        data["eval_evidence"] = [{
            "suite": "flat-suite",
            "candidate_version": "1.2.0",
            "incumbent_version": "1.1.0",
            "model": "model-a",
            "candidate_n": 600, "candidate_passes": 558,
            "baseline_n": 600, "baseline_passes": 516,
        }]
        data["thresholds"] = {"min_sample_size": 200}
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_list_evidence_with_per_record_pins(self):
        data = inputs()
        wrapper = data["eval_evidence"]
        records = []
        for record in wrapper["suites"]:
            record = dict(record)
            record["candidate_version"] = wrapper["candidate_version"]
            record["incumbent_version"] = wrapper["incumbent_version"]
            record["model"] = wrapper["model"]
            records.append(record)
        data["eval_evidence"] = records
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_thresholds_validation(self):
        with self.assertRaises(ValueError):
            PromptGateThresholds(max_regression=-0.1)
        with self.assertRaises(ValueError):
            PromptGateThresholds(min_sample_size=0)
        with self.assertRaises(ValueError):
            PromptGateThresholds(confidence=1.0)
        with self.assertRaises(ValueError):
            PromptGateThresholds(required_suites="one-suite")
        with self.assertRaises(ValueError):
            PromptGateThresholds.from_dict({"unknown_field": 1})
        thresholds = PromptGateThresholds.from_dict(
            {"required_suites": ["a"], "max_regression": 0.02})
        self.assertEqual(thresholds.to_dict()["required_suites"], ["a"])

    def test_content_digest_helper(self):
        self.assertEqual(
            content_digest("answer with citations"),
            hashlib.sha256(b"answer with citations").hexdigest())
        # Config key order does not change the digest.
        self.assertEqual(
            content_digest({"temperature": 0.2, "model": "model-a"}),
            content_digest({"model": "model-a", "temperature": 0.2}))
        self.assertNotEqual(
            content_digest({"temperature": 0.2}),
            content_digest({"temperature": 0.3}))

    def test_format_names_verdict_and_reasons(self):
        data = inputs()
        data["rollback"] = None
        text = format_prompt_gate(self.evaluate(data))
        self.assertIn("prompt promotion gate: hold", text)
        self.assertIn("rollback_target", text)
        self.assertIn("reasons:", text)


class PromptGateBundleTests(unittest.TestCase):
    def bundle(self, data=None, **kwargs):
        kwargs.setdefault("created_at", "2026-12-28T00:00:00Z")
        return build_prompt_gate_bundle(**(data or inputs()), **kwargs)

    def test_clean_bundle_verifies(self):
        bundle = self.bundle(metadata={"environment": "staging"})
        report = verify_prompt_gate_bundle(bundle)
        self.assertTrue(report["valid"], report["checks"])
        self.assertEqual(report["verdict"], "promote")
        self.assertFalse(report["signed"])
        self.assertIn("verdict promote", format_prompt_gate_bundle(bundle))

    def test_held_bundle_is_still_valid_evidence(self):
        data = inputs()
        data["rollback"] = None
        bundle = self.bundle(data)
        report = verify_prompt_gate_bundle(bundle)
        self.assertTrue(report["valid"], report["checks"])
        self.assertEqual(report["verdict"], "hold")

    def test_edited_pass_count_is_detected(self):
        bundle = self.bundle()
        bundle["inputs"]["eval_evidence"]["suites"][0][
            "candidate"]["passes"] = 600
        report = verify_prompt_gate_bundle(bundle)
        self.assertFalse(report["valid"])
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertIn("digest:eval_evidence", failed)
        self.assertIn("gate_recomputation", failed)

    def test_edited_verdict_is_detected(self):
        data = inputs()
        data["rollback"] = None
        bundle = self.bundle(data)
        bundle["report"]["verdict"] = "promote"
        report = verify_prompt_gate_bundle(bundle)
        self.assertFalse(report["valid"])

    def test_edited_rollback_is_detected(self):
        bundle = self.bundle()
        bundle["inputs"]["rollback"]["version"] = "0.1.0"
        report = verify_prompt_gate_bundle(bundle)
        self.assertFalse(report["valid"])
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertIn("digest:rollback", failed)

    def test_signed_bundle_verifies_with_key(self):
        bundle = self.bundle(signing_key="test-key")
        report = verify_prompt_gate_bundle(bundle, signing_key="test-key")
        self.assertTrue(report["valid"], report["checks"])
        self.assertTrue(report["signed"])

    def test_signed_bundle_without_key_fails_closed(self):
        bundle = self.bundle(signing_key="test-key")
        report = verify_prompt_gate_bundle(bundle)
        self.assertFalse(report["valid"])

    def test_signed_bundle_with_wrong_key_is_invalid(self):
        bundle = self.bundle(signing_key="test-key")
        report = verify_prompt_gate_bundle(
            bundle, signing_key="other-key")
        self.assertFalse(report["valid"])

    def test_key_for_unsigned_bundle_is_invalid(self):
        bundle = self.bundle()
        report = verify_prompt_gate_bundle(bundle, signing_key="test-key")
        self.assertFalse(report["valid"])

    def test_rebuilt_bundle_fails_signature(self):
        # Anyone can rebuild a self-consistent unsigned bundle from
        # altered inputs; the signature is what stops that.
        bundle = self.bundle(signing_key="test-key")
        data = inputs()
        suite(data)["candidate"]["passes"] = 600
        rebuilt = self.bundle(data)
        rebuilt["signature"] = bundle["signature"]
        report = verify_prompt_gate_bundle(
            rebuilt, signing_key="test-key")
        self.assertFalse(report["valid"])

    def test_malformed_bundle_fails_checks_not_raises(self):
        for bad in (None, [], {"kind": "other"}, {"kind": bundle_kind()}):
            report = verify_prompt_gate_bundle(bad)
            self.assertFalse(report["valid"])
        text = format_prompt_gate_verification(
            verify_prompt_gate_bundle(None))
        self.assertIn("INVALID", text)


def bundle_kind():
    from fde_toolkit.prompt_gate import BUNDLE_KIND
    return BUNDLE_KIND


class PromptGateCliTests(unittest.TestCase):
    def write_config(self, directory, data):
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def test_cli_promote_hold_reject_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            clean = self.write_config(directory, inputs())
            self.assertEqual(main(["prompt-gate", clean]), 0)

            held = inputs()
            held["rollback"] = None
            self.assertEqual(
                main(["prompt-gate",
                      self.write_config(directory, held)]), 2)

            rejected = inputs()
            suite(rejected)["candidate"] = {"n": 600, "passes": 450}
            self.assertEqual(
                main(["prompt-gate",
                      self.write_config(directory, rejected)]), 3)

    def test_cli_bundle_out_and_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.write_config(directory, inputs())
            bundle_path = str(Path(directory) / "bundle.json")
            self.assertEqual(
                main(["prompt-gate", config,
                      "--bundle-out", bundle_path]), 0)
            self.assertEqual(
                main(["prompt-gate-verify", bundle_path]), 0)
            bundle = json.loads(Path(bundle_path).read_text())
            bundle["report"]["verdict"] = "reject"
            Path(bundle_path).write_text(json.dumps(bundle))
            self.assertEqual(
                main(["prompt-gate-verify", bundle_path]), 2)

    def test_cli_signed_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.write_config(directory, inputs())
            bundle_path = str(Path(directory) / "bundle.json")
            with mock.patch.dict(os.environ, {"BUNDLE_KEY": "test-key"}):
                self.assertEqual(
                    main(["prompt-gate", config,
                          "--bundle-out", bundle_path,
                          "--signing-key-env", "BUNDLE_KEY"]), 0)
                self.assertEqual(
                    main(["prompt-gate-verify", bundle_path,
                          "--signing-key-env", "BUNDLE_KEY"]), 0)
                # Signed bundle checked without its key fails closed.
                self.assertEqual(
                    main(["prompt-gate-verify", bundle_path]), 2)

    def test_cli_rejects_unknown_config_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            data = inputs()
            data["surprise"] = True
            config = self.write_config(directory, data)
            self.assertEqual(main(["prompt-gate", config]), 1)

    def test_cli_json_output(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.write_config(directory, inputs())
            self.assertEqual(main(["prompt-gate", config, "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
