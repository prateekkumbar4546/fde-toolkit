import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from fde_toolkit import (  # noqa: E402
    build_evidence_bundle,
    canonical_json,
    load_evidence_bundle,
    verify_evidence_bundle,
    write_evidence_bundle,
)
from fde_toolkit.cli import main  # noqa: E402

CREATED_AT = "2026-12-26T00:00:00+00:00"
PASSING = {
    "readiness": {"score": 0.92, "blockers": []},
    "traces": {
        "n_traces": 200,
        "overall": {
            "n": 200,
            "error_rate": 0.01,
            "latency_ms": {"p95": 1800.0},
            "cost_usd": {"priced_traces": 200, "unpriced_traces": 0},
        },
    },
    "rag": {
        "n_cases": 50,
        "retrieval": {"recall_at_k": {"5": 0.9}},
        "mean_faithfulness_score": 0.9,
        "mean_citation_coverage": 0.88,
    },
}


def make_bundle(**kwargs):
    kwargs.setdefault("created_at", CREATED_AT)
    return build_evidence_bundle(**copy.deepcopy(PASSING), **kwargs)


class CanonicalJsonTests(unittest.TestCase):
    def test_key_order_does_not_matter(self):
        self.assertEqual(canonical_json({"b": 1, "a": [2, 3]}),
                         canonical_json({"a": [2, 3], "b": 1}))

    def test_tuples_become_lists(self):
        self.assertEqual(canonical_json({"a": (1, 2)}), '{"a":[1,2]}')

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            canonical_json({"a": float("nan")})

    def test_non_string_key_rejected(self):
        with self.assertRaises(ValueError):
            canonical_json({1: "x"})

    def test_non_json_value_rejected(self):
        with self.assertRaises(ValueError):
            canonical_json({"a": object()})


class BuildTests(unittest.TestCase):
    def test_passing_bundle_verifies(self):
        bundle = make_bundle(metadata={"environment": "staging"})
        self.assertEqual(bundle["gate"]["verdict"], "pass")
        report = verify_evidence_bundle(bundle)
        self.assertTrue(report["valid"], report["checks"])
        self.assertEqual(report["verdict"], "pass")
        self.assertFalse(report["signed"])

    def test_failing_gate_bundle_is_still_valid_evidence(self):
        bundle = build_evidence_bundle(created_at=CREATED_AT)
        self.assertEqual(bundle["gate"]["verdict"], "fail")
        report = verify_evidence_bundle(bundle)
        self.assertTrue(report["valid"], report["checks"])
        self.assertEqual(report["verdict"], "fail")

    def test_threshold_defaults_are_recorded(self):
        bundle = make_bundle(thresholds={"max_error_rate": 0.02})
        self.assertEqual(bundle["thresholds"]["max_error_rate"], 0.02)
        self.assertEqual(bundle["thresholds"]["min_readiness_score"], 0.85)
        self.assertTrue(verify_evidence_bundle(bundle)["valid"])

    def test_same_inputs_same_digest(self):
        self.assertEqual(make_bundle()["digests"]["bundle"],
                         make_bundle()["digests"]["bundle"])

    def test_inputs_are_copied_not_aliased(self):
        signals = copy.deepcopy(PASSING)
        bundle = build_evidence_bundle(**signals, created_at=CREATED_AT)
        signals["readiness"]["score"] = 0.1
        self.assertTrue(verify_evidence_bundle(bundle)["valid"])

    def test_bad_created_at_rejected(self):
        with self.assertRaises(ValueError):
            make_bundle(created_at="last tuesday")

    def test_metadata_must_be_object(self):
        with self.assertRaises(ValueError):
            make_bundle(metadata=["staging"])

    def test_empty_signing_key_rejected(self):
        with self.assertRaises(ValueError):
            make_bundle(signing_key="")


class TamperTests(unittest.TestCase):
    def assert_invalid(self, bundle, **kwargs):
        report = verify_evidence_bundle(bundle, **kwargs)
        self.assertFalse(report["valid"], report["checks"])
        return report

    def test_verdict_flip_detected(self):
        bundle = make_bundle()
        bundle["gate"]["verdict"] = "fail"
        report = self.assert_invalid(bundle)
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertIn("gate_recomputation", failed)
        self.assertIn("digest:gate", failed)

    def test_input_edit_detected_even_with_fixed_section_digest(self):
        # Recomputing one section digest is not enough: the gate no
        # longer follows from the inputs, and the bundle digest breaks.
        from fde_toolkit.evidence import _digest

        bundle = make_bundle()
        bundle["inputs"]["readiness"]["score"] = 0.5
        bundle["digests"]["readiness"] = _digest(
            bundle["inputs"]["readiness"])
        report = self.assert_invalid(bundle)
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        self.assertIn("gate_recomputation", failed)
        self.assertIn("digest:bundle", failed)

    def test_threshold_loosening_detected(self):
        bundle = make_bundle()
        bundle["thresholds"]["min_readiness_score"] = 0.1
        self.assert_invalid(bundle)

    def test_metadata_edit_detected(self):
        bundle = make_bundle(metadata={"environment": "staging"})
        bundle["metadata"]["environment"] = "production"
        self.assert_invalid(bundle)

    def test_deleted_section_detected(self):
        bundle = make_bundle()
        del bundle["inputs"]["rag"]
        self.assert_invalid(bundle)

    def test_backdated_created_at_detected(self):
        bundle = make_bundle()
        bundle["created_at"] = "2026-12-01T00:00:00+00:00"
        self.assert_invalid(bundle)

    def test_reformatting_still_verifies(self):
        bundle = make_bundle()
        shuffled = json.loads(json.dumps(bundle, indent=4))
        self.assertTrue(verify_evidence_bundle(shuffled)["valid"])

    def test_malformed_bundles_fail_without_raising(self):
        for bad in (None, [], "bundle", {}, {"kind": "other"}):
            report = verify_evidence_bundle(bad)
            self.assertFalse(report["valid"])
            self.assertIsNone(report["verdict"])


class SignatureTests(unittest.TestCase):
    def test_signed_bundle_verifies_with_key(self):
        bundle = make_bundle(signing_key="secret")
        report = verify_evidence_bundle(bundle, signing_key="secret")
        self.assertTrue(report["valid"], report["checks"])
        self.assertTrue(report["signed"])

    def test_signed_bundle_without_key_fails_closed(self):
        bundle = make_bundle(signing_key="secret")
        self.assertFalse(verify_evidence_bundle(bundle)["valid"])

    def test_wrong_key_detected(self):
        bundle = make_bundle(signing_key="secret")
        self.assertFalse(verify_evidence_bundle(
            bundle, signing_key="other")["valid"])

    def test_key_for_unsigned_bundle_fails_closed(self):
        bundle = make_bundle()
        self.assertFalse(verify_evidence_bundle(
            bundle, signing_key="secret")["valid"])

    def test_full_rebuild_unsigned_is_the_documented_limit(self):
        forged = make_bundle()
        forged["inputs"]["readiness"]["score"] = 0.99
        rebuilt = build_evidence_bundle(
            **forged["inputs"], created_at=CREATED_AT)
        # Self-consistent by construction; integrity is not authenticity.
        self.assertTrue(verify_evidence_bundle(rebuilt)["valid"])

    def test_full_rebuild_against_signed_bundle_detected(self):
        rebuilt = build_evidence_bundle(
            **copy.deepcopy(PASSING), created_at=CREATED_AT,
            signing_key="forger-key")
        self.assertFalse(verify_evidence_bundle(
            rebuilt, signing_key="secret")["valid"])


class FileAndCliTests(unittest.TestCase):
    def test_write_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_evidence_bundle(
                make_bundle(), Path(tmp) / "nested" / "bundle.json")
            loaded = load_evidence_bundle(path)
        self.assertTrue(verify_evidence_bundle(loaded)["valid"])

    def _write_config(self, tmp):
        config = Path(tmp) / "gate.json"
        config.write_text(json.dumps(PASSING), encoding="utf-8")
        return config

    def test_cli_build_then_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._write_config(tmp)
            out = str(Path(tmp) / "bundle.json")
            self.assertEqual(main([
                "evidence", "build", str(config), "--out", out,
                "--metadata", "environment=staging",
                "--created-at", CREATED_AT,
            ]), 0)
            self.assertEqual(main(["evidence", "verify", out]), 0)
            bundle = load_evidence_bundle(out)
            self.assertEqual(bundle["metadata"]["environment"], "staging")

    def test_cli_verify_tampered_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._write_config(tmp)
            out = Path(tmp) / "bundle.json"
            main(["evidence", "build", str(config), "--out", str(out)])
            bundle = load_evidence_bundle(out)
            bundle["gate"]["verdict"] = "fail"
            write_evidence_bundle(bundle, out)
            self.assertEqual(main(["evidence", "verify", str(out)]), 2)

    def test_cli_signed_round_trip_via_env_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._write_config(tmp)
            out = str(Path(tmp) / "bundle.json")
            with mock.patch.dict(os.environ, {"BUNDLE_KEY": "secret"}):
                self.assertEqual(main([
                    "evidence", "build", str(config), "--out", out,
                    "--signing-key-env", "BUNDLE_KEY",
                ]), 0)
                self.assertEqual(main([
                    "evidence", "verify", out,
                    "--signing-key-env", "BUNDLE_KEY",
                ]), 0)
                # Signed bundle without the key fails closed.
                self.assertEqual(main(["evidence", "verify", out]), 2)

    def test_cli_missing_env_key_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._write_config(tmp)
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(main([
                    "evidence", "build", str(config),
                    "--out", str(Path(tmp) / "b.json"),
                    "--signing-key-env", "BUNDLE_KEY",
                ]), 1)

    def test_gate_bundle_out_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._write_config(tmp)
            out = str(Path(tmp) / "bundle.json")
            self.assertEqual(main([
                "gate", str(config), "--bundle-out", out,
            ]), 0)
            self.assertTrue(verify_evidence_bundle(
                load_evidence_bundle(out))["valid"])


class EvalTests(unittest.TestCase):
    def test_seeded_eval_all_families_as_expected(self):
        import run_evidence_eval

        report = run_evidence_eval.run_eval(scenarios=5)
        for name, row in report["families"].items():
            self.assertEqual(row["correct"], row["scenarios"], name)


if __name__ == "__main__":
    unittest.main()
