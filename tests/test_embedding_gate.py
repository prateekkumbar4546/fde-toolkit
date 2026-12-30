import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    EmbeddingGateThresholds,
    evaluate_embedding_promotion,
    format_embedding_gate,
)
from fde_toolkit.cli import main, run_demo
from fde_toolkit.synthetic import synthetic_embedding_gate_inputs


def inputs():
    return copy.deepcopy(synthetic_embedding_gate_inputs())


class EmbeddingGateVerdictTests(unittest.TestCase):
    def test_clean_migration_promotes(self):
        report = evaluate_embedding_promotion(**inputs())
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(report["reasons"], [])
        self.assertTrue(report["summary"]["dimension_change"])
        self.assertAlmostEqual(
            report["summary"]["coverage_fraction"], 0.995)

    def test_changes_are_reported(self):
        report = evaluate_embedding_promotion(**inputs())
        self.assertIn("embedding_model: embed-model-a -> embed-model-b",
                      report["changes"])
        self.assertIn("dimension: 12 -> 16", report["changes"])

    def test_reader_model_skew_rejects(self):
        data = inputs()
        data["reader"]["embedding_model"] = "embed-model-a"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["agreement"][1]["status"], "reject")

    def test_writer_dimension_skew_rejects(self):
        data = inputs()
        data["writer"]["dimension"] = 12
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_normalization_skew_rejects(self):
        data = inputs()
        data["reader"]["normalization"] = "none"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_metric_skew_rejects(self):
        data = inputs()
        data["writer"]["distance_metric"] = "euclidean"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_index_version_skew_rejects(self):
        data = inputs()
        data["reader"]["index_version"] = "11"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_missing_writer_holds(self):
        data = inputs()
        data["writer"] = None
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_missing_reader_field_holds(self):
        data = inputs()
        del data["reader"]["dimension"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["agreement"][1]["status"], "hold")

    def test_unknown_identity_field_holds(self):
        data = inputs()
        data["candidate"]["shards"] = 4
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_unknown_normalization_holds(self):
        data = inputs()
        for party in ("candidate", "writer", "reader"):
            data[party]["normalization"] = "centered"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_normalization_aliases_agree(self):
        data = inputs()
        data["writer"]["normalization"] = "l2"
        data["reader"]["normalization"] = "unit_length"
        data["writer"]["distance_metric"] = "cosine"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_different_index_name_rejects(self):
        data = inputs()
        data["candidate"]["index_name"] = "other-docs"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_in_place_mutation_rejects(self):
        data = inputs()
        for party in ("candidate", "writer", "reader"):
            data[party]["index_version"] = "11"
        data["recall_evidence"]["candidate_index_version"] = "11"
        data["rollback"]["index_version"] = "10"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertTrue(any("in place" in reason
                            for reason in report["reasons"]))

    def test_same_version_no_change_holds(self):
        data = inputs()
        data["candidate"] = dict(data["incumbent"])
        data["writer"] = dict(data["incumbent"])
        data["reader"] = dict(data["incumbent"])
        data["probe_vectors"] = [
            {"id": item["id"], "vector": item["vector"][:12]}
            for item in data["probe_vectors"]]
        # Renormalize the truncated vectors to unit length.
        for item in data["probe_vectors"]:
            norm = math.sqrt(sum(v * v for v in item["vector"]))
            item["vector"] = [v / norm for v in item["vector"]]
        data["recall_evidence"]["candidate_index_version"] = "11"
        data["recall_evidence"]["candidate_embedding_model"] = \
            "embed-model-a"
        data["rollback"]["index_version"] = "10"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_downgrade_version_rejects(self):
        data = inputs()
        for party in ("candidate", "writer", "reader"):
            data[party]["index_version"] = "10"
        data["recall_evidence"]["candidate_index_version"] = "10"
        data["rollback"]["index_version"] = "9"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_reject_outranks_hold_and_reasons_name_both(self):
        data = inputs()
        data["reader"]["embedding_model"] = "embed-model-a"
        data["coverage"]["indexed_documents"] = 9000
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertGreaterEqual(len(report["reasons"]), 2)


class EmbeddingGateCoverageTests(unittest.TestCase):
    def test_incomplete_backfill_holds(self):
        data = inputs()
        data["coverage"]["indexed_documents"] = 9000
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")
        self.assertAlmostEqual(
            report["coverage"]["coverage_fraction"], 0.9)

    def test_coverage_at_floor_passes(self):
        data = inputs()
        data["coverage"]["indexed_documents"] = 9900
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_stale_fraction_above_cap_holds(self):
        data = inputs()
        data["coverage"]["stale_documents"] = 500
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_missing_stale_count_holds(self):
        data = inputs()
        del data["coverage"]["stale_documents"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_missing_coverage_holds(self):
        data = inputs()
        data["coverage"] = None
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_indexed_above_expected_holds(self):
        data = inputs()
        data["coverage"]["indexed_documents"] = 10001
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_unknown_coverage_field_holds(self):
        data = inputs()
        data["coverage"]["deleted_documents"] = 5
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")


class EmbeddingGateProbeTests(unittest.TestCase):
    def test_probe_norms_reported(self):
        report = evaluate_embedding_promotion(**inputs())
        self.assertEqual(report["probe"]["n_vectors"], 64)
        self.assertAlmostEqual(report["probe"]["norm_mean"], 1.0,
                               places=4)
        self.assertEqual(report["probe"]["norm_violations"], 0)

    def test_norm_violation_rejects(self):
        data = inputs()
        for item in data["probe_vectors"]:
            item["vector"] = [v * 2.0 for v in item["vector"]]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["probe"]["norm_violations"], 64)

    def test_norm_violation_fraction_allowance(self):
        data = inputs()
        data["probe_vectors"][0]["vector"] = [
            v * 2.0 for v in data["probe_vectors"][0]["vector"]]
        data["thresholds"]["max_norm_violation_fraction"] = 0.05
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_zero_vector_rejects(self):
        data = inputs()
        data["probe_vectors"][0]["vector"] = [0.0] * 16
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["probe"]["zero_vectors"], 1)

    def test_dimension_mismatch_rejects(self):
        data = inputs()
        for item in data["probe_vectors"]:
            item["vector"] = item["vector"][:12]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_non_finite_value_rejects(self):
        data = inputs()
        data["probe_vectors"][0]["vector"][0] = float("nan")
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_missing_probe_vectors_holds(self):
        data = inputs()
        data["probe_vectors"] = None
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_undersized_probe_holds(self):
        data = inputs()
        data["probe_vectors"] = data["probe_vectors"][:10]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_duplicate_probe_ids_hold(self):
        data = inputs()
        data["probe_vectors"][1]["id"] = data["probe_vectors"][0]["id"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_bare_vector_lists_accepted(self):
        data = inputs()
        data["probe_vectors"] = [
            item["vector"] for item in data["probe_vectors"]]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_unnormalized_index_skips_norm_check(self):
        data = inputs()
        for party in ("candidate", "writer", "reader"):
            data[party]["normalization"] = "none"
        for item in data["probe_vectors"]:
            item["vector"] = [v * 3.0 for v in item["vector"]]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")
        self.assertAlmostEqual(report["probe"]["norm_mean"], 3.0,
                               places=4)


class EmbeddingGateRecallTests(unittest.TestCase):
    def test_recall_change_interval_reported(self):
        report = evaluate_embedding_promotion(**inputs())
        row = report["recall_suites"][0]
        self.assertEqual(row["status"], "ok")
        self.assertAlmostEqual(row["change"], 0.03)
        self.assertLess(row["change_ci_low"], row["change"])
        self.assertGreater(row["change_ci_high"], row["change"])

    def test_recall_regression_rejects(self):
        data = inputs()
        data["recall_evidence"]["suites"][0]["candidate"]["hits"] = 480
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_slice_collapse_rejects(self):
        data = inputs()
        data["recall_evidence"]["suites"][1]["candidate"]["hits"] = 1700
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["recall_suites"][0]["status"], "ok")
        self.assertEqual(report["recall_suites"][1]["status"], "reject")

    def test_straddling_interval_holds(self):
        data = inputs()
        suite = data["recall_evidence"]["suites"][0]
        suite["candidate"] = {"n": 400, "hits": 360}
        suite["incumbent"] = {"n": 400, "hits": 364}
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("straddles", report["recall_suites"][0]["reason"])

    def test_missing_recall_evidence_holds(self):
        data = inputs()
        data["recall_evidence"] = None
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_undersized_recall_holds(self):
        data = inputs()
        suite = data["recall_evidence"]["suites"][0]
        suite["candidate"] = {"n": 50, "hits": 47}
        suite["incumbent"] = {"n": 50, "hits": 45}
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_unpinned_evidence_holds(self):
        data = inputs()
        data["recall_evidence"] = data["recall_evidence"]["suites"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_pin_mismatch_rejects(self):
        data = inputs()
        data["recall_evidence"]["candidate_index_version"] = "99"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_model_pin_mismatch_rejects(self):
        data = inputs()
        data["recall_evidence"]["candidate_embedding_model"] = \
            "embed-model-a"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_duplicate_suite_holds(self):
        data = inputs()
        suites = data["recall_evidence"]["suites"]
        suites.append(copy.deepcopy(suites[0]))
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_missing_required_suite_holds(self):
        data = inputs()
        data["thresholds"]["required_suites"] = ["other-suite"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_missing_k_holds(self):
        data = inputs()
        del data["recall_evidence"]["suites"][0]["k"]
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_score_with_interval_accepted(self):
        data = inputs()
        suite = data["recall_evidence"]["suites"][0]
        suite["candidate"] = {
            "n": 600, "recall": 0.93, "ci_low": 0.905,
            "ci_high": 0.949, "confidence": 0.95}
        suite["incumbent"] = {
            "n": 600, "recall": 0.90, "ci_low": 0.872,
            "ci_high": 0.923, "confidence": 0.95}
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_score_without_interval_holds(self):
        data = inputs()
        suite = data["recall_evidence"]["suites"][0]
        suite["candidate"] = {"n": 600, "recall": 0.93}
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_fabricated_interval_precision_holds(self):
        data = inputs()
        suite = data["recall_evidence"]["suites"][0]
        suite["candidate"] = {
            "n": 600, "recall": 0.93, "ci_low": 0.929,
            "ci_high": 0.931, "confidence": 0.95}
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")

    def test_candidate_recall_floor_rejects(self):
        data = inputs()
        data["thresholds"]["min_candidate_recall"] = 0.95
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_hits_above_n_holds(self):
        data = inputs()
        data["recall_evidence"]["suites"][0]["candidate"]["hits"] = 601
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")


class EmbeddingGateRollbackTests(unittest.TestCase):
    def test_missing_rollback_holds(self):
        data = inputs()
        data["rollback"] = None
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["rollback"]["status"], "hold")

    def test_rollback_to_candidate_rejects(self):
        data = inputs()
        data["rollback"]["index_version"] = "12"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_rollback_other_index_rejects(self):
        data = inputs()
        data["rollback"]["index_name"] = "other-docs"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")

    def test_older_rollback_allowed_by_default(self):
        data = inputs()
        data["rollback"]["index_version"] = "10"
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")

    def test_require_rollback_is_incumbent(self):
        data = inputs()
        data["rollback"]["index_version"] = "10"
        data["thresholds"]["require_rollback_is_incumbent"] = True
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "reject")


class EmbeddingGateThresholdTests(unittest.TestCase):
    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            EmbeddingGateThresholds.from_dict({"min_coveragee": 0.9})

    def test_invalid_threshold_values_rejected(self):
        with self.assertRaises(ValueError):
            EmbeddingGateThresholds(min_coverage=1.5)
        with self.assertRaises(ValueError):
            EmbeddingGateThresholds(confidence=1.0)
        with self.assertRaises(ValueError):
            EmbeddingGateThresholds(min_probe_vectors=-1)
        with self.assertRaises(ValueError):
            EmbeddingGateThresholds(required_suites=["a", "a"])

    def test_thresholds_object_accepted(self):
        data = inputs()
        data["thresholds"] = EmbeddingGateThresholds(
            required_suites=["synthetic-support-recall"])
        report = evaluate_embedding_promotion(**data)
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(
            report["thresholds"]["required_suites"],
            ["synthetic-support-recall"])

    def test_nothing_supplied_holds(self):
        report = evaluate_embedding_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])


class EmbeddingGateCliTests(unittest.TestCase):
    def _write_config(self, data):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(data, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_cli_promote_exit_zero(self):
        path = self._write_config(inputs())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["embedding-gate", path])
        self.assertEqual(code, 0)
        self.assertIn("promote", out.getvalue())

    def test_cli_hold_and_reject_exit_codes(self):
        data = inputs()
        data["coverage"]["indexed_documents"] = 9000
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["embedding-gate", self._write_config(data)]), 2)
        data = inputs()
        data["reader"]["embedding_model"] = "embed-model-a"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["embedding-gate", self._write_config(data)]), 3)

    def test_cli_json_output(self):
        path = self._write_config(inputs())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["embedding-gate", path, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["verdict"],
                         "promote")

    def test_cli_unknown_config_key_errors(self):
        data = inputs()
        data["surprise"] = True
        with contextlib.redirect_stderr(io.StringIO()):
            code = main(["embedding-gate", self._write_config(data)])
        self.assertEqual(code, 1)

    def test_format_mentions_verdict_and_recall(self):
        text = format_embedding_gate(
            evaluate_embedding_promotion(**inputs()))
        self.assertIn("Embedding gate verdict: promote", text)
        self.assertIn("recall@10", text)

    def test_demo_includes_embedding_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo(as_json=True)
        self.assertEqual(report["embedding_gate"]["verdict"],
                         "promote")


if __name__ == "__main__":
    unittest.main()
