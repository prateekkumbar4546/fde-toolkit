import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    QuantizationGateThresholds,
    evaluate_quantization_promotion,
    format_quantization_gate,
)
from fde_toolkit.cli import main, run_demo
from fde_toolkit.synthetic import synthetic_quantization_gate_inputs


def base_inputs():
    return copy.deepcopy(synthetic_quantization_gate_inputs())


def verdict(inputs):
    return evaluate_quantization_promotion(**inputs)["verdict"]


def other_digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


class QuantizationGateVerdictTests(unittest.TestCase):
    def test_synthetic_candidate_promotes(self):
        report = evaluate_quantization_promotion(**base_inputs())
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["summary"]["n_pinned_records"], 60)
        self.assertAlmostEqual(
            report["summary"]["compression_ratio"], 3.4783, places=3)
        self.assertAlmostEqual(
            report["summary"]["quality_delta_mean"], -0.00205, places=4)

    def test_no_inputs_holds(self):
        report = evaluate_quantization_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])

    def test_unknown_candidate_field_holds(self):
        inputs = base_inputs()
        inputs["candidate"]["lora_rank"] = 16
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_candidate_version_holds(self):
        inputs = base_inputs()
        del inputs["candidate"]["version"]
        self.assertEqual(verdict(inputs), "hold")

    def test_base_model_digest_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["base_model_digest"] = other_digest("other")
        self.assertEqual(verdict(inputs), "reject")

    def test_tokenizer_digest_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["baseline"]["tokenizer_digest"] = other_digest("other")
        self.assertEqual(verdict(inputs), "reject")

    def test_parameter_count_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["parameter_count"] = 7_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_environment_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["baseline"]["environment"] = "staging"
        self.assertEqual(verdict(inputs), "reject")

    def test_identical_artifact_digests_reject(self):
        inputs = base_inputs()
        inputs["candidate"]["artifact_digest"] = \
            inputs["baseline"]["artifact_digest"]
        for record in inputs["records"]:
            record["candidate_digest"] = record["baseline_digest"]
        self.assertEqual(verdict(inputs), "reject")

    def test_bits_not_below_baseline_rejects(self):
        inputs = base_inputs()
        inputs["candidate"].update(
            method="custom", bits=8, group_size=None)
        inputs["baseline"].update(precision="fp8", bits=8)
        self.assertEqual(verdict(inputs), "reject")

    def test_method_bits_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["method"] = "int8_static"
        self.assertEqual(verdict(inputs), "reject")

    def test_unknown_method_holds(self):
        inputs = base_inputs()
        inputs["candidate"]["method"] = "magicquant"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_group_size_holds(self):
        inputs = base_inputs()
        del inputs["candidate"]["group_size"]
        self.assertEqual(verdict(inputs), "hold")

    def test_baseline_precision_bits_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["baseline"]["bits"] = 32
        self.assertEqual(verdict(inputs), "reject")

    def test_declared_size_too_small_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["weight_bytes"] = 2_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_declared_size_overhead_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["weight_bytes"] = 7_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_weak_compression_rejects(self):
        inputs = base_inputs()
        inputs["thresholds"]["min_compression_ratio"] = 4.0
        self.assertEqual(verdict(inputs), "reject")

    def test_peak_memory_not_above_weights_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["peak_memory_bytes"] = 4_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_peak_memory_ratio_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["peak_memory_bytes"] = 17_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_device_memory_fraction_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["device_memory_bytes"] = 7_000_000_000
        self.assertEqual(verdict(inputs), "reject")

    def test_missing_calibration_digest_holds(self):
        inputs = base_inputs()
        del inputs["candidate"]["calibration_dataset_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_thin_calibration_holds(self):
        inputs = base_inputs()
        inputs["candidate"]["calibration_sample_count"] = 32
        self.assertEqual(verdict(inputs), "hold")

    def test_calibration_digest_equals_eval_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["calibration_dataset_digest"] = \
            inputs["candidate"]["eval_dataset_digest"]
        self.assertEqual(verdict(inputs), "reject")

    def test_calibration_record_overlap_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["calibration_record_ids"] = ["syn-quant-1"]
        self.assertEqual(verdict(inputs), "reject")

    def test_dynamic_int8_needs_no_calibration(self):
        inputs = base_inputs()
        cand = inputs["candidate"]
        cand.update(method="int8_dynamic", bits=8, group_size=None,
                    weight_bytes=8_400_000_000,
                    peak_memory_bytes=10_000_000_000)
        del cand["calibration_dataset_digest"]
        del cand["calibration_sample_count"]
        del cand["calibration_record_ids"]
        self.assertEqual(verdict(inputs), "promote")

    def test_missing_rollback_holds(self):
        inputs = base_inputs()
        del inputs["candidate"]["rollback_artifact_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_rollback_not_baseline_rejects(self):
        inputs = base_inputs()
        inputs["candidate"]["rollback_artifact_digest"] = \
            other_digest("elsewhere")
        self.assertEqual(verdict(inputs), "reject")

    def test_quality_collapse_rejects(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            record["candidate_score"] = round(
                record["baseline_score"] - 0.05, 4)
        self.assertEqual(verdict(inputs), "reject")

    def test_quality_straddle_holds(self):
        inputs = base_inputs()
        for index, record in enumerate(inputs["records"]):
            delta = 0.03 if index % 2 else -0.05
            record["candidate_score"] = round(
                record["baseline_score"] + delta, 4)
        self.assertEqual(verdict(inputs), "hold")

    def test_slice_collapse_rejects(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            if record["slice"] == "math":
                record["candidate_score"] = round(
                    record["baseline_score"] - 0.04, 4)
        self.assertEqual(verdict(inputs), "reject")

    def test_thin_slice_holds(self):
        inputs = base_inputs()
        inputs["records"] = [
            r for r in inputs["records"] if r["slice"] != "math"
        ] + [r for r in inputs["records"]
             if r["slice"] == "math"][:5]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_required_slice_holds(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_slices"] = ["legal"]
        self.assertEqual(verdict(inputs), "hold")

    def test_latency_regression_rejects(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            record["candidate_latency_ms"] = round(
                record["baseline_latency_ms"] * 1.3, 1)
        inputs["thresholds"].pop("max_p95_latency_ms")
        self.assertEqual(verdict(inputs), "reject")

    def test_p95_budget_rejects(self):
        inputs = base_inputs()
        inputs["thresholds"]["max_p95_latency_ms"] = 500
        self.assertEqual(verdict(inputs), "reject")

    def test_output_length_blowup_rejects(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            record["candidate_output_tokens"] = \
                record["baseline_output_tokens"] * 2
        self.assertEqual(verdict(inputs), "reject")

    def test_output_truncation_rejects(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            record["candidate_output_tokens"] = \
                record["baseline_output_tokens"] // 2
        self.assertEqual(verdict(inputs), "reject")

    def test_error_rate_regression_rejects(self):
        inputs = base_inputs()
        for index, record in enumerate(inputs["records"]):
            record["baseline_success"] = True
            record["candidate_success"] = index % 4 != 0
        self.assertEqual(verdict(inputs), "reject")

    def test_too_few_records_holds(self):
        inputs = base_inputs()
        inputs["records"] = inputs["records"][:12]
        self.assertEqual(verdict(inputs), "hold")

    def test_unpinned_records_ignored(self):
        inputs = base_inputs()
        for record in inputs["records"]:
            record["environment"] = "staging"
        report = evaluate_quantization_promotion(**inputs)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["n_ignored_records"], 60)
        self.assertEqual(report["summary"]["n_pinned_records"], 0)

    def test_record_digest_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["records"][0]["candidate_digest"] = other_digest("x")
        self.assertEqual(verdict(inputs), "reject")

    def test_duplicate_case_ids_hold(self):
        inputs = base_inputs()
        inputs["records"][1]["case_id"] = inputs["records"][0]["case_id"]
        self.assertEqual(verdict(inputs), "hold")

    def test_malformed_record_holds(self):
        inputs = base_inputs()
        inputs["records"][0]["candidate_score"] = 1.7
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_success_flag_holds(self):
        inputs = base_inputs()
        del inputs["records"][0]["candidate_success"]
        self.assertEqual(verdict(inputs), "hold")

    def test_stale_measurement_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2027-03-01T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_future_measurement_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2026-12-01T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_evaluated_at_holds(self):
        inputs = base_inputs()
        del inputs["evaluated_at"]
        self.assertEqual(verdict(inputs), "hold")

    def test_required_environment_mismatch_rejects(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_environment"] = "staging"
        self.assertEqual(verdict(inputs), "reject")

    def test_reject_reports_next_to_hold(self):
        inputs = base_inputs()
        inputs["candidate"]["calibration_record_ids"] = ["syn-quant-1"]
        del inputs["candidate"]["group_size"]
        report = evaluate_quantization_promotion(**inputs)
        self.assertEqual(report["verdict"], "reject")
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)
        self.assertIn("reject", statuses)

    def test_thresholds_object_and_validation(self):
        inputs = base_inputs()
        inputs["thresholds"] = QuantizationGateThresholds(
            required_slices=["general"])
        self.assertEqual(verdict(inputs), "promote")
        with self.assertRaises(ValueError):
            QuantizationGateThresholds(quality_margin=2)
        with self.assertRaises(ValueError):
            QuantizationGateThresholds.from_dict({"nope": 1})

    def test_format_names_verdict(self):
        report = evaluate_quantization_promotion(**base_inputs())
        text = format_quantization_gate(report)
        self.assertIn("quantization gate: promote", text)
        self.assertIn("compression ratio", text)


class QuantizationGateCliTests(unittest.TestCase):
    def _write(self, inputs):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(inputs, handle)
        handle.close()
        return handle.name

    def test_cli_promote_exit_zero(self):
        path = self._write(base_inputs())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["quantization-gate", path])
        self.assertEqual(code, 0)
        self.assertIn("promote", out.getvalue())

    def test_cli_hold_and_reject_exit_codes(self):
        inputs = base_inputs()
        del inputs["candidate"]["group_size"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["quantization-gate", self._write(inputs)]), 2)
        inputs = base_inputs()
        inputs["candidate"]["calibration_record_ids"] = ["syn-quant-1"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["quantization-gate", self._write(inputs)]), 3)

    def test_cli_json_and_unknown_key(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["quantization-gate", "--json",
                         self._write(base_inputs())])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["verdict"], "promote")
        inputs = base_inputs()
        inputs["surprise"] = {}
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["quantization-gate", self._write(inputs)]), 1)

    def test_demo_includes_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo()
        self.assertEqual(
            report["quantization_gate"]["verdict"], "promote")

    def test_example_config_promotes(self):
        path = (Path(__file__).resolve().parents[1] / "examples"
                / "synthetic-quantization-gate-config.json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["quantization-gate", str(path)]), 0)


if __name__ == "__main__":
    unittest.main()
