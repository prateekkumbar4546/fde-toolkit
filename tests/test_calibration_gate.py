import copy
import hashlib
import unittest

from fde_toolkit.calibration_gate import (
    CalibrationGateThresholds,
    evaluate_calibration_promotion,
    format_calibration_gate,
)
from fde_toolkit.synthetic import synthetic_calibration_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def refresh_declared(inputs):
    """Reset declared headline numbers to the record values."""
    report = evaluate_calibration_promotion(**inputs)
    candidate = report["summary"].get("candidate")
    if candidate:
        inputs["candidate"]["declared_ece"] = round(
            candidate["ece"], 6)
        inputs["candidate"]["declared_brier"] = round(
            candidate["brier"], 6)
        inputs["candidate"]["declared_mean_confidence"] = round(
            candidate["mean_confidence"], 6)
        inputs["candidate"]["declared_accuracy"] = round(
            candidate["accuracy"], 6)
    return inputs


def verdict(mutate=None, refresh=False):
    inputs = copy.deepcopy(synthetic_calibration_gate_inputs())
    if mutate:
        mutate(inputs)
    if refresh:
        refresh_declared(inputs)
    return evaluate_calibration_promotion(**inputs)


class CalibrationGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None, refresh=False):
        report = verdict(mutate, refresh=refresh)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        summary = report["summary"]
        self.assertEqual(summary["records"], 600)
        self.assertAlmostEqual(
            summary["candidate"]["ece"], 0.005, places=6)
        self.assertAlmostEqual(
            summary["baseline"]["ece"], 0.080, places=6)
        self.assertAlmostEqual(summary["ece_delta"], -0.075,
                               places=6)
        self.assertLess(
            summary["bootstrap"]["candidate_ece_interval"][1],
            0.05)
        self.assertLess(
            summary["bootstrap"]["ece_delta_interval"][1], -0.005)
        self.assertIn("calibration gate: promote",
                      format_calibration_gate(report))

    def test_bootstrap_is_deterministic(self):
        first = verdict()["summary"]["bootstrap"]
        second = verdict()["summary"]["bootstrap"]
        self.assertEqual(first, second)

    def test_model_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            model_digest=digest("other-model")))

    def test_tokenizer_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            tokenizer_digest=digest("other-tokenizer")))

    def test_same_config_digest_rejects(self):
        def mutate(i):
            i["candidate"]["config_digest"] = \
                i["baseline"]["config_digest"]
        self.assertVerdict("reject", mutate)

    def test_same_version_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            version="1.0.0"))

    def test_wrong_environment_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            environment="staging"))

    def test_none_method_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            method="none"))

    def test_unknown_method_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            method="magic"))

    def test_temperature_one_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            temperature=1.0))

    def test_temperature_near_one_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            temperature=1.01))

    def test_temperature_out_of_bounds_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            temperature=25.0))

    def test_missing_temperature_holds(self):
        self.assertVerdict(
            "hold", lambda i: i["candidate"].pop("temperature"))

    def test_platt_negative_slope_rejects(self):
        def mutate(i):
            i["candidate"].update(method="platt", platt_slope=-0.5,
                                  platt_intercept=0.1)
        self.assertVerdict("reject", mutate)

    def test_platt_identity_rejects(self):
        def mutate(i):
            i["candidate"].update(method="platt", platt_slope=1.0,
                                  platt_intercept=0.0)
        self.assertVerdict("reject", mutate)

    def test_platt_valid_promotes(self):
        def mutate(i):
            i["candidate"].update(method="platt", platt_slope=0.7,
                                  platt_intercept=-0.2)
        self.assertVerdict("promote", mutate)

    def test_isotonic_non_monotone_values_reject(self):
        def mutate(i):
            i["candidate"].update(
                method="isotonic",
                bin_edges=[0.0, 0.5, 0.8, 1.0],
                bin_values=[0.4, 0.9, 0.7])
        self.assertVerdict("reject", mutate)

    def test_isotonic_valid_promotes(self):
        def mutate(i):
            i["candidate"].update(
                method="isotonic",
                bin_edges=[0.0, 0.5, 0.8, 1.0],
                bin_values=[0.4, 0.7, 0.9])
        self.assertVerdict("promote", mutate)

    def test_binned_edges_not_increasing_reject(self):
        def mutate(i):
            i["candidate"].update(
                method="binned",
                bin_edges=[0.0, 0.8, 0.5, 1.0],
                bin_values=[0.4, 0.7, 0.9])
        self.assertVerdict("reject", mutate)

    def test_too_few_ece_bins_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            ece_bins=2))

    def test_missing_ece_bins_holds(self):
        self.assertVerdict(
            "hold", lambda i: i["candidate"].pop("ece_bins"))

    def test_fit_on_eval_dataset_rejects(self):
        def mutate(i):
            i["candidate"]["fit_dataset_digest"] = \
                i["candidate"]["eval_dataset_digest"]
        self.assertVerdict("reject", mutate)

    def test_fit_record_overlap_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            fit_record_ids=["syn-calibration-1"]))

    def test_thin_fit_sample_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            fit_sample_count=100))

    def test_fit_at_minimum_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            fit_sample_count=500))

    def test_missing_fit_digest_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "fit_dataset_digest"))

    def test_fitted_after_measured_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            fitted_at="2026-12-31T09:00:00Z"))

    def test_stale_measurement_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            fitted_at="2026-10-20T09:00:00Z",
            measured_at="2026-11-01T09:00:00Z"))

    def test_rollback_not_incumbent_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_config_digest=digest("somewhere-else")))

    def test_surface_without_method_support_rejects(self):
        def mutate(i):
            i["surfaces"][0]["supported_methods"] = ["platt"]
        self.assertVerdict("reject", mutate)

    def test_surface_bin_limit_rejects(self):
        def mutate(i):
            i["surfaces"][1]["max_bins_supported"] = 5
        self.assertVerdict("reject", mutate)

    def test_candidate_already_resident_rejects(self):
        def mutate(i):
            i["surfaces"][0]["resident_config_digests"] = [
                i["candidate"]["config_digest"]]
        self.assertVerdict("reject", mutate)

    def test_missing_required_surface_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            surfaces=i["surfaces"][:1]))

    def test_no_surfaces_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            surfaces=None))

    def test_duplicate_case_id_holds(self):
        def mutate(i):
            i["records"][1]["case_id"] = i["records"][0]["case_id"]
        self.assertVerdict("hold", mutate, refresh=True)

    def test_unpinned_record_holds(self):
        def mutate(i):
            i["records"][0]["candidate_version"] = "0.9.0"
        self.assertVerdict("hold", mutate, refresh=True)

    def test_record_digest_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_digest"] = digest("other")
        self.assertVerdict("reject", mutate)

    def test_confidence_out_of_range_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_confidence"] = 1.4
        self.assertVerdict("reject", mutate)

    def test_declared_ece_not_recomputing_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_ece=0.001))

    def test_declared_within_tolerance_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            declared_ece=i["candidate"]["declared_ece"] + 0.001))

    def test_missing_declared_brier_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "declared_brier"))

    def test_overconfident_candidate_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_confidence"] = round(min(
                    0.99, record["candidate_confidence"] + 0.10), 2)
        self.assertVerdict("reject", mutate, refresh=True)

    def test_constant_confidence_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_confidence"] = 0.78
        self.assertVerdict("reject", mutate, refresh=True)

    def test_inverted_confidence_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_confidence"] = round(
                    1.55 - record["candidate_confidence"], 2)
        self.assertVerdict("reject", mutate, refresh=True)

    def test_one_slice_overconfident_rejects(self):
        def mutate(i):
            for record in i["records"]:
                if record["slice"] == "code":
                    record["candidate_confidence"] = round(min(
                        0.99,
                        record["candidate_confidence"] + 0.12), 2)
        self.assertVerdict("reject", mutate, refresh=True)

    def test_no_improvement_over_incumbent_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["baseline_confidence"] = \
                    record["candidate_confidence"]
        self.assertVerdict("reject", mutate, refresh=True)

    def test_high_confidence_errors_reject(self):
        def mutate(i):
            flipped = 0
            for record in i["records"]:
                if record["candidate_confidence"] >= 0.90 \
                        and record["correct"] and flipped < 60:
                    record["correct"] = False
                    flipped += 1
        self.assertVerdict("reject", mutate, refresh=True)

    def test_abstaining_candidate_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_confidence"] = round(
                    record["candidate_confidence"] * 0.7, 4)
        self.assertVerdict("reject", mutate, refresh=True)

    def test_min_records_threshold_holds(self):
        def mutate(i):
            i["thresholds"] = dict(i["thresholds"],
                                   min_records=1000)
        self.assertVerdict("hold", mutate)

    def test_required_slice_missing_holds(self):
        def mutate(i):
            i["thresholds"] = dict(
                i["thresholds"],
                required_slices=["general", "code", "math"])
        self.assertVerdict("hold", mutate)

    def test_reject_reported_alongside_hold(self):
        def mutate(i):
            i["candidate"]["temperature"] = 1.0
            i["candidate"].pop("declared_brier")
        report = self.assertVerdict("reject", mutate)
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)

    def test_thresholds_from_dict_rejects_unknown(self):
        with self.assertRaises(ValueError):
            CalibrationGateThresholds.from_dict({"nope": 1})

    def test_thresholds_validation(self):
        with self.assertRaises(ValueError):
            CalibrationGateThresholds(max_ece=2.0)
        with self.assertRaises(ValueError):
            CalibrationGateThresholds(min_bins=10, max_bins=5)

    def test_empty_inputs_hold(self):
        report = evaluate_calibration_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["records"], 0)


if __name__ == "__main__":
    unittest.main()
