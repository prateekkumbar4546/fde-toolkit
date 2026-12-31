import copy
import hashlib
import unittest

from fde_toolkit.adapter_gate import (
    AdapterGateThresholds,
    evaluate_adapter_promotion,
    format_adapter_gate,
)
from fde_toolkit.synthetic import synthetic_adapter_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def verdict(mutate=None):
    inputs = copy.deepcopy(synthetic_adapter_gate_inputs())
    if mutate:
        mutate(inputs)
    return evaluate_adapter_promotion(**inputs)


class AdapterGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None):
        report = verdict(mutate)
        self.assertEqual(report["verdict"], expected, report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        self.assertEqual(report["summary"]["records"], 60)
        self.assertEqual(report["summary"]["effective_scale"], 2.0)
        self.assertIn("adapter gate: promote",
                      format_adapter_gate(report))

    def test_base_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            base_model_digest=digest("other-base")))

    def test_tokenizer_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            tokenizer_digest=digest("other-tokenizer")))

    def test_same_adapter_digest_rejects(self):
        def mutate(i):
            i["candidate"]["adapter_digest"] = \
                i["baseline"]["adapter_digest"]
        self.assertVerdict("reject", mutate)

    def test_same_name_and_version_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            version="1.0.0"))

    def test_merged_candidate_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            merged=True))

    def test_missing_merged_flag_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop("merged"))

    def test_declared_scale_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_scale=1.0))

    def test_rslora_scale_arithmetic(self):
        def mutate(i):
            i["candidate"].update(scaling_mode="rslora", alpha=8,
                                  declared_scale=2.0)
        report = self.assertVerdict("promote", mutate)
        self.assertEqual(report["summary"]["effective_scale"], 2.0)

    def test_effective_scale_ceiling_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            alpha=256, declared_scale=16.0))

    def test_unknown_target_module_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            target_modules=["q_proj", "q_porj"]))

    def test_duplicate_target_module_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            target_modules=["q_proj", "q_proj"]))

    def test_dropout_out_of_range_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            dropout=1.0))

    def test_precision_bits_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            bits=32))

    def test_size_too_small_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            adapter_bytes=40_000_000))

    def test_size_overhead_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            adapter_bytes=160_000_000))

    def test_trainable_fraction_rejects(self):
        def mutate(i):
            i["candidate"].update(
                trainable_parameter_count=800_000_000,
                adapter_bytes=1_680_000_000)
            for surface in i["surfaces"]:
                surface["adapter_memory_budget_bytes"] = 4_000_000_000
        self.assertVerdict("reject", mutate)

    def test_training_digest_leak_rejects(self):
        def mutate(i):
            i["candidate"]["training_dataset_digest"] = \
                i["candidate"]["eval_dataset_digest"]
        self.assertVerdict("reject", mutate)

    def test_training_record_leak_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            training_record_ids=["syn-adapter-1"]))

    def test_missing_training_provenance_holds(self):
        def mutate(i):
            i["candidate"].pop("training_dataset_digest")
            i["candidate"].pop("training_record_ids")
        self.assertVerdict("hold", mutate)

    def test_surface_rank_limit_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][0].update(
            max_rank=8))

    def test_surface_base_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][1].update(
            base_model_digest=digest("other-base")))

    def test_surface_no_slot_rejects(self):
        def mutate(i):
            surface = i["surfaces"][0]
            surface["resident_adapter_digests"] = [
                digest(f"resident-{n}") for n in range(4)]
        self.assertVerdict("reject", mutate)

    def test_surface_memory_budget_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][0].update(
            adapter_memory_budget_bytes=220_000_000))

    def test_candidate_already_resident_rejects(self):
        def mutate(i):
            i["surfaces"][0]["resident_adapter_digests"].append(
                i["candidate"]["adapter_digest"])
        self.assertVerdict("reject", mutate)

    def test_missing_surfaces_holds(self):
        self.assertVerdict("hold", lambda i: i.update(surfaces=[]))

    def test_missing_required_surface_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            surfaces=i["surfaces"][:1]))

    def test_quality_collapse_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_score"] = round(
                    record["baseline_score"] - 0.05, 4)
        self.assertVerdict("reject", mutate)

    def test_slice_collapse_rejects(self):
        def mutate(i):
            for record in i["records"]:
                if record["slice"] == "math":
                    record["candidate_score"] = round(
                        record["baseline_score"] - 0.08, 4)
        self.assertVerdict("reject", mutate)

    def test_latency_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_latency_ms"] = round(
                    record["baseline_latency_ms"] * 1.3, 1)
        self.assertVerdict("reject", mutate)

    def test_output_length_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_output_tokens"] = \
                    record["baseline_output_tokens"] * 2
        self.assertVerdict("reject", mutate)

    def test_error_rate_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_success"] = False
        self.assertVerdict("reject", mutate)

    def test_record_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["records"][0].update(
            candidate_digest=digest("other-adapter")))

    def test_unpinned_records_hold(self):
        def mutate(i):
            for record in i["records"]:
                record["environment"] = "staging"
        self.assertVerdict("hold", mutate)

    def test_thin_records_hold(self):
        self.assertVerdict("hold", lambda i: i.update(
            records=i["records"][:12]))

    def test_duplicate_case_ids_hold(self):
        def mutate(i):
            i["records"][1]["case_id"] = i["records"][0]["case_id"]
        self.assertVerdict("hold", mutate)

    def test_missing_required_slice_holds(self):
        def mutate(i):
            i["records"] = [r for r in i["records"]
                            if r["slice"] != "math"]
        self.assertVerdict("hold", mutate)

    def test_stale_measurement_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            measured_at="2026-10-01T09:00:00Z"))

    def test_missing_rollback_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "rollback_adapter_digest"))

    def test_wrong_rollback_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_adapter_digest=digest("other-adapter")))

    def test_reject_reports_next_to_holds(self):
        def mutate(i):
            i["candidate"]["training_dataset_digest"] = \
                i["candidate"]["eval_dataset_digest"]
            i["candidate"].pop("merged")
        report = self.assertVerdict("reject", mutate)
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)

    def test_unknown_field_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            lora_rank=16))

    def test_thresholds_round_trip_and_validation(self):
        limits = AdapterGateThresholds.from_dict(
            {"required_slices": ["general"]})
        self.assertEqual(limits.to_dict()["required_slices"],
                         ["general"])
        with self.assertRaises(ValueError):
            AdapterGateThresholds.from_dict({"nope": 1})
        with self.assertRaises(ValueError):
            AdapterGateThresholds(max_trainable_fraction=0)


if __name__ == "__main__":
    unittest.main()
