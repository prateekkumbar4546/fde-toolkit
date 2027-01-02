import copy
import hashlib
import math
import unittest

from fde_toolkit.context_gate import (
    ContextGateThresholds,
    evaluate_context_promotion,
    format_context_gate,
)
from fde_toolkit.synthetic import synthetic_context_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def refresh_declared(inputs):
    """Reset declared long numbers to the record values."""
    report = evaluate_context_promotion(**inputs)
    summary = report["summary"]
    if "long_score_mean" in summary:
        inputs["candidate"]["declared_long_score_mean"] = \
            summary["long_score_mean"]
        inputs["candidate"]["declared_worst_bucket_score"] = \
            summary["worst_bucket_score"]
        inputs["candidate"]["declared_max_prompt_tokens"] = \
            summary["max_prompt_tokens"]
        inputs["candidate"][
            "declared_position_coverage_fraction"] = \
            summary["position_coverage_fraction"]
    return inputs


def verdict(mutate=None, refresh=False):
    inputs = copy.deepcopy(synthetic_context_gate_inputs())
    if mutate:
        mutate(inputs)
    if refresh:
        refresh_declared(inputs)
    return evaluate_context_promotion(**inputs)


class ContextGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None, refresh=False):
        report = verdict(mutate, refresh=refresh)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        summary = report["summary"]
        self.assertEqual(summary["records"], 90)
        self.assertEqual(summary["short_records"], 45)
        self.assertEqual(summary["long_records"], 45)
        self.assertEqual(summary["extension_factor"], 4.0)
        self.assertEqual(summary["kv_bytes_per_token"], 131072)
        self.assertEqual(summary["kv_bytes_at_max_context"],
                         4294967296)
        self.assertGreater(
            summary["position_coverage_fraction"], 0.98)
        self.assertEqual(summary["worst_bucket"], 3)
        self.assertAlmostEqual(
            summary["position_degradation"], 0.04, places=6)

    def test_format_names_verdict_and_window(self):
        text = format_context_gate(verdict())
        self.assertIn("context gate: promote", text)
        self.assertIn("32768", text)

    def test_linear_scaling_promotes(self):
        def mutate(inputs):
            inputs["candidate"]["scaling_method"] = "linear"
            inputs["candidate"].pop("declared_attention_factor")
            for surface in inputs["surfaces"]:
                surface["supported_scaling_methods"] = ["linear"]
        self.assertVerdict("promote", mutate)

    def test_dynamic_ntk_theta_recomputes(self):
        def mutate(inputs):
            cand = inputs["candidate"]
            cand["scaling_method"] = "dynamic_ntk"
            cand.pop("declared_attention_factor")
            cand["declared_effective_rope_theta"] = \
                500000.0 * 4.0 ** (128 / 126)
        self.assertVerdict("promote", mutate)

    def test_dynamic_ntk_with_unchanged_theta_rejects(self):
        def mutate(inputs):
            cand = inputs["candidate"]
            cand["scaling_method"] = "dynamic_ntk"
            cand.pop("declared_attention_factor")
        self.assertVerdict("reject", mutate)

    def test_yarn_attention_factor_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["declared_attention_factor"] = 1.0
        self.assertVerdict("reject", mutate)

    def test_missing_attention_factor_holds(self):
        def mutate(inputs):
            inputs["candidate"].pop("declared_attention_factor")
        self.assertVerdict("hold", mutate)

    def test_no_scaling_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["scaling_method"] = "none"
        self.assertVerdict("reject", mutate)

    def test_unknown_scaling_holds(self):
        def mutate(inputs):
            inputs["candidate"]["scaling_method"] = "magic"
        self.assertVerdict("hold", mutate)

    def test_scaling_factor_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["scaling_factor"] = 2.0
        self.assertVerdict("reject", mutate)

    def test_window_not_exceeding_original_rejects(self):
        def mutate(inputs):
            cand = inputs["candidate"]
            cand["max_context_tokens"] = 8192
            cand["scaling_factor"] = 1.0
            cand["declared_extension_factor"] = 1.0
            cand["declared_kv_bytes_at_max_context"] = \
                131072 * 8192
        self.assertVerdict("reject", mutate)

    def test_extension_past_ceiling_rejects(self):
        def mutate(inputs):
            cand = inputs["candidate"]
            cand["max_context_tokens"] = 131072
            cand["scaling_factor"] = 16.0
            cand["declared_extension_factor"] = 16.0
            cand["declared_kv_bytes_at_max_context"] = \
                131072 * 131072
            cand["declared_attention_factor"] = \
                0.1 * math.log(16.0) + 1.0
            for surface in inputs["surfaces"]:
                surface["max_context_supported"] = 262144
                surface["concurrent_sequences"] = 1
        self.assertVerdict("reject", mutate)

    def test_odd_head_dim_rejects(self):
        def mutate(inputs):
            for side in ("candidate", "baseline"):
                inputs[side]["head_dim"] = 127
            inputs["candidate"]["declared_kv_bytes_per_token"] = \
                2 * 32 * 8 * 127 * 2
            inputs["candidate"][
                "declared_kv_bytes_at_max_context"] = \
                2 * 32 * 8 * 127 * 2 * 32768
        self.assertVerdict("reject", mutate)

    def test_sliding_window_below_max_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["sliding_window_tokens"] = 4096
        self.assertVerdict("reject", mutate)

    def test_sliding_window_allowed_by_caller_promotes(self):
        def mutate(inputs):
            inputs["candidate"]["sliding_window_tokens"] = 4096
            inputs["thresholds"][
                "allow_sliding_window_below_max"] = True
        self.assertVerdict("promote", mutate)

    def test_silent_truncation_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["overflow_policy"] = \
                "truncate_middle"
        self.assertVerdict("reject", mutate)

    def test_missing_overflow_policy_holds(self):
        def mutate(inputs):
            inputs["candidate"].pop("overflow_policy")
        self.assertVerdict("hold", mutate)

    def test_declared_kv_per_token_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"][
                "declared_kv_bytes_per_token"] = 65536
        self.assertVerdict("reject", mutate)

    def test_declared_kv_at_max_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"][
                "declared_kv_bytes_at_max_context"] = 1000000000
        self.assertVerdict("reject", mutate)

    def test_model_digest_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["model_digest"] = digest("other")
        self.assertVerdict("reject", mutate)

    def test_layer_count_mismatch_rejects(self):
        def mutate(inputs):
            inputs["baseline"]["num_layers"] = 16
        self.assertVerdict("reject", mutate)

    def test_same_version_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["version"] = "1.0.0"
            for record in inputs["records"]:
                record["candidate_version"] = "1.0.0"
        self.assertVerdict("reject", mutate)

    def test_surface_without_method_rejects(self):
        def mutate(inputs):
            inputs["surfaces"][0][
                "supported_scaling_methods"] = ["linear"]
        self.assertVerdict("reject", mutate)

    def test_surface_window_limit_rejects(self):
        def mutate(inputs):
            inputs["surfaces"][0]["max_context_supported"] = 16384
        self.assertVerdict("reject", mutate)

    def test_surface_concurrency_memory_rejects(self):
        def mutate(inputs):
            inputs["surfaces"][0]["concurrent_sequences"] = 64
        self.assertVerdict("reject", mutate)

    def test_candidate_already_resident_rejects(self):
        def mutate(inputs):
            inputs["surfaces"][0]["resident_config_digests"] = [
                inputs["candidate"]["config_digest"]]
        self.assertVerdict("reject", mutate)

    def test_missing_surfaces_holds(self):
        def mutate(inputs):
            inputs["surfaces"] = None
        self.assertVerdict("hold", mutate)

    def test_missing_required_surface_holds(self):
        def mutate(inputs):
            inputs["surfaces"] = inputs["surfaces"][:1]
        self.assertVerdict("hold", mutate)

    def test_rollback_not_incumbent_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["rollback_config_digest"] = \
                digest("somewhere-else")
        self.assertVerdict("reject", mutate)

    def test_prompt_past_window_rejects(self):
        def mutate(inputs):
            long_records = [r for r in inputs["records"]
                            if r["prompt_tokens"] > 8192]
            long_records[0]["prompt_tokens"] = 40000
            long_records[0]["answer_position_tokens"] = 10
        self.assertVerdict("reject", mutate)

    def test_baseline_score_on_long_record_rejects(self):
        def mutate(inputs):
            long_records = [r for r in inputs["records"]
                            if r["prompt_tokens"] > 8192]
            long_records[0]["baseline_score"] = 0.5
        self.assertVerdict("reject", mutate)

    def test_answer_position_outside_prompt_rejects(self):
        def mutate(inputs):
            record = inputs["records"][0]
            record["answer_position_tokens"] = \
                record["prompt_tokens"]
        self.assertVerdict("reject", mutate)

    def test_prompt_plus_output_past_window_rejects(self):
        def mutate(inputs):
            long_records = [r for r in inputs["records"]
                            if r["prompt_tokens"] > 8192]
            long_records[-1]["candidate_output_tokens"] = 1000
        self.assertVerdict("reject", mutate)

    def test_far_end_unmeasured_holds(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if record["prompt_tokens"] > 20000:
                    record["prompt_tokens"] = 20000
                    record["answer_position_tokens"] = 100
        self.assertVerdict("hold", mutate, refresh=True)

    def test_missing_far_bucket_holds(self):
        def mutate(inputs):
            inputs["records"] = [
                r for r in inputs["records"]
                if r["prompt_tokens"] < 24576]
            inputs["thresholds"]["min_records"] = 40
            inputs["thresholds"]["min_long_records"] = 20
        self.assertVerdict("hold", mutate, refresh=True)

    def test_low_long_score_rejects(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if record["prompt_tokens"] > 8192:
                    record["candidate_score"] = 0.60
        self.assertVerdict("reject", mutate, refresh=True)

    def test_worst_bucket_collapse_rejects(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if record["prompt_tokens"] >= 24576:
                    record["candidate_score"] = 0.60
        self.assertVerdict("reject", mutate, refresh=True)

    def test_position_degradation_rejects(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if 8192 < record["prompt_tokens"] < 16384:
                    record["candidate_score"] = 0.99
                elif record["prompt_tokens"] >= 24576:
                    record["candidate_score"] = 0.80
        self.assertVerdict("reject", mutate, refresh=True)

    def test_declared_long_mean_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["declared_long_score_mean"] = 0.99
        self.assertVerdict("reject", mutate)

    def test_declared_max_prompt_mismatch_rejects(self):
        def mutate(inputs):
            inputs["candidate"]["declared_max_prompt_tokens"] = \
                32768
        self.assertVerdict("reject", mutate)

    def test_short_slice_collapse_rejects(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if record["prompt_tokens"] <= 8192 \
                        and record["slice"] == "code":
                    record["candidate_score"] = \
                        record["baseline_score"] - 0.10
        self.assertVerdict("reject", mutate)

    def test_short_latency_regression_rejects(self):
        def mutate(inputs):
            for record in inputs["records"]:
                if record["prompt_tokens"] <= 8192:
                    record["candidate_latency_ms"] = \
                        record["baseline_latency_ms"] * 1.50
        self.assertVerdict("reject", mutate)

    def test_long_p95_budget_rejects(self):
        def mutate(inputs):
            inputs["thresholds"]["max_p95_latency_ms"] = 2000
        self.assertVerdict("reject", mutate)

    def test_thin_long_records_hold(self):
        def mutate(inputs):
            short = [r for r in inputs["records"]
                     if r["prompt_tokens"] <= 8192]
            long_records = [r for r in inputs["records"]
                            if r["prompt_tokens"] > 8192][:10]
            inputs["records"] = short + long_records
        self.assertVerdict("hold", mutate, refresh=True)

    def test_unpinned_records_hold(self):
        def mutate(inputs):
            for record in inputs["records"]:
                record["candidate_version"] = "0.9.0"
        self.assertVerdict("hold", mutate)

    def test_duplicate_case_holds(self):
        def mutate(inputs):
            inputs["records"][1]["case_id"] = \
                inputs["records"][0]["case_id"]
        self.assertVerdict("hold", mutate)

    def test_record_digest_mismatch_rejects(self):
        def mutate(inputs):
            inputs["records"][0]["candidate_digest"] = \
                digest("other-config")
        self.assertVerdict("reject", mutate)

    def test_stale_measurement_holds(self):
        def mutate(inputs):
            inputs["candidate"]["measured_at"] = \
                "2026-01-01T09:00:00Z"
        self.assertVerdict("hold", mutate)

    def test_missing_declared_holds(self):
        def mutate(inputs):
            inputs["candidate"].pop("declared_long_score_mean")
        self.assertVerdict("hold", mutate)

    def test_unknown_candidate_field_holds(self):
        def mutate(inputs):
            inputs["candidate"]["surprise"] = True
        self.assertVerdict("hold", mutate)

    def test_reject_beats_missing_declared(self):
        def mutate(inputs):
            inputs["candidate"]["overflow_policy"] = \
                "truncate_head"
            inputs["candidate"].pop("declared_long_score_mean")
        self.assertVerdict("reject", mutate)

    def test_thresholds_from_dict_round_trip(self):
        limits = ContextGateThresholds.from_dict(
            {"min_records": 10, "required_slices": ["general"]})
        self.assertEqual(limits.min_records, 10)
        self.assertEqual(limits.to_dict()["required_slices"],
                         ["general"])
        with self.assertRaises(ValueError):
            ContextGateThresholds.from_dict({"nope": 1})
        with self.assertRaises(ValueError):
            ContextGateThresholds(max_extension_factor=1.0)

    def test_empty_inputs_hold(self):
        report = evaluate_context_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])


if __name__ == "__main__":
    unittest.main()
