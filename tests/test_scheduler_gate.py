import copy
import hashlib
import unittest

from fde_toolkit.scheduler_gate import (
    SchedulerGateThresholds,
    evaluate_scheduler_promotion,
    format_scheduler_gate,
)
from fde_toolkit.synthetic import synthetic_scheduler_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def verdict(mutate=None):
    inputs = copy.deepcopy(synthetic_scheduler_gate_inputs())
    if mutate:
        mutate(inputs)
    return evaluate_scheduler_promotion(**inputs)


class SchedulerGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None):
        report = verdict(mutate)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        self.assertEqual(report["summary"]["records"], 60)
        self.assertEqual(
            report["summary"]["recomputed_kv_capacity_tokens"],
            396728)
        self.assertEqual(
            report["summary"]["recomputed_num_gpu_blocks"], 24795)
        self.assertEqual(
            report["summary"]["usable_kv_capacity_tokens"], 392752)
        self.assertEqual(
            report["summary"]["guaranteed_full_length_seqs"], 47)
        self.assertAlmostEqual(
            report["summary"]["overcommit_ratio"], 1.334909,
            places=6)
        self.assertAlmostEqual(
            report["summary"]["mean_throughput_ratio"], 1.25,
            places=6)
        self.assertIn("scheduler gate: promote",
                      format_scheduler_gate(report))

    def test_model_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            model_digest=digest("other-model")))

    def test_tokenizer_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            tokenizer_digest=digest("other-tokenizer")))

    def test_max_model_len_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            max_model_len=4096))

    def test_same_config_digest_rejects(self):
        def mutate(i):
            i["candidate"]["config_digest"] = \
                i["baseline"]["config_digest"]
        self.assertVerdict("reject", mutate)

    def test_same_name_and_version_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            version="1.0.0"))

    def test_budget_below_sequence_cap_rejects(self):
        def mutate(i):
            i["candidate"]["max_num_seqs"] = 16384
            for surface in i["surfaces"]:
                surface["max_num_seqs_supported"] = 32768
        self.assertVerdict("reject", mutate)

    def test_non_power_of_two_block_rejects(self):
        def mutate(i):
            i["candidate"]["block_size_tokens"] = 24
            for surface in i["surfaces"]:
                surface["supported_block_sizes"] = [24]
        self.assertVerdict("reject", mutate)

    def test_prompt_plus_output_past_context_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            max_prompt_tokens=7680))

    def test_unchunked_prefill_budget_below_prompt_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            chunked_prefill=False, max_num_batched_tokens=4096))

    def test_unchunked_prefill_with_room_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            chunked_prefill=False))

    def test_prefill_chunk_starving_decode_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            max_prefill_tokens_per_step=8000))

    def test_missing_prefill_chunk_cap_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "max_prefill_tokens_per_step"))

    def test_memory_utilization_past_ceiling_rejects(self):
        # Capacity arithmetic still matches at 0.99 only if the
        # declared numbers move with it, so move them too: the
        # ceiling alone must reject.
        def mutate(i):
            cand = i["candidate"]
            cand["gpu_memory_utilization"] = 0.99
            capacity = int((0.99 * 80_000_000_000
                            - 20_000_000_000) // 131072)
            cand["declared_kv_capacity_tokens"] = capacity
            cand["declared_num_gpu_blocks"] = capacity // 16
        self.assertVerdict("reject", mutate)

    def test_no_room_for_kv_cache_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            model_weights_bytes=70_000_000_000))

    def test_declared_capacity_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_kv_capacity_tokens=500000))

    def test_declared_block_count_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_num_gpu_blocks=30000))

    def test_watermark_past_ceiling_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            watermark_fraction=0.2))

    def test_admission_guarantee_shortfall_rejects(self):
        def mutate(i):
            i["thresholds"][
                "min_guaranteed_full_length_fraction"] = 0.5
        self.assertVerdict("reject", mutate)

    def test_overcommit_past_ceiling_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            p95_sequence_tokens=4096))

    def test_swap_space_too_small_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            preemption_mode="swap",
            swap_space_bytes=100_000_000))

    def test_swap_space_for_full_length_promotes(self):
        # One full length sequence needs 8192 * 131072 bytes.
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            preemption_mode="swap",
            swap_space_bytes=8192 * 131072))

    def test_unknown_preemption_mode_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            preemption_mode="drop"))

    def test_priority_without_aging_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            scheduling_policy="priority"))

    def test_priority_aging_past_ceiling_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            scheduling_policy="priority",
            priority_aging_seconds=3600))

    def test_priority_with_aging_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            scheduling_policy="priority",
            priority_aging_seconds=60))

    def test_unknown_policy_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            scheduling_policy="shortest_first"))

    def test_surface_without_support_rejects(self):
        def mutate(i):
            i["surfaces"][0]["supports_continuous_batching"] = False
        self.assertVerdict("reject", mutate)

    def test_surface_sequence_cap_rejects(self):
        def mutate(i):
            i["surfaces"][0]["max_num_seqs_supported"] = 128
        self.assertVerdict("reject", mutate)

    def test_surface_token_budget_cap_rejects(self):
        def mutate(i):
            i["surfaces"][0][
                "max_num_batched_tokens_supported"] = 4096
        self.assertVerdict("reject", mutate)

    def test_surface_block_size_rejects(self):
        def mutate(i):
            i["surfaces"][0]["supported_block_sizes"] = [8, 32]
        self.assertVerdict("reject", mutate)

    def test_surface_gpu_too_small_rejects(self):
        def mutate(i):
            i["surfaces"][0]["gpu_memory_bytes"] = 40_000_000_000
        self.assertVerdict("reject", mutate)

    def test_surface_already_running_candidate_rejects(self):
        def mutate(i):
            i["surfaces"][0]["resident_config_digests"] = [
                i["candidate"]["config_digest"]]
        self.assertVerdict("reject", mutate)

    def test_missing_surfaces_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            surfaces=None))

    def test_missing_required_surface_holds(self):
        def mutate(i):
            i["surfaces"] = i["surfaces"][:1]
        self.assertVerdict("hold", mutate)

    def test_peak_seqs_past_cap_rejects(self):
        def mutate(i):
            i["records"][0]["peak_running_seqs"] = 300
        self.assertVerdict("reject", mutate)

    def test_peak_batched_past_budget_rejects(self):
        def mutate(i):
            i["records"][0]["peak_batched_tokens"] = 9000
        self.assertVerdict("reject", mutate)

    def test_prompt_plus_output_record_past_context_rejects(self):
        def mutate(i):
            i["records"][0]["prompt_tokens"] = 8100
        self.assertVerdict("reject", mutate)

    def test_resident_past_usable_capacity_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["peak_kv_resident_tokens"] = 395000
            record["peak_kv_blocks"] = 24700
        self.assertVerdict("reject", mutate)

    def test_blocks_past_block_count_rejects(self):
        def mutate(i):
            i["records"][0]["peak_kv_blocks"] = 25000
        self.assertVerdict("reject", mutate)

    def test_blocks_cannot_hold_resident_tokens_rejects(self):
        def mutate(i):
            i["records"][0]["peak_kv_blocks"] = 1000
        self.assertVerdict("reject", mutate)

    def test_fragmentation_past_one_partial_block_rejects(self):
        def mutate(i):
            record = i["records"][0]
            packed = -(-record["peak_kv_resident_tokens"] // 16)
            record["peak_kv_blocks"] = (
                packed + record["peak_running_seqs"] + 500)
        self.assertVerdict("reject", mutate)

    def test_queue_wait_past_ttft_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_queue_wait_ms"] = 9999
        self.assertVerdict("reject", mutate)

    def test_ttft_past_latency_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["candidate_ttft_ms"] = (
                record["candidate_latency_ms"] + 100)
            record["candidate_queue_wait_ms"] = 10
        self.assertVerdict("reject", mutate)

    def test_declared_throughput_gain_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_throughput_gain_fraction=0.9))

    def test_no_throughput_gain_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_throughput_tokens_per_second"] = \
                    record["baseline_throughput_tokens_per_second"]
            i["candidate"][
                "declared_throughput_gain_fraction"] = 0.0
        self.assertVerdict("reject", mutate)

    def test_latency_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_latency_ms"] = round(
                    record["baseline_latency_ms"] * 1.2, 1)
        self.assertVerdict("reject", mutate)

    def test_slice_latency_starvation_rejects(self):
        # One slice slows past its ceiling while the overall
        # latency ratio stays inside the wider bound.
        def mutate(i):
            for record in i["records"]:
                if record["slice"] == "math":
                    record["candidate_latency_ms"] = round(
                        record["baseline_latency_ms"] * 1.15, 1)
                else:
                    record["candidate_latency_ms"] = round(
                        record["baseline_latency_ms"] * 0.7, 1)
        report = self.assertVerdict("reject", mutate)
        self.assertTrue(any(
            "slice_latency_ratio:math" in reason
            for reason in report["reasons"]))

    def test_ttft_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_ttft_ms"] = round(
                    record["baseline_ttft_ms"] * 1.2, 1)
                record["candidate_queue_wait_ms"] = 10
        self.assertVerdict("reject", mutate)

    def test_queue_wait_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_queue_wait_ms"] = round(
                    record["baseline_queue_wait_ms"] * 1.5, 1)
        self.assertVerdict("reject", mutate)

    def test_preemption_storm_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["preemptions"] = 3
        self.assertVerdict("reject", mutate)

    def test_quality_collapse_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_score"] = max(
                    0.0, record["baseline_score"] - 0.1)
        self.assertVerdict("reject", mutate)

    def test_slice_collapse_rejects(self):
        def mutate(i):
            for record in i["records"]:
                if record["slice"] == "math":
                    record["candidate_score"] = max(
                        0.0, record["baseline_score"] - 0.1)
        self.assertVerdict("reject", mutate)

    def test_output_blowup_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_output_tokens"] = int(
                    record["baseline_output_tokens"] * 1.5)
                record["prompt_tokens"] = 1024
        self.assertVerdict("reject", mutate)

    def test_error_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_success"] = False
        self.assertVerdict("reject", mutate)

    def test_p95_latency_budget_rejects(self):
        def mutate(i):
            i["thresholds"]["max_p95_latency_ms"] = 1000
        self.assertVerdict("reject", mutate)

    def test_p95_ttft_budget_rejects(self):
        def mutate(i):
            i["thresholds"]["max_p95_ttft_ms"] = 200
        self.assertVerdict("reject", mutate)

    def test_rollback_not_baseline_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_config_digest=digest("rollback")))

    def test_missing_rollback_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "rollback_config_digest"))

    def test_record_digest_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_digest"] = digest("record")
        self.assertVerdict("reject", mutate)

    def test_reject_reports_next_to_hold(self):
        def mutate(i):
            i["candidate"]["scheduling_policy"] = "priority"
            i["candidate"]["max_prefill_tokens_per_step"] = 8000
        self.assertVerdict("reject", mutate)

    def test_quality_straddle_holds(self):
        def mutate(i):
            for index, record in enumerate(i["records"]):
                delta = 0.05 if index % 2 == 0 else -0.07
                record["candidate_score"] = round(min(1.0, max(
                    0.0, record["baseline_score"] + delta)), 4)
        self.assertVerdict("hold", mutate)

    def test_thin_records_hold(self):
        self.assertVerdict("hold", lambda i: i.update(
            records=i["records"][:10]))

    def test_unpinned_records_hold(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_version"] = "0.9.0"
        self.assertVerdict("hold", mutate)

    def test_duplicate_case_holds(self):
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

    def test_unknown_candidate_field_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            surprise=True))

    def test_unknown_threshold_raises(self):
        with self.assertRaises(ValueError):
            SchedulerGateThresholds.from_dict({"surprise": 1})

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            SchedulerGateThresholds(max_overcommit_ratio=0)

    def test_empty_inputs_hold(self):
        report = evaluate_scheduler_promotion()
        self.assertEqual(report["verdict"], "hold")


if __name__ == "__main__":
    unittest.main()
