import copy
import hashlib
import math
import unittest

from fde_toolkit.routing_gate import (
    RoutingGateThresholds,
    evaluate_routing_promotion,
    format_routing_gate,
)
from fde_toolkit.synthetic import synthetic_routing_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def refresh_declared(inputs):
    """Reset declared routing numbers to the record values."""
    report = evaluate_routing_promotion(**inputs)
    summary = report["summary"]
    if "dropped_fraction" in summary:
        inputs["candidate"]["declared_dropped_fraction"] = \
            summary["dropped_fraction"]
        inputs["candidate"]["declared_load_imbalance_ratio"] = \
            summary["load_imbalance_ratio"]
        inputs["candidate"]["declared_normalized_entropy"] = \
            summary["normalized_entropy"]
        inputs["candidate"]["declared_dead_expert_fraction"] = \
            summary["dead_expert_fraction"]
    return inputs


def verdict(mutate=None, refresh=False):
    inputs = copy.deepcopy(synthetic_routing_gate_inputs())
    if mutate:
        mutate(inputs)
    if refresh:
        refresh_declared(inputs)
    return evaluate_routing_promotion(**inputs)


class RoutingGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None, refresh=False):
        report = verdict(mutate, refresh=refresh)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        summary = report["summary"]
        self.assertEqual(summary["records"], 60)
        self.assertEqual(summary["expert_capacity_at_reference"],
                         320)
        self.assertEqual(summary["attempted_assignments"], 491520)
        self.assertEqual(summary["dropped_fraction"], 0.0)
        self.assertLess(summary["load_imbalance_ratio"], 1.01)
        self.assertGreater(summary["normalized_entropy"], 0.999)
        self.assertEqual(summary["dead_expert_fraction"], 0.0)
        self.assertIn("routing gate: promote",
                      format_routing_gate(report))

    def test_model_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            model_digest=digest("other-model")))

    def test_expert_count_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            num_experts=64))

    def test_shared_expert_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            shared_experts=0))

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

    def test_top_k_selecting_every_expert_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            top_k=32))

    def test_top_k_past_expert_count_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            top_k=64))

    def test_unnormalized_weights_at_top_k_two_reject(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            normalize_router_weights=False))

    def test_sigmoid_scoring_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            scoring_function="sigmoid"))

    def test_unknown_scoring_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            scoring_function="magic"))

    def test_groups_not_dividing_experts_reject(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            expert_groups=6))

    def test_groups_per_token_past_groups_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            groups_per_token=9))

    def test_all_groups_per_token_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            groups_per_token=8))

    def test_no_balancing_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            balancing_method="none"))

    def test_aux_loss_valid_promotes(self):
        def mutate(i):
            i["candidate"].update(
                balancing_method="aux_loss",
                aux_loss_coefficient=0.01)
        self.assertVerdict("promote", mutate)

    def test_aux_loss_too_strong_rejects(self):
        def mutate(i):
            i["candidate"].update(
                balancing_method="aux_loss",
                aux_loss_coefficient=0.5)
        self.assertVerdict("reject", mutate)

    def test_bias_update_too_fast_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            bias_update_rate=0.05))

    def test_bias_update_at_ceiling_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            bias_update_rate=0.01))

    def test_capacity_factor_below_one_rejects(self):
        def mutate(i):
            i["candidate"].update(
                capacity_factor=0.9,
                declared_expert_capacity=math.ceil(
                    0.9 * 2 * 4096 / 32))
        self.assertVerdict("reject", mutate)

    def test_capacity_factor_just_above_one_promotes(self):
        def mutate(i):
            i["candidate"].update(
                capacity_factor=1.05,
                declared_expert_capacity=math.ceil(
                    1.05 * 2 * 4096 / 32))
        self.assertVerdict("promote", mutate)

    def test_capacity_factor_past_ceiling_rejects(self):
        def mutate(i):
            i["candidate"].update(
                capacity_factor=3.0,
                declared_expert_capacity=768)
        self.assertVerdict("reject", mutate)

    def test_declared_capacity_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_expert_capacity=256))

    def test_declared_total_parameters_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_total_expert_parameters=6_400_000_000))

    def test_declared_active_parameters_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_active_parameters_per_token=400_000_000))

    def test_declared_active_fraction_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_active_expert_fraction=0.0625))

    def test_declared_payload_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_dispatch_combine_bytes_per_token=16384))

    def test_missing_declared_capacity_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "declared_expert_capacity"))

    def test_surface_without_scoring_support_rejects(self):
        def mutate(i):
            i["surfaces"][0]["supported_scoring_functions"] = [
                "sigmoid"]
        self.assertVerdict("reject", mutate)

    def test_surface_top_k_limit_rejects(self):
        def mutate(i):
            i["surfaces"][1]["max_top_k_supported"] = 1
        self.assertVerdict("reject", mutate)

    def test_expert_parallel_degree_not_dividing_rejects(self):
        def mutate(i):
            i["surfaces"][0]["expert_parallel_degree"] = 6
        self.assertVerdict("reject", mutate)

    def test_expert_parallel_degree_32_promotes(self):
        def mutate(i):
            for surface in i["surfaces"]:
                surface["expert_parallel_degree"] = 32
        self.assertVerdict("promote", mutate)

    def test_surface_memory_exceeded_rejects(self):
        def mutate(i):
            i["surfaces"][0]["device_memory_bytes"] = \
                24_000_000_000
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

    def test_rollback_not_incumbent_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_config_digest=digest("somewhere-else")))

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

    def test_counts_wrong_length_reject(self):
        def mutate(i):
            i["records"][0]["expert_counts"] = \
                i["records"][0]["expert_counts"][:16]
        self.assertVerdict("reject", mutate)

    def test_unaccounted_assignments_reject(self):
        def mutate(i):
            i["records"][0]["expert_counts"][0] -= 100
        self.assertVerdict("reject", mutate)

    def test_expert_past_capacity_rejects(self):
        def mutate(i):
            counts = i["records"][0]["expert_counts"]
            moved = 400 - counts[0]
            counts[0] = 400
            counts[1] -= moved
        self.assertVerdict("reject", mutate)

    def test_dropped_without_full_expert_rejects(self):
        def mutate(i):
            counts = i["records"][0]["expert_counts"]
            counts[0] -= 10
            i["records"][0]["dropped_assignments"] = 10
        self.assertVerdict("reject", mutate, refresh=True)

    def test_high_dropped_fraction_rejects(self):
        def mutate(i):
            for record in i["records"]:
                counts = record["expert_counts"]
                # Fill expert 0 to capacity, drop the rest of
                # its would-be assignments.
                moved = 320 - counts[0]
                counts[0] = 320
                dropped = 0
                for expert in range(1, 32):
                    take = min(counts[expert] - 200, 40)
                    counts[expert] -= take
                    dropped += take
                record["dropped_assignments"] = dropped - moved
        self.assertVerdict("reject", mutate, refresh=True)

    def test_dead_experts_reject(self):
        def mutate(i):
            for record in i["records"]:
                counts = record["expert_counts"]
                freed = sum(counts[24:])
                for expert in range(24, 32):
                    counts[expert] = 0
                for expert in range(24):
                    counts[expert] += freed // 24
                counts[0] += freed - 24 * (freed // 24)
        self.assertVerdict("reject", mutate, refresh=True)

    def test_hot_expert_imbalance_rejects(self):
        def mutate(i):
            # A larger capacity factor lets one expert take
            # nearly twice its share in every batch.
            i["candidate"].update(
                capacity_factor=2.0,
                declared_expert_capacity=512)
            for record in i["records"]:
                counts = record["expert_counts"]
                moved = 500 - counts[0]
                counts[0] = 500
                per_expert = moved // 31
                for expert in range(1, 32):
                    counts[expert] -= per_expert
                counts[1] -= moved - 31 * per_expert
        self.assertVerdict("reject", mutate, refresh=True)

    def test_declared_dropped_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_dropped_fraction=0.005))

    def test_declared_within_tolerance_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            declared_load_imbalance_ratio=1.005))

    def test_missing_declared_entropy_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "declared_normalized_entropy"))

    def test_slice_quality_collapse_rejects(self):
        def mutate(i):
            for record in i["records"]:
                if record["slice"] == "math":
                    record["candidate_score"] = round(
                        record["baseline_score"] - 0.08, 6)
        self.assertVerdict("reject", mutate)

    def test_latency_ratio_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_latency_ms"] = round(
                    record["baseline_latency_ms"] * 1.20, 3)
        self.assertVerdict("reject", mutate)

    def test_output_token_ratio_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_output_tokens"] = 256
        self.assertVerdict("reject", mutate)

    def test_error_rate_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_success"] = False
        self.assertVerdict("reject", mutate)

    def test_score_out_of_range_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_score"] = 1.4
        self.assertVerdict("reject", mutate)

    def test_stale_measurement_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            measured_at="2026-11-01T09:00:00Z"))

    def test_min_records_threshold_holds(self):
        def mutate(i):
            i["thresholds"] = dict(i["thresholds"],
                                   min_records=100)
        self.assertVerdict("hold", mutate)

    def test_required_slice_missing_holds(self):
        def mutate(i):
            i["thresholds"] = dict(
                i["thresholds"],
                required_slices=["general", "code", "math",
                                 "legal"])
        self.assertVerdict("hold", mutate)

    def test_reject_reported_alongside_hold(self):
        def mutate(i):
            i["candidate"]["balancing_method"] = "none"
            i["candidate"].pop("declared_normalized_entropy")
        report = self.assertVerdict("reject", mutate)
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)

    def test_thresholds_from_dict_rejects_unknown(self):
        with self.assertRaises(ValueError):
            RoutingGateThresholds.from_dict({"nope": 1})

    def test_thresholds_validation(self):
        with self.assertRaises(ValueError):
            RoutingGateThresholds(min_capacity_factor=2.0,
                                  max_capacity_factor=1.0)
        with self.assertRaises(ValueError):
            RoutingGateThresholds(max_dropped_fraction=2.0)

    def test_empty_inputs_hold(self):
        report = evaluate_routing_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["records"], 0)


if __name__ == "__main__":
    unittest.main()
