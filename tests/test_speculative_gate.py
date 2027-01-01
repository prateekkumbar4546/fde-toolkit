import copy
import hashlib
import unittest

from fde_toolkit.speculative_gate import (
    SpeculativeGateThresholds,
    evaluate_speculative_promotion,
    format_speculative_gate,
)
from fde_toolkit.synthetic import synthetic_speculative_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def verdict(mutate=None):
    inputs = copy.deepcopy(synthetic_speculative_gate_inputs())
    if mutate:
        mutate(inputs)
    return evaluate_speculative_promotion(**inputs)


class SpeculativeGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None):
        report = verdict(mutate)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        self.assertEqual(report["summary"]["records"], 60)
        self.assertEqual(
            report["summary"]["draft_parameter_fraction"], 0.125)
        self.assertAlmostEqual(
            report["summary"]["aggregate_acceptance_rate"],
            0.381353, places=6)
        self.assertIn("speculative gate: promote",
                      format_speculative_gate(report))

    def test_target_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            target_model_digest=digest("other-target")))

    def test_tokenizer_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            tokenizer_digest=digest("other-tokenizer")))

    def test_same_draft_digest_rejects(self):
        def mutate(i):
            i["candidate"]["draft_digest"] = \
                i["baseline"]["draft_digest"]
        self.assertVerdict("reject", mutate)

    def test_same_name_and_version_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            version="1.0.0"))

    def test_trained_for_other_target_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            trained_for_target_digest=digest("other-target")))

    def test_missing_trained_for_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "trained_for_target_digest"))

    def test_vocabulary_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            draft_vocab_size=32000))

    def test_short_draft_context_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            draft_context_tokens=32768))

    def test_required_context_can_narrow_the_claim(self):
        def mutate(i):
            i["candidate"]["draft_context_tokens"] = 32768
            i["thresholds"]["required_context_tokens"] = 32768
        self.assertVerdict("promote", mutate)

    def test_draft_too_large_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            draft_parameter_count=4_000_000_000))

    def test_draft_length_ceiling_rejects(self):
        def mutate(i):
            i["candidate"]["num_speculative_tokens"] = 32
            for surface in i["surfaces"]:
                surface["max_speculative_tokens"] = 64
        self.assertVerdict("reject", mutate)

    def test_unverified_pairing_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            verification_mode="unverified"))

    def test_greedy_match_under_sampling_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            verification_mode="greedy_match"))

    def test_greedy_match_under_greedy_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            sampling_mode="greedy",
            verification_mode="greedy_match"))

    def test_unknown_verification_mode_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            verification_mode="majority_vote"))

    def test_missing_verification_mode_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "verification_mode"))

    def test_memory_over_budget_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            device_memory_budget_bytes=24_000_000_000))

    def test_memory_headroom_floor_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            device_memory_budget_bytes=26_500_000_000))

    def test_surface_without_support_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][0].update(
            supports_speculative_decoding=False))

    def test_surface_support_undeclared_holds(self):
        self.assertVerdict("hold", lambda i: i["surfaces"][0].pop(
            "supports_speculative_decoding"))

    def test_surface_draft_length_limit_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][0].update(
            max_speculative_tokens=4))

    def test_surface_target_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][1].update(
            target_model_digest=digest("other-target")))

    def test_surface_memory_budget_rejects(self):
        self.assertVerdict("reject", lambda i: i["surfaces"][0].update(
            memory_budget_bytes=25_500_000_000))

    def test_candidate_already_resident_rejects(self):
        def mutate(i):
            i["surfaces"][0]["resident_draft_digests"].append(
                i["candidate"]["draft_digest"])
        self.assertVerdict("reject", mutate)

    def test_missing_surfaces_holds(self):
        self.assertVerdict("hold", lambda i: i.update(surfaces=[]))

    def test_missing_required_surface_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            surfaces=i["surfaces"][:1]))

    def test_accepted_above_proposed_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["accepted_tokens"] = \
                record["proposed_tokens"] + 1
        self.assertVerdict("reject", mutate)

    def test_proposed_above_draft_length_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["proposed_tokens"] = \
                5 * record["verification_steps"] + 10
        self.assertVerdict("reject", mutate)

    def test_output_above_accepted_plus_steps_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["candidate_output_tokens"] = \
                record["accepted_tokens"] \
                + record["verification_steps"] + 5
            record["baseline_output_tokens"] = \
                record["candidate_output_tokens"]
        self.assertVerdict("reject", mutate)

    def test_steps_above_output_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["verification_steps"] = \
                record["candidate_output_tokens"] + 1
            record["proposed_tokens"] = \
                5 * record["verification_steps"]
        self.assertVerdict("reject", mutate)

    def test_declared_acceptance_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_acceptance_rate=0.80))

    def test_low_acceptance_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["accepted_tokens"] = round(
                    record["proposed_tokens"] * 0.10)
                record["candidate_output_tokens"] = \
                    record["accepted_tokens"] \
                    + record["verification_steps"]
                record["baseline_output_tokens"] = \
                    record["candidate_output_tokens"]
            i["candidate"]["declared_acceptance_rate"] = 0.10
        self.assertVerdict("reject", mutate)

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

    def test_no_speedup_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_latency_ms"] = round(
                    record["baseline_latency_ms"] * 1.05, 1)
        self.assertVerdict("reject", mutate)

    def test_output_length_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["baseline_output_tokens"] = max(
                    1, record["candidate_output_tokens"] // 2)
        self.assertVerdict("reject", mutate)

    def test_error_rate_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_success"] = False
        self.assertVerdict("reject", mutate)

    def test_record_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["records"][0].update(
            candidate_digest=digest("other-draft")))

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
            "rollback_draft_digest"))

    def test_wrong_rollback_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_draft_digest=digest("other-draft")))

    def test_reject_reports_next_to_holds(self):
        def mutate(i):
            i["candidate"]["verification_mode"] = "unverified"
            i["candidate"].pop("trained_for_target_digest")
        report = self.assertVerdict("reject", mutate)
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)

    def test_unknown_field_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            draft_length=5))

    def test_thresholds_round_trip_and_validation(self):
        limits = SpeculativeGateThresholds.from_dict(
            {"required_slices": ["general"]})
        self.assertEqual(limits.to_dict()["required_slices"],
                         ["general"])
        with self.assertRaises(ValueError):
            SpeculativeGateThresholds.from_dict({"nope": 1})
        with self.assertRaises(ValueError):
            SpeculativeGateThresholds(
                max_draft_parameter_fraction=0)


if __name__ == "__main__":
    unittest.main()
