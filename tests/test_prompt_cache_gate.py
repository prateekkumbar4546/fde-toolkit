import copy
import hashlib
import unittest

from fde_toolkit.prompt_cache_gate import (
    PromptCacheGateThresholds,
    evaluate_prompt_cache_promotion,
    format_prompt_cache_gate,
)
from fde_toolkit.synthetic import synthetic_prompt_cache_gate_inputs


def digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def verdict(mutate=None):
    inputs = copy.deepcopy(synthetic_prompt_cache_gate_inputs())
    if mutate:
        mutate(inputs)
    return evaluate_prompt_cache_promotion(**inputs)


class PromptCacheGateTests(unittest.TestCase):
    def assertVerdict(self, expected, mutate=None):
        report = verdict(mutate)
        self.assertEqual(report["verdict"], expected,
                         report["reasons"])
        return report

    def test_clean_candidate_promotes(self):
        report = self.assertVerdict("promote")
        self.assertEqual(report["summary"]["records"], 60)
        self.assertAlmostEqual(
            report["summary"]["aggregate_cache_hit_rate"],
            0.767424, places=6)
        self.assertAlmostEqual(
            report["summary"]["break_even_reads_per_write"],
            0.277778, places=6)
        self.assertIn("prompt cache gate: promote",
                      format_prompt_cache_gate(report))

    def test_model_digest_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            model_digest=digest("other-model")))

    def test_tokenizer_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["baseline"].update(
            tokenizer_digest=digest("other-tokenizer")))

    def test_same_prefix_digest_rejects(self):
        def mutate(i):
            i["candidate"]["prefix_digest"] = \
                i["baseline"]["prefix_digest"]
        self.assertVerdict("reject", mutate)

    def test_same_name_and_version_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            version="1.0.0"))

    def test_prefix_below_minimum_cacheable_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            prefix_tokens=512))

    def test_unaligned_tail_rejects(self):
        # 3400 tokens leaves a 72 token tail past 13 blocks.
        def mutate(i):
            i["candidate"]["prefix_tokens"] = 3400
            i["thresholds"]["max_unaligned_fraction"] = 0.01
        self.assertVerdict("reject", mutate)

    def test_small_unaligned_tail_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            prefix_tokens=3400))

    def test_ttl_past_ceiling_rejects(self):
        def mutate(i):
            i["candidate"]["ttl_seconds"] = 200000
            for surface in i["surfaces"]:
                surface["max_ttl_seconds"] = 300000
        self.assertVerdict("reject", mutate)

    def test_shared_cache_multi_tenant_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            cache_isolation="shared"))

    def test_shared_cache_single_tenant_promotes(self):
        self.assertVerdict("promote", lambda i: i["candidate"].update(
            cache_isolation="shared", multi_tenant=False))

    def test_unknown_isolation_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].update(
            cache_isolation="best_effort"))

    def test_missing_namespace_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "cache_namespace"))

    def test_cached_price_not_below_input_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            cached_input_price_per_1m=3.0))

    def test_reads_below_break_even_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            expected_reads_per_write=0.1))

    def test_write_price_below_input_needs_no_reads(self):
        def mutate(i):
            i["candidate"].update(cache_write_price_per_1m=2.0,
                                  expected_reads_per_write=0)
            for record in i["records"]:
                record["cache_write_tokens"] = 0
                record["candidate_input_cost_usd"] = round((
                    record["cached_tokens"] * 0.3
                    + record["uncached_input_tokens"] * 3.0)
                    / 1_000_000, 8)
        self.assertVerdict("promote", mutate)

    def test_surface_without_support_rejects(self):
        def mutate(i):
            i["surfaces"][0]["supports_prompt_caching"] = False
        self.assertVerdict("reject", mutate)

    def test_surface_prefix_too_long_rejects(self):
        def mutate(i):
            i["surfaces"][0]["max_prefix_tokens"] = 2048
        self.assertVerdict("reject", mutate)

    def test_surface_ttl_too_short_rejects(self):
        def mutate(i):
            i["surfaces"][0]["max_ttl_seconds"] = 1800
        self.assertVerdict("reject", mutate)

    def test_surface_capacity_rejects(self):
        def mutate(i):
            i["surfaces"][0]["cache_capacity_tokens"] = 52000
        self.assertVerdict("reject", mutate)

    def test_surface_already_holding_candidate_rejects(self):
        def mutate(i):
            i["surfaces"][0]["resident_prefix_digests"] = [
                i["candidate"]["prefix_digest"]]
        self.assertVerdict("reject", mutate)

    def test_missing_surfaces_holds(self):
        self.assertVerdict("hold", lambda i: i.update(surfaces=None))

    def test_required_surface_missing_holds(self):
        def mutate(i):
            i["thresholds"]["required_surfaces"] = ["missing-api"]
        self.assertVerdict("hold", mutate)

    def test_cached_plus_uncached_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["uncached_input_tokens"] += 10
        self.assertVerdict("reject", mutate)

    def test_write_past_uncached_rejects(self):
        def mutate(i):
            record = i["records"][1]
            record["cache_write_tokens"] = \
                record["uncached_input_tokens"] + 1
        self.assertVerdict("reject", mutate)

    def test_cached_past_block_aligned_prefix_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["cacheable_prefix_tokens"] = 3200
            record["cached_tokens"] = 3200
            record["uncached_input_tokens"] = \
                record["prompt_tokens"] - 3200
        self.assertVerdict("reject", mutate)

    def test_cached_below_minimum_prefix_rejects(self):
        def mutate(i):
            record = i["records"][0]
            record["cacheable_prefix_tokens"] = 512
            record["cached_tokens"] = 512
            record["uncached_input_tokens"] = \
                record["prompt_tokens"] - 512
        self.assertVerdict("reject", mutate)

    def test_other_namespace_read_rejects(self):
        def mutate(i):
            i["records"][0]["cache_namespace"] = "other-tenant"
        self.assertVerdict("reject", mutate)

    def test_expired_entry_read_rejects(self):
        def mutate(i):
            i["records"][0]["prefix_age_seconds"] = 7200
        self.assertVerdict("reject", mutate)

    def test_missing_entry_age_holds(self):
        def mutate(i):
            i["records"][0].pop("prefix_age_seconds")
        self.assertVerdict("hold", mutate)

    def test_record_prefix_digest_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["prefix_digest"] = digest("other")
        self.assertVerdict("reject", mutate)

    def test_declared_cost_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_input_cost_usd"] *= 0.5
        self.assertVerdict("reject", mutate)

    def test_declared_hit_rate_mismatch_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            declared_cache_hit_rate=0.95))

    def test_low_hit_rate_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["cached_tokens"] = 256
                record["uncached_input_tokens"] = \
                    record["prompt_tokens"] - 256
                record["cache_write_tokens"] = 0
                record["candidate_input_cost_usd"] = round((
                    256 * 0.3
                    + record["uncached_input_tokens"] * 3.0)
                    / 1_000_000, 8)
            i["candidate"]["declared_cache_hit_rate"] = 0.06
        self.assertVerdict("reject", mutate)

    def test_no_cost_savings_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["baseline_input_cost_usd"] = \
                    record["candidate_input_cost_usd"]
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

    def test_no_speedup_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_latency_ms"] = \
                    record["baseline_latency_ms"] * 1.05
        self.assertVerdict("reject", mutate)

    def test_output_length_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_output_tokens"] = int(
                    record["baseline_output_tokens"] * 1.5)
        self.assertVerdict("reject", mutate)

    def test_error_rate_regression_rejects(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_success"] = False
        self.assertVerdict("reject", mutate)

    def test_rollback_not_incumbent_rejects(self):
        self.assertVerdict("reject", lambda i: i["candidate"].update(
            rollback_prefix_digest=digest("other-prefix")))

    def test_missing_rollback_holds(self):
        self.assertVerdict("hold", lambda i: i["candidate"].pop(
            "rollback_prefix_digest"))

    def test_record_digest_mismatch_rejects(self):
        def mutate(i):
            i["records"][0]["candidate_digest"] = digest("other")
        self.assertVerdict("reject", mutate)

    def test_unpinned_records_hold(self):
        def mutate(i):
            for record in i["records"]:
                record["candidate_version"] = "0.9.0"
        self.assertVerdict("hold", mutate)

    def test_duplicate_case_ids_hold(self):
        def mutate(i):
            i["records"][1]["case_id"] = i["records"][0]["case_id"]
        self.assertVerdict("hold", mutate)

    def test_too_few_records_holds(self):
        def mutate(i):
            i["records"] = i["records"][:10]
        self.assertVerdict("hold", mutate)

    def test_required_slice_missing_holds(self):
        def mutate(i):
            i["thresholds"]["required_slices"] = ["legal"]
        self.assertVerdict("hold", mutate)

    def test_stale_measurement_holds(self):
        self.assertVerdict("hold", lambda i: i.update(
            evaluated_at="2027-03-01T09:00:00Z"))

    def test_reject_reports_next_to_hold(self):
        def mutate(i):
            i["candidate"]["cache_isolation"] = "shared"
            i["candidate"].pop("cache_namespace")
        report = self.assertVerdict("reject", mutate)
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)

    def test_thresholds_from_dict_rejects_unknown(self):
        with self.assertRaises(ValueError):
            PromptCacheGateThresholds.from_dict({"nope": 1})

    def test_thresholds_object_accepted(self):
        inputs = synthetic_prompt_cache_gate_inputs()
        inputs["thresholds"] = PromptCacheGateThresholds(
            required_environment="production",
            required_slices=["general", "code", "math"],
            required_surfaces=["support-api", "support-worker"],
            max_p95_latency_ms=1500)
        report = evaluate_prompt_cache_promotion(**inputs)
        self.assertEqual(report["verdict"], "promote",
                         report["reasons"])


if __name__ == "__main__":
    unittest.main()
