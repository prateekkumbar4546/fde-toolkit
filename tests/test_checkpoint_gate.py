"""Tests for the checkpoint promotion gate."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    CheckpointGateThresholds,
    evaluate_checkpoint_promotion,
    format_checkpoint_gate,
)
from fde_toolkit.cli import main
from fde_toolkit.synthetic import synthetic_checkpoint_gate_inputs


def inputs():
    return copy.deepcopy(synthetic_checkpoint_gate_inputs())


def check(report, name):
    return next(c for c in report["checks"] if c["name"] == name)


class CheckpointGateTests(unittest.TestCase):
    def evaluate(self, data):
        return evaluate_checkpoint_promotion(**data)

    def test_clean_checkpoint_promotes(self):
        report = self.evaluate(inputs())
        self.assertEqual(report["verdict"], "promote")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["summary"]["contaminated_eval_records"], 0)
        self.assertGreater(report["summary"]["mean_score_change"], 0)
        self.assertEqual(
            set(report["summary"]["slices"]),
            {"billing", "account", "howto"})

    def test_overall_regression_rejects(self):
        data = inputs()
        for row in data["scores"]:
            row["candidate_score"] = round(
                row["baseline_score"] - 0.06, 4)
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "overall_regression")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_slice_collapse_rejects_despite_headline_gain(self):
        # Forgetting: billing collapses while the other slices gain
        # enough to keep the headline positive.
        data = inputs()
        for row in data["scores"]:
            delta = -0.12 if row["slice"] == "billing" else 0.09
            row["candidate_score"] = round(min(
                0.99, max(0.05, row["baseline_score"] + delta)), 4)
        report = self.evaluate(data)
        self.assertGreater(report["summary"]["mean_score_change"], 0)
        self.assertEqual(
            check(report, "slice_regression:billing")["status"], "fail")
        self.assertEqual(report["summary"]["worst_slice"]["slice"],
                         "billing")
        self.assertEqual(report["verdict"], "reject")

    def test_interval_straddling_margin_holds(self):
        # Mean change sits on the allowed regression with wide
        # spread: a point estimate comparison would flip a coin.
        data = inputs()
        data["scores"] = data["scores"][:100]
        data["eval_records"] = data["eval_records"][:100]
        for index, row in enumerate(data["scores"]):
            row["baseline_score"] = 0.80
            row["candidate_score"] = 0.99 if index % 2 == 0 else 0.59
        data["thresholds"] = {}
        report = self.evaluate(data)
        overall = check(report, "overall_regression")
        self.assertEqual(overall["status"], "hold")
        self.assertLess(overall["ci_low"], -0.01)
        self.assertGreater(overall["ci_high"], -0.01)
        self.assertEqual(report["verdict"], "hold")

    def test_exact_contamination_rejects_despite_case_and_punctuation(self):
        data = inputs()
        leaked = data["eval_records"][0]["text"]
        data["train_records"][0]["text"] = leaked.upper() + "!!!"
        report = self.evaluate(data)
        self.assertEqual(check(report, "contamination")["status"], "fail")
        self.assertEqual(report["summary"]["contaminated_eval_records"], 1)
        self.assertEqual(report["examples"][0]["kind"], "exact_text")
        self.assertEqual(report["verdict"], "reject")

    def test_eval_case_embedded_in_longer_training_record_rejects(self):
        # Containment, not Jaccard: the eval text is a small part of
        # a long training document and must still count as leaked.
        data = inputs()
        leaked = data["eval_records"][1]["text"]
        filler = " ".join(f"filler{index}" for index in range(120))
        data["train_records"][1]["text"] = f"{filler} {leaked} {filler}"
        report = self.evaluate(data)
        self.assertEqual(check(report, "contamination")["status"], "fail")
        self.assertEqual(
            report["examples"][0]["kind"], "near_duplicate")
        self.assertEqual(report["verdict"], "reject")

    def test_lightly_edited_copy_rejects(self):
        data = inputs()
        words = data["eval_records"][2]["text"].split()
        words[5] = "changedword"
        data["train_records"][2]["text"] = " ".join(words)
        report = self.evaluate(data)
        self.assertEqual(check(report, "contamination")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_paraphrase_is_not_flagged_documented_limit(self):
        # Lexical comparison cannot see a paraphrase. The test pins
        # the limit so the docs stay honest about it.
        data = inputs()
        data["train_records"][0]["text"] = (
            "A rewritten version covering the same billing question "
            "with entirely different wording and structure throughout "
            "the whole passage from start to finish here.")
        report = self.evaluate(data)
        self.assertEqual(
            report["summary"]["contaminated_eval_records"], 0)
        self.assertEqual(report["verdict"], "promote")

    def test_shared_record_id_rejects(self):
        data = inputs()
        data["train_records"][0]["id"] = data["eval_records"][0]["id"]
        report = self.evaluate(data)
        self.assertEqual(check(report, "contamination")["status"], "fail")
        self.assertEqual(
            report["examples"][0]["kind"], "shared_record_id")
        self.assertEqual(report["verdict"], "reject")

    def test_group_leakage_rejects_without_text_match(self):
        # One source document split across train and eval: no record
        # text matches, the shared group id is the only signal.
        data = inputs()
        data["train_records"][0]["group_id"] = \
            data["eval_records"][0]["group_id"]
        report = self.evaluate(data)
        self.assertEqual(
            report["summary"]["contaminated_eval_records"], 0)
        self.assertEqual(check(report, "group_leakage")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_group_ids_on_one_side_only_hold(self):
        data = inputs()
        for row in data["train_records"]:
            del row["group_id"]
        report = self.evaluate(data)
        self.assertEqual(check(report, "group_leakage")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_no_group_ids_anywhere_reports_not_checked(self):
        data = inputs()
        for row in data["train_records"] + data["eval_records"]:
            del row["group_id"]
        report = self.evaluate(data)
        group = check(report, "group_leakage")
        self.assertEqual(group["status"], "pass")
        self.assertIn("did not run", group["reason"])
        self.assertEqual(report["verdict"], "promote")

    def test_tokenizer_mismatch_rejects(self):
        data = inputs()
        data["candidate"]["tokenizer_digest"] = hashlib.sha256(
            b"other-tokenizer").hexdigest()
        report = self.evaluate(data)
        self.assertEqual(check(report, "lineage")["status"], "fail")
        self.assertIn("tokenizer", check(report, "lineage")["reason"])
        self.assertEqual(report["verdict"], "reject")

    def test_parent_mismatch_rejects(self):
        data = inputs()
        data["candidate"]["parent_checkpoint_id"] = "some-other-parent"
        report = self.evaluate(data)
        self.assertEqual(check(report, "lineage")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_candidate_renamed_baseline_rejects(self):
        data = inputs()
        data["candidate"]["checkpoint_id"] = \
            data["baseline"]["checkpoint_id"]
        report = self.evaluate(data)
        self.assertEqual(check(report, "lineage")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_training_digest_equal_to_eval_digest_rejects(self):
        data = inputs()
        data["candidate"]["dataset_digest"] = \
            data["candidate"]["eval_dataset_digest"]
        report = self.evaluate(data)
        self.assertEqual(check(report, "lineage")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_missing_lineage_holds(self):
        data = inputs()
        del data["candidate"]["training_run_id"]
        data["candidate"]["dataset_digest"] = "not-a-digest"
        report = self.evaluate(data)
        lineage = check(report, "lineage")
        self.assertEqual(lineage["status"], "hold")
        self.assertIn("training_run_id", lineage["reason"])
        self.assertEqual(report["verdict"], "hold")

    def test_contamination_rejects_even_with_missing_lineage(self):
        # A leaked eval case is definitive on its own; the missing
        # lineage is still named in the reasons.
        data = inputs()
        data["train_records"][0]["text"] = data["eval_records"][0]["text"]
        del data["candidate"]["training_run_id"]
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "reject")
        self.assertTrue(any("training_run_id" in reason
                            for reason in report["reasons"]))

    def test_missing_train_records_hold(self):
        data = inputs()
        data["train_records"] = []
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "contamination")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_partial_text_coverage_holds(self):
        data = inputs()
        for row in data["train_records"][100:]:
            del row["text"]
        report = self.evaluate(data)
        contamination = check(report, "contamination")
        self.assertEqual(contamination["status"], "hold")
        self.assertAlmostEqual(contamination["coverage"], 0.5)
        self.assertEqual(report["verdict"], "hold")

    def test_hash_only_records_need_explicit_waiver(self):
        data = inputs()
        for row in data["train_records"] + data["eval_records"]:
            row["text_hash"] = hashlib.sha256(
                row.pop("text").encode("utf-8")).hexdigest()
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "contamination")["status"], "hold")
        data["thresholds"] = {
            **data["thresholds"], "require_near_duplicate_check": False}
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")
        # A shared hash still rejects under the waiver.
        data["train_records"][0]["text_hash"] = \
            data["eval_records"][0]["text_hash"]
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["examples"][0]["kind"], "exact_hash")

    def test_manifest_count_mismatch_holds(self):
        data = inputs()
        data["candidate"]["train_record_count"] = 2000
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "manifest_agreement")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_scored_set_differs_from_checked_set_holds(self):
        data = inputs()
        for row in data["scores"]:
            row["case_id"] = "other-" + row["case_id"]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "manifest_agreement")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_duplicate_case_ids_hold(self):
        data = inputs()
        data["scores"].append(dict(data["scores"][0]))
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "eval_integrity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_duplicate_eval_text_holds(self):
        data = inputs()
        data["eval_records"][1]["text"] = data["eval_records"][0]["text"]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "eval_integrity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_baseline_loaded_twice_holds(self):
        # Every difference exactly zero on non-binary scores.
        data = inputs()
        for row in data["scores"]:
            row["candidate_score"] = row["baseline_score"]
        report = self.evaluate(data)
        integrity = check(report, "eval_integrity")
        self.assertEqual(integrity["status"], "hold")
        self.assertIn("baseline twice", integrity["reason"])
        self.assertEqual(report["verdict"], "hold")

    def test_binary_scores_with_zero_differences_pass_integrity(self):
        data = inputs()
        for row in data["scores"]:
            row["baseline_score"] = 1.0
            row["candidate_score"] = 1.0
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "eval_integrity")["status"], "pass")
        self.assertEqual(report["verdict"], "promote")

    def test_undersized_eval_holds(self):
        data = inputs()
        data["scores"] = data["scores"][:40]
        data["eval_records"] = data["eval_records"][:40]
        report = self.evaluate(data)
        self.assertEqual(check(report, "sample_size")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_missing_required_slice_holds(self):
        data = inputs()
        data["thresholds"] = {
            **data["thresholds"],
            "required_slices": ["billing", "retention"]}
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "required_slice:retention")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_small_unrequired_slice_is_reported_not_judged(self):
        data = inputs()
        for row in data["scores"][:5]:
            row["slice"] = "tiny"
            row["candidate_score"] = 0.10
        report = self.evaluate(data)
        self.assertFalse(report["summary"]["slices"]["tiny"]["judged"])
        names = [c["name"] for c in report["checks"]]
        self.assertNotIn("slice_regression:tiny", names)
        self.assertEqual(report["summary"]["worst_slice"]["slice"],
                         "tiny")

    def test_candidate_score_floor_rejects(self):
        data = inputs()
        for row in data["scores"]:
            row["baseline_score"] = 0.50
            row["candidate_score"] = 0.52
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "candidate_score_floor")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_separate_score_lists_join_on_case_id(self):
        data = inputs()
        scores = data.pop("scores")
        data["baseline_scores"] = [
            {"case_id": row["case_id"], "slice": row["slice"],
             "score": row["baseline_score"]} for row in scores]
        data["candidate_scores"] = [
            {"case_id": row["case_id"], "slice": row["slice"],
             "score": row["candidate_score"]} for row in scores]
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "promote")

    def test_unmatched_score_ids_hold(self):
        data = inputs()
        scores = data.pop("scores")
        data["baseline_scores"] = [
            {"case_id": row["case_id"], "score": row["baseline_score"]}
            for row in scores]
        data["candidate_scores"] = [
            {"case_id": row["case_id"], "score": row["candidate_score"]}
            for row in scores[:-30]]
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "eval_integrity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_out_of_range_score_is_malformed_and_holds(self):
        data = inputs()
        data["scores"][0]["candidate_score"] = 1.4
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "eval_integrity")["status"], "hold")
        self.assertEqual(report["verdict"], "hold")

    def test_pair_cap_holds_instead_of_passing_incomplete_search(self):
        data = inputs()
        data["thresholds"] = {
            **data["thresholds"], "max_pairs_examined": 10}
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "contamination")["status"], "hold")
        self.assertTrue(
            report["summary"]["near_duplicate_search_incomplete"])
        self.assertEqual(report["verdict"], "hold")

    def test_short_eval_record_inside_training_text_rejects(self):
        data = inputs()
        data["eval_records"][0]["text"] = "reset the billing password"
        data["train_records"][0]["text"] = (
            "long guidance explaining how to reset the billing "
            "password for every account type in detail")
        report = self.evaluate(data)
        self.assertEqual(check(report, "contamination")["status"], "fail")
        self.assertEqual(report["verdict"], "reject")

    def test_prompt_completion_fields_are_compared(self):
        data = inputs()
        text = data["eval_records"][0].pop("text")
        data["eval_records"][0]["prompt"] = text
        data["train_records"][0].pop("text")
        data["train_records"][0]["prompt"] = text
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "reject")

    def test_shared_template_alone_is_not_contamination(self):
        # Templated records sharing boilerplate wording but with
        # different reference codes are different cases. Boilerplate
        # shingles are excluded from containment, so the clean
        # synthetic set promotes with similarity well under the
        # near duplicate threshold.
        report = self.evaluate(inputs())
        self.assertGreater(report["summary"]["boilerplate_shingles"], 0)
        self.assertLess(
            report["summary"]["max_near_duplicate_similarity"], 0.8)
        self.assertEqual(report["verdict"], "promote")

    def test_exact_copy_of_templated_record_still_rejects(self):
        # Boilerplate exclusion never weakens the exact check.
        data = inputs()
        data["train_records"][3]["text"] = data["eval_records"][3]["text"]
        report = self.evaluate(data)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["examples"][0]["kind"], "exact_text")

    def test_contamination_cap_can_be_configured(self):
        data = inputs()
        data["train_records"][0]["text"] = data["eval_records"][0]["text"]
        data["thresholds"] = {
            **data["thresholds"], "max_contamination_rate": 0.01}
        report = self.evaluate(data)
        self.assertEqual(
            check(report, "contamination")["status"], "pass")
        self.assertEqual(report["verdict"], "promote")

    def test_empty_inputs_hold(self):
        report = evaluate_checkpoint_promotion()
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["n_eval_cases"], 0)

    def test_thresholds_validation(self):
        with self.assertRaises(ValueError):
            CheckpointGateThresholds(max_overall_regression=1.5)
        with self.assertRaises(ValueError):
            CheckpointGateThresholds(near_duplicate_threshold=0)
        with self.assertRaises(ValueError):
            CheckpointGateThresholds(shingle_size=1)
        with self.assertRaises(ValueError):
            CheckpointGateThresholds(required_slices="billing")
        with self.assertRaises(ValueError):
            CheckpointGateThresholds.from_dict({"unknown_margin": 1})
        limits = CheckpointGateThresholds.from_dict(
            {"required_slices": ["billing"]})
        self.assertEqual(limits.required_slices, ("billing",))
        self.assertEqual(limits.to_dict()["required_slices"], ["billing"])

    def test_format_names_verdict_and_checks(self):
        text = format_checkpoint_gate(self.evaluate(inputs()))
        self.assertIn("promote", text)
        self.assertIn("contamination", text)
        self.assertIn("slice_regression:billing", text)

    def test_cli_exit_codes(self):
        clean = inputs()
        leaked = inputs()
        leaked["train_records"][0]["text"] = \
            leaked["eval_records"][0]["text"]
        undersized = inputs()
        undersized["scores"] = undersized["scores"][:10]
        undersized["eval_records"] = undersized["eval_records"][:10]
        for data, expected in ((clean, 0), (undersized, 2), (leaked, 3)):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(
                    main(["checkpoint-gate", str(path)]), expected)

    def test_cli_rejects_unknown_config_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"scores": [], "bogus": 1}),
                            encoding="utf-8")
            self.assertEqual(main(["checkpoint-gate", str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
