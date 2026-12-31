import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    RollbackGateThresholds,
    evaluate_rollback_readiness,
    format_rollback_readiness,
)
from fde_toolkit.cli import main, run_demo
from fde_toolkit.synthetic import synthetic_rollback_gate_inputs


def base_inputs():
    return copy.deepcopy(synthetic_rollback_gate_inputs())


def verdict(inputs):
    return evaluate_rollback_readiness(**inputs)["verdict"]


class RollbackGateVerdictTests(unittest.TestCase):
    def test_synthetic_ledger_ready(self):
        report = evaluate_rollback_readiness(**base_inputs())
        self.assertEqual(report["verdict"], "ready")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["summary"]["n_pinned_rehearsals"], 6)
        self.assertEqual(
            report["summary"]["slowest_success_seconds"], 640.0)
        self.assertAlmostEqual(
            report["summary"]["success_rate_ci_low"], 0.610, places=3)

    def test_no_inputs_holds(self):
        report = evaluate_rollback_readiness()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])

    def test_deleted_target_not_ready(self):
        inputs = base_inputs()
        inputs["rollback_target"]["artifact_available"] = False
        self.assertEqual(verdict(inputs), "not_ready")

    def test_undeclared_availability_holds(self):
        inputs = base_inputs()
        del inputs["rollback_target"]["artifact_available"]
        self.assertEqual(verdict(inputs), "hold")

    def test_target_is_candidate_not_ready(self):
        inputs = base_inputs()
        inputs["rollback_target"] = {
            **inputs["candidate"], "artifact_available": True}
        self.assertEqual(verdict(inputs), "not_ready")

    def test_target_skips_incumbent_not_ready_by_default(self):
        inputs = base_inputs()
        inputs["rollback_target"]["version"] = "1.3.0"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_target_skips_incumbent_when_relaxed(self):
        inputs = base_inputs()
        inputs["rollback_target"]["version"] = "1.3.0"
        inputs["rollback_target"]["digest"] = "synthetic-older"
        for row in inputs["rehearsals"]:
            row["to_version"] = "1.3.0"
        inputs["thresholds"]["require_target_is_incumbent"] = False
        self.assertEqual(verdict(inputs), "ready")

    def test_target_digest_disagreement_not_ready(self):
        inputs = base_inputs()
        inputs["rollback_target"]["digest"] = "synthetic-other"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_kind_disagreement_not_ready(self):
        inputs = base_inputs()
        inputs["rollback_target"]["kind"] = "prompt"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_in_place_mutation_not_ready(self):
        inputs = base_inputs()
        inputs["candidate"]["version"] = "1.4.0"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_downgrade_candidate_not_ready(self):
        inputs = base_inputs()
        inputs["candidate"]["version"] = "1.3.0"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_digest_holds(self):
        inputs = base_inputs()
        del inputs["candidate"]["digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_digest_allowed_when_not_required(self):
        inputs = base_inputs()
        for key in ("candidate", "incumbent", "rollback_target"):
            del inputs[key]["digest"]
        inputs["thresholds"]["require_digests"] = False
        self.assertEqual(verdict(inputs), "ready")

    def test_unknown_identity_field_holds(self):
        inputs = base_inputs()
        inputs["candidate"]["owner"] = "team-a"
        self.assertEqual(verdict(inputs), "hold")

    def test_unorderable_versions_hold(self):
        inputs = base_inputs()
        inputs["candidate"]["version"] = "release-candidate"
        for row in inputs["rehearsals"]:
            row["from_version"] = "release-candidate"
        self.assertEqual(verdict(inputs), "hold")


class RollbackGateStateChangeTests(unittest.TestCase):
    def test_omitted_state_changes_hold(self):
        inputs = base_inputs()
        inputs["state_changes"] = None
        self.assertEqual(verdict(inputs), "hold")

    def test_empty_state_changes_ready(self):
        inputs = base_inputs()
        inputs["state_changes"] = []
        inputs["thresholds"]["required_state_changes"] = []
        self.assertEqual(verdict(inputs), "ready")

    def test_irreversible_uncompensated_not_ready(self):
        inputs = base_inputs()
        inputs["state_changes"][2]["compensation_verified"] = False
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        self.assertEqual(
            report["summary"]["irreversible_uncompensated"], 1)

    def test_compensating_unverified_holds(self):
        inputs = base_inputs()
        inputs["state_changes"][1]["compensation_verified"] = False
        self.assertEqual(verdict(inputs), "hold")

    def test_unknown_reversibility_holds(self):
        inputs = base_inputs()
        inputs["state_changes"][0]["reversibility"] = "probably"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_required_state_change_holds(self):
        inputs = base_inputs()
        inputs["state_changes"] = inputs["state_changes"][:2]
        self.assertEqual(verdict(inputs), "hold")

    def test_duplicate_state_change_holds(self):
        inputs = base_inputs()
        inputs["state_changes"].append(
            dict(inputs["state_changes"][0]))
        self.assertEqual(verdict(inputs), "hold")


class RollbackGateRehearsalTests(unittest.TestCase):
    def test_empty_ledger_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"] = []
        self.assertEqual(verdict(inputs), "hold")

    def test_unpinned_ledger_holds(self):
        inputs = base_inputs()
        for row in inputs["rehearsals"]:
            row["from_version"] = "1.9.0"
            row["to_version"] = "1.3.0"
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["summary"]["n_pinned_rehearsals"], 0)

    def test_unpinned_rehearsals_ignored_beside_pinned(self):
        inputs = base_inputs()
        extra = copy.deepcopy(inputs["rehearsals"][0])
        extra["rehearsal_id"] = "syn-rehearsal-old"
        extra["from_version"] = "1.9.0"
        extra["to_version"] = "1.3.0"
        extra["outcome"] = "failure"
        inputs["rehearsals"].append(extra)
        self.assertEqual(verdict(inputs), "ready")

    def test_three_clean_rehearsals_hold_on_interval(self):
        # 3/3 succeeded, but the Wilson interval straddles the 0.5
        # floor, so the ledger is too small to call ready.
        inputs = base_inputs()
        inputs["rehearsals"] = inputs["rehearsals"][-3:]
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "hold")
        self.assertLess(report["summary"]["success_rate_ci_low"], 0.5)
        self.assertEqual(report["summary"]["success_rate"], 1.0)

    def test_below_minimum_rehearsals_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"] = inputs["rehearsals"][-2:]
        self.assertEqual(verdict(inputs), "hold")

    def test_latest_failure_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["outcome"] = "failure"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_latest_partial_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["outcome"] = "partial"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_old_failure_inside_interval_still_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][0]["outcome"] = "failure"
        # 5/6: interval low end is about 0.437, straddling 0.5, so
        # this holds rather than reading ready. Pin that honestly.
        self.assertEqual(verdict(inputs), "hold")

    def test_repeated_failures_not_ready(self):
        inputs = base_inputs()
        # Twelve pinned rehearsals, two successes including the
        # latest: the interval sits entirely below the 0.5 floor.
        ledger = []
        for index in range(12):
            row = copy.deepcopy(inputs["rehearsals"][-1])
            row["rehearsal_id"] = f"syn-rehearsal-{index + 1}"
            row["completed_at"] = \
                f"2026-12-{index + 16:02d}T09:00:00Z"
            row["outcome"] = "success" if index in (5, 11) \
                else "failure"
            ledger.append(row)
        inputs["rehearsals"] = ledger
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        self.assertLess(report["summary"]["success_rate_ci_high"], 0.5)

    def test_duplicate_rehearsal_id_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"][1]["rehearsal_id"] = \
            inputs["rehearsals"][0]["rehearsal_id"]
        self.assertEqual(verdict(inputs), "hold")

    def test_rehearsal_digest_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["to_digest"] = "synthetic-other"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_unknown_outcome_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["outcome"] = "mostly"
        self.assertEqual(verdict(inputs), "hold")

    def test_slowest_restore_over_budget_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][0]["duration_seconds"] = 1200
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        self.assertEqual(
            report["summary"]["slowest_success_seconds"], 1200.0)

    def test_missing_duration_holds(self):
        inputs = base_inputs()
        del inputs["rehearsals"][0]["duration_seconds"]
        self.assertEqual(verdict(inputs), "hold")

    def test_stale_latest_rehearsal_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2027-02-15T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_future_rehearsal_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_evaluated_at_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = None
        self.assertEqual(verdict(inputs), "hold")

    def test_wrong_environment_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["environment"] = "laptop"
        self.assertEqual(verdict(inputs), "hold")

    def test_data_loss_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["data_loss_records"] = 3
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_data_loss_holds(self):
        inputs = base_inputs()
        del inputs["rehearsals"][-1]["data_loss_records"]
        self.assertEqual(verdict(inputs), "hold")

    def test_failed_required_smoke_check_not_ready(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["smoke_checks"][0]["passed"] = False
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_required_smoke_check_holds(self):
        inputs = base_inputs()
        inputs["rehearsals"][-1]["smoke_checks"] = [
            row for row in inputs["rehearsals"][-1]["smoke_checks"]
            if row["name"] != "health"]
        self.assertEqual(verdict(inputs), "hold")

    def test_no_smoke_checks_holds(self):
        inputs = base_inputs()
        del inputs["rehearsals"][-1]["smoke_checks"]
        self.assertEqual(verdict(inputs), "hold")

    def test_smoke_fraction_floor_is_exact(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_smoke_checks"] = []
        inputs["thresholds"]["min_smoke_pass_fraction"] = 0.75
        inputs["rehearsals"][-1]["smoke_checks"][3]["passed"] = False
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "ready")
        self.assertEqual(
            report["summary"]["smoke_pass_fraction"], 0.75)

    def test_not_ready_reported_beside_holds(self):
        inputs = base_inputs()
        inputs["rollback_target"]["artifact_available"] = False
        del inputs["rehearsals"][-1]["smoke_checks"]
        report = evaluate_rollback_readiness(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        statuses = {row["status"] for row in report["checks"]}
        self.assertIn("hold", statuses)
        self.assertIn("not_ready", statuses)


class RollbackGateThresholdTests(unittest.TestCase):
    def test_unknown_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_rollback_readiness(
                thresholds={"min_rehearsal": 3})

    def test_invalid_threshold_values_rejected(self):
        for kwargs in ({"min_rehearsals": 0},
                       {"min_success_rate": 1.5},
                       {"confidence": 1.0},
                       {"max_restore_seconds": 0},
                       {"max_data_loss_records": -1},
                       {"required_smoke_checks": ["a", "a"]},
                       {"require_digests": "yes"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                RollbackGateThresholds(**kwargs)

    def test_thresholds_round_trip(self):
        limits = RollbackGateThresholds(
            required_smoke_checks=["health"])
        restored = RollbackGateThresholds.from_dict(limits.to_dict())
        self.assertEqual(restored, limits)


class RollbackGateCliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_config(self, inputs):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(inputs, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_cli_ready_exit_zero(self):
        path = self.write_config(base_inputs())
        code, out, _ = self.run_cli(["rollback-gate", path])
        self.assertEqual(code, 0)
        self.assertIn("ready", out)

    def test_cli_hold_exit_two(self):
        inputs = base_inputs()
        inputs["rehearsals"] = inputs["rehearsals"][-3:]
        code, _, _ = self.run_cli(
            ["rollback-gate", self.write_config(inputs)])
        self.assertEqual(code, 2)

    def test_cli_not_ready_exit_three(self):
        inputs = base_inputs()
        inputs["rollback_target"]["artifact_available"] = False
        code, _, _ = self.run_cli(
            ["rollback-gate", self.write_config(inputs)])
        self.assertEqual(code, 3)

    def test_cli_json(self):
        path = self.write_config(base_inputs())
        code, out, _ = self.run_cli(["rollback-gate", path, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["verdict"], "ready")

    def test_cli_unknown_config_key_errors(self):
        inputs = base_inputs()
        inputs["owner"] = "team-a"
        code, _, err = self.run_cli(
            ["rollback-gate", self.write_config(inputs)])
        self.assertEqual(code, 1)
        self.assertIn("unknown rollback gate config keys", err)

    def test_demo_includes_rollback_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo(as_json=True)
        self.assertEqual(report["rollback_gate"]["verdict"], "ready")

    def test_format_names_verdict_and_checks(self):
        text = format_rollback_readiness(
            evaluate_rollback_readiness(**base_inputs()))
        self.assertIn("Rollback readiness verdict: ready", text)
        self.assertIn("pinned rehearsals: 6 of 6", text)


if __name__ == "__main__":
    unittest.main()
