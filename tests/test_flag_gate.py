import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import (
    FlagGateThresholds,
    evaluate_flag_readiness,
    format_flag_readiness,
)
from fde_toolkit.cli import main, run_demo
from fde_toolkit.synthetic import synthetic_flag_gate_inputs


def base_inputs():
    return copy.deepcopy(synthetic_flag_gate_inputs())


def verdict(inputs):
    return evaluate_flag_readiness(**inputs)["verdict"]


class FlagGateVerdictTests(unittest.TestCase):
    def test_synthetic_ledger_ready(self):
        report = evaluate_flag_readiness(**base_inputs())
        self.assertEqual(report["verdict"], "ready")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(report["summary"]["n_pinned_drills"], 6)
        self.assertEqual(report["summary"]["n_surfaces"], 3)
        self.assertEqual(
            report["summary"]["slowest_success_seconds"], 118.0)
        self.assertAlmostEqual(
            report["summary"]["success_rate_ci_low"], 0.610, places=3)

    def test_no_inputs_holds(self):
        report = evaluate_flag_readiness()
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(report["reasons"])

    def test_missing_owner_holds(self):
        inputs = base_inputs()
        del inputs["flag"]["owner"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_owner_allowed_when_not_required(self):
        inputs = base_inputs()
        del inputs["flag"]["owner"]
        inputs["thresholds"]["require_owner"] = False
        self.assertEqual(verdict(inputs), "ready")

    def test_missing_expiry_holds(self):
        inputs = base_inputs()
        del inputs["flag"]["expires_at"]
        self.assertEqual(verdict(inputs), "hold")

    def test_expired_flag_not_ready(self):
        inputs = base_inputs()
        inputs["flag"]["expires_at"] = "2026-12-01T00:00:00Z"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_malformed_expiry_holds(self):
        inputs = base_inputs()
        inputs["flag"]["expires_at"] = "next quarter"
        self.assertEqual(verdict(inputs), "hold")

    def test_safe_state_equals_enabled_not_ready(self):
        inputs = base_inputs()
        inputs["flag"]["safe_state"] = "candidate"
        inputs["flag"]["default_state"] = "candidate"
        for surface in inputs["surfaces"]:
            surface["fallback_state"] = "candidate"
        for drill in inputs["drills"]:
            drill["observed_state"] = "candidate"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_non_safe_default_not_ready(self):
        inputs = base_inputs()
        inputs["flag"]["default_state"] = "candidate"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_default_holds(self):
        inputs = base_inputs()
        del inputs["flag"]["default_state"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_digest_holds(self):
        inputs = base_inputs()
        del inputs["flag"]["config_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_digests_allowed_when_not_required(self):
        inputs = base_inputs()
        del inputs["flag"]["config_digest"]
        for surface in inputs["surfaces"]:
            del surface["config_digest"]
        for drill in inputs["drills"]:
            del drill["config_digest"]
        inputs["thresholds"]["require_digest"] = False
        self.assertEqual(verdict(inputs), "ready")

    def test_unknown_flag_field_holds(self):
        inputs = base_inputs()
        inputs["flag"]["rollout_percent"] = 5
        self.assertEqual(verdict(inputs), "hold")

    def test_wrong_required_environment_holds(self):
        inputs = base_inputs()
        inputs["thresholds"]["required_environment"] = "staging"
        self.assertEqual(verdict(inputs), "hold")


class FlagGateSurfaceTests(unittest.TestCase):
    def test_omitted_surfaces_hold(self):
        inputs = base_inputs()
        inputs["surfaces"] = None
        self.assertEqual(verdict(inputs), "hold")

    def test_empty_surfaces_hold(self):
        inputs = base_inputs()
        inputs["surfaces"] = []
        inputs["thresholds"]["required_surfaces"] = []
        self.assertEqual(verdict(inputs), "hold")

    def test_startup_only_surface_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["evaluation_mode"] = "startup_only"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_long_cache_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][1]["cache_ttl_seconds"] = 3600
        self.assertEqual(verdict(inputs), "not_ready")

    def test_cached_without_ttl_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][1]["cache_ttl_seconds"]
        self.assertEqual(verdict(inputs), "hold")

    def test_unknown_evaluation_mode_holds(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["evaluation_mode"] = "polling"
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_evaluation_mode_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["evaluation_mode"]
        self.assertEqual(verdict(inputs), "hold")

    def test_non_safe_fallback_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["fallback_state"] = "candidate"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_fallback_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["fallback_state"]
        self.assertEqual(verdict(inputs), "hold")

    def test_surface_reads_other_flag_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["flag_name"] = "other-flag"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_reads_other_environment_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["environment"] = "staging"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_digest_disagreement_not_ready(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["config_digest"] = "synthetic-other"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_surface_missing_digest_holds(self):
        inputs = base_inputs()
        del inputs["surfaces"][0]["config_digest"]
        self.assertEqual(verdict(inputs), "hold")

    def test_duplicate_surface_names_hold(self):
        inputs = base_inputs()
        inputs["surfaces"][1]["name"] = inputs["surfaces"][0]["name"]
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_required_surface_holds(self):
        inputs = base_inputs()
        inputs["surfaces"] = [
            row for row in inputs["surfaces"]
            if row["name"] != "support-worker"]
        for drill in inputs["drills"]:
            drill["verified_surfaces"].remove("support-worker")
        self.assertEqual(verdict(inputs), "hold")


class FlagGateDrillTests(unittest.TestCase):
    def test_omitted_drills_hold(self):
        inputs = base_inputs()
        inputs["drills"] = None
        self.assertEqual(verdict(inputs), "hold")

    def test_unpinned_ledger_holds(self):
        inputs = base_inputs()
        for drill in inputs["drills"]:
            drill["environment"] = "staging"
        self.assertEqual(verdict(inputs), "hold")

    def test_three_clean_drills_hold_on_interval(self):
        inputs = base_inputs()
        inputs["drills"] = inputs["drills"][-3:]
        self.assertEqual(verdict(inputs), "hold")

    def test_latest_failure_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][-1]["outcome"] = "failure"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_latest_partial_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][-1]["outcome"] = "partial"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_repeated_failures_not_ready(self):
        inputs = base_inputs()
        ledger = []
        for index in range(12):
            row = copy.deepcopy(inputs["drills"][-1])
            row["drill_id"] = f"syn-drill-{index + 1}"
            row["completed_at"] = f"2026-12-{index + 16:02d}T09:00:00Z"
            row["outcome"] = "success" if index in (5, 11) else "failure"
            ledger.append(row)
        inputs["drills"] = ledger
        self.assertEqual(verdict(inputs), "not_ready")

    def test_slowest_propagation_over_budget_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][0]["propagation_seconds"] = 900
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_propagation_holds(self):
        inputs = base_inputs()
        del inputs["drills"][-1]["propagation_seconds"]
        self.assertEqual(verdict(inputs), "hold")

    def test_stale_latest_drill_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2027-02-15T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_future_drill_holds(self):
        inputs = base_inputs()
        inputs["evaluated_at"] = "2026-12-20T09:00:00Z"
        self.assertEqual(verdict(inputs), "hold")

    def test_drill_digest_mismatch_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][-1]["config_digest"] = "synthetic-other"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_duplicate_drill_ids_hold(self):
        inputs = base_inputs()
        inputs["drills"][1]["drill_id"] = inputs["drills"][0]["drill_id"]
        self.assertEqual(verdict(inputs), "hold")

    def test_observed_enabled_state_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][-1]["observed_state"] = "candidate"
        self.assertEqual(verdict(inputs), "not_ready")

    def test_missing_observed_state_holds(self):
        inputs = base_inputs()
        del inputs["drills"][-1]["observed_state"]
        self.assertEqual(verdict(inputs), "hold")

    def test_unverified_surface_holds(self):
        inputs = base_inputs()
        inputs["drills"][-1]["verified_surfaces"].remove("admin-console")
        self.assertEqual(verdict(inputs), "hold")

    def test_missing_verified_surfaces_holds(self):
        inputs = base_inputs()
        del inputs["drills"][-1]["verified_surfaces"]
        self.assertEqual(verdict(inputs), "hold")

    def test_success_with_failed_surfaces_not_ready(self):
        inputs = base_inputs()
        inputs["drills"][-1]["failed_surfaces"] = ["support-worker"]
        self.assertEqual(verdict(inputs), "not_ready")

    def test_unknown_verified_surface_holds(self):
        inputs = base_inputs()
        inputs["drills"][-1]["verified_surfaces"].append("other-surface")
        self.assertEqual(verdict(inputs), "hold")

    def test_not_ready_beats_missing_evidence(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["evaluation_mode"] = "startup_only"
        del inputs["flag"]["owner"]
        report = evaluate_flag_readiness(**inputs)
        self.assertEqual(report["verdict"], "not_ready")
        self.assertTrue(any(
            "owner" in reason for reason in report["reasons"]))

    def test_undeclared_surface_ready_documented_limit(self):
        # The gate judges declared surfaces. A reader nobody
        # declared is invisible here, so removing it from every
        # list reads ready. The module docs name this limit.
        inputs = base_inputs()
        inputs["surfaces"] = inputs["surfaces"][:2]
        for drill in inputs["drills"]:
            drill["verified_surfaces"] = [
                "support-api", "support-worker"]
        self.assertEqual(verdict(inputs), "ready")


class FlagGateThresholdTests(unittest.TestCase):
    def test_thresholds_from_dict_rejects_unknown(self):
        with self.assertRaises(ValueError):
            FlagGateThresholds.from_dict({"min_drillz": 3})

    def test_thresholds_validate_ranges(self):
        with self.assertRaises(ValueError):
            FlagGateThresholds(min_success_rate=1.5)
        with self.assertRaises(ValueError):
            FlagGateThresholds(max_propagation_seconds=0)
        with self.assertRaises(ValueError):
            FlagGateThresholds(
                required_surfaces=["a", "a"])

    def test_format_names_verdict(self):
        text = format_flag_readiness(
            evaluate_flag_readiness(**base_inputs()))
        self.assertIn("Flag readiness verdict: ready", text)
        self.assertIn("pinned drills: 6 of 6", text)


class FlagGateCliTests(unittest.TestCase):
    def _write_config(self, inputs):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(inputs, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_cli_ready_exit_zero(self):
        path = self._write_config(base_inputs())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["flag-gate", path])
        self.assertEqual(code, 0)
        self.assertIn("verdict: ready", out.getvalue())

    def test_cli_hold_exit_two(self):
        inputs = base_inputs()
        inputs["drills"] = inputs["drills"][-3:]
        path = self._write_config(inputs)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["flag-gate", path, "--json"])
        self.assertEqual(code, 2)

    def test_cli_not_ready_exit_three(self):
        inputs = base_inputs()
        inputs["surfaces"][0]["evaluation_mode"] = "startup_only"
        path = self._write_config(inputs)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["flag-gate", path])
        self.assertEqual(code, 3)

    def test_cli_rejects_unknown_config_keys(self):
        inputs = base_inputs()
        inputs["surprize"] = {}
        path = self._write_config(inputs)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["flag-gate", path])
        self.assertEqual(code, 1)
        self.assertIn("unknown flag gate config keys", err.getvalue())

    def test_demo_includes_flag_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo(as_json=True)
        self.assertEqual(report["flag_gate"]["verdict"], "ready")


if __name__ == "__main__":
    unittest.main()
