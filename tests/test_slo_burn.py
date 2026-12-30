import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit import SloBurnThresholds, evaluate_slo_burn, format_slo_burn
from fde_toolkit.cli import main, run_demo


def window(name="1h", hours=1, total=20000, bad=8, **extra):
    row = {"name": name, "window_hours": hours,
           "total_events": total, "bad_events": bad}
    row.update(extra)
    return row


class SloBurnVerdictTests(unittest.TestCase):
    def test_healthy_window_within_budget(self):
        report = evaluate_slo_burn([window()],
                                   budget_remaining_fraction=0.72)
        self.assertEqual(report["verdict"], "within_budget")
        self.assertEqual(report["windows"][0]["status"], "ok")
        self.assertAlmostEqual(report["windows"][0]["burn_rate"], 0.4)
        self.assertEqual(report["reasons"], [])

    def test_fast_burn_alerts(self):
        report = evaluate_slo_burn([window(bad=400)])
        self.assertEqual(report["verdict"], "alert")
        self.assertEqual(report["windows"][0]["status"], "fast_burn")

    def test_slow_burn_alerts(self):
        report = evaluate_slo_burn([window(bad=100)])
        self.assertEqual(report["verdict"], "alert")
        self.assertEqual(report["windows"][0]["status"], "slow_burn")

    def test_interval_straddling_slow_threshold_holds(self):
        # Point estimate sits exactly on the slow threshold, but the
        # interval is wide, so the window cannot tell yet.
        report = evaluate_slo_burn([window(total=2000, bad=6)])
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("straddles", report["windows"][0]["reason"])

    def test_point_estimate_above_fast_can_still_hold(self):
        # 3 bad of 1000 is a burn rate of 3 at a 99.9 percent SLO
        # scaled up: use a looser SLO so the point estimate clears
        # the fast threshold while the interval straddles slow.
        report = evaluate_slo_burn(
            [window(total=1000, bad=30)],
            thresholds={"slo_target": 0.99, "fast_burn_rate": 2.5,
                        "slow_burn_rate": 2.2})
        self.assertGreater(report["windows"][0]["burn_rate"], 2.5)
        self.assertEqual(report["verdict"], "hold")

    def test_alert_outranks_hold_and_reasons_name_both(self):
        report = evaluate_slo_burn([
            window(name="1h", bad=400),
            window(name="6h", hours=6, total=10, bad=0),
        ])
        self.assertEqual(report["verdict"], "alert")
        self.assertEqual(len(report["reasons"]), 2)

    def test_worst_window_summary(self):
        report = evaluate_slo_burn([
            window(name="1h", bad=8),
            window(name="6h", hours=6, total=120000, bad=60),
        ])
        self.assertEqual(report["summary"]["worst_window"], "6h")
        self.assertAlmostEqual(report["summary"]["max_burn_rate"], 0.5)
        self.assertAlmostEqual(
            report["summary"]["allowed_bad_event_rate"], 0.001)

    def test_budget_consumption_arithmetic(self):
        # Burn 0.4 for 1 hour of a 720 hour window consumes
        # 0.4 / 720 of the whole budget.
        report = evaluate_slo_burn([window()])
        self.assertAlmostEqual(
            report["windows"][0]["budget_fraction_consumed"],
            0.4 / 720.0)

    def test_exhaustion_projection_arithmetic(self):
        report = evaluate_slo_burn([window()],
                                   budget_remaining_fraction=0.72)
        self.assertAlmostEqual(
            report["windows"][0]["hours_to_exhaust_remaining"],
            0.72 * 720.0 / 0.4)

    def test_no_projection_without_remaining_or_burn(self):
        report = evaluate_slo_burn([window(bad=0)])
        self.assertIsNone(
            report["windows"][0]["hours_to_exhaust_remaining"])
        report = evaluate_slo_burn([window(bad=0)],
                                   budget_remaining_fraction=0.5)
        self.assertIsNone(
            report["windows"][0]["hours_to_exhaust_remaining"])
        self.assertEqual(report["verdict"], "within_budget")


class SloBurnBudgetTests(unittest.TestCase):
    def test_exhausted_budget_alerts_even_when_windows_calm(self):
        report = evaluate_slo_burn([window()],
                                   budget_remaining_fraction=0.0)
        self.assertEqual(report["verdict"], "alert")
        self.assertEqual(report["budget"]["status"], "alert")

    def test_budget_floor_alerts(self):
        report = evaluate_slo_burn(
            [window()], thresholds={"min_budget_remaining_fraction": 0.1},
            budget_remaining_fraction=0.05)
        self.assertEqual(report["verdict"], "alert")

    def test_budget_above_floor_ok(self):
        report = evaluate_slo_burn(
            [window()], thresholds={"min_budget_remaining_fraction": 0.1},
            budget_remaining_fraction=0.5)
        self.assertEqual(report["verdict"], "within_budget")
        self.assertEqual(report["budget"]["status"], "ok")

    def test_invalid_remaining_holds(self):
        for value in (-0.1, 1.5, "half", True):
            report = evaluate_slo_burn(
                [window()], budget_remaining_fraction=value)
            self.assertEqual(report["verdict"], "hold", value)
            self.assertEqual(report["budget"]["status"], "hold")

    def test_remaining_not_supplied_is_reported_not_held(self):
        report = evaluate_slo_burn([window()])
        self.assertEqual(report["budget"]["status"], "not_supplied")
        self.assertEqual(report["verdict"], "within_budget")


class SloBurnFailClosedTests(unittest.TestCase):
    def test_no_windows_holds(self):
        for windows in (None, [], "1h", {"name": "1h"}):
            report = evaluate_slo_burn(windows)
            self.assertEqual(report["verdict"], "hold", windows)

    def test_missing_required_window_holds(self):
        report = evaluate_slo_burn(
            [window(name="6h", hours=6, total=120000, bad=60)],
            thresholds={"required_window_names": ["1h", "6h"]})
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("required window 1h", report["reasons"][0])

    def test_required_windows_present_passes(self):
        report = evaluate_slo_burn(
            [window(), window(name="6h", hours=6, total=120000, bad=60)],
            thresholds={"required_window_names": ["1h", "6h"]})
        self.assertEqual(report["verdict"], "within_budget")

    def test_duplicate_window_names_hold(self):
        report = evaluate_slo_burn([window(), window(bad=400)])
        self.assertEqual(report["verdict"], "hold")
        self.assertTrue(all(row["status"] == "hold"
                            for row in report["windows"]))

    def test_unknown_field_holds(self):
        report = evaluate_slo_burn([window(bad_event=8)])
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("unknown fields", report["windows"][0]["reason"])

    def test_undersized_window_holds_even_when_burning(self):
        report = evaluate_slo_burn([window(total=100, bad=50)])
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("below the minimum",
                      report["windows"][0]["reason"])

    def test_zero_events_holds(self):
        report = evaluate_slo_burn([window(total=0, bad=0)],
                                   thresholds={"min_events": 0})
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("no events", report["windows"][0]["reason"])

    def test_bad_above_total_holds(self):
        report = evaluate_slo_burn([window(total=100, bad=101)])
        self.assertEqual(report["verdict"], "hold")
        self.assertIn("counts disagree", report["windows"][0]["reason"])

    def test_good_plus_bad_must_equal_total(self):
        report = evaluate_slo_burn([window(good_events=19990)])
        self.assertEqual(report["verdict"], "hold")

    def test_missing_counts_hold(self):
        report = evaluate_slo_burn(
            [{"name": "1h", "window_hours": 1, "total_events": 20000}])
        self.assertEqual(report["verdict"], "hold")

    def test_fractional_and_bool_counts_hold(self):
        for bad in (8.5, True, "8", -1):
            report = evaluate_slo_burn([window(bad=bad)])
            self.assertEqual(report["verdict"], "hold", bad)

    def test_missing_or_bad_hours_hold(self):
        for hours in (None, 0, -1, "1"):
            row = window()
            if hours is None:
                del row["window_hours"]
            else:
                row["window_hours"] = hours
            report = evaluate_slo_burn([row])
            self.assertEqual(report["verdict"], "hold", hours)

    def test_non_object_window_holds(self):
        report = evaluate_slo_burn(["1h"])
        self.assertEqual(report["verdict"], "hold")
        self.assertEqual(report["windows"][0]["name"], "window-1")

    def test_bad_name_holds(self):
        report = evaluate_slo_burn([window(name=42)])
        self.assertEqual(report["verdict"], "hold")

    def test_unnamed_window_gets_positional_name(self):
        row = window()
        del row["name"]
        report = evaluate_slo_burn([row])
        self.assertEqual(report["windows"][0]["name"], "window-1")
        self.assertEqual(report["verdict"], "within_budget")


class SloBurnInputShapeTests(unittest.TestCase):
    def test_good_and_bad_derive_total(self):
        report = evaluate_slo_burn([
            {"name": "1h", "window_hours": 1, "good_events": 19992,
             "bad_events": 8}])
        self.assertEqual(report["verdict"], "within_budget")
        self.assertEqual(report["windows"][0]["total_events"], 20000)

    def test_total_and_good_derive_bad(self):
        report = evaluate_slo_burn([
            {"name": "1h", "window_hours": 1, "total_events": 20000,
             "good_events": 19992}])
        self.assertEqual(report["windows"][0]["bad_events"], 8)

    def test_short_aliases(self):
        report = evaluate_slo_burn([
            {"name": "1h", "hours": 1, "total": 20000, "bad": 8}])
        self.assertEqual(report["verdict"], "within_budget")

    def test_integral_float_counts_accepted(self):
        report = evaluate_slo_burn([window(total=20000.0, bad=8.0)])
        self.assertEqual(report["verdict"], "within_budget")
        self.assertEqual(report["windows"][0]["total_events"], 20000)

    def test_looser_slo_lowers_burn(self):
        report = evaluate_slo_burn(
            [window(bad=100)], thresholds={"slo_target": 0.99})
        self.assertAlmostEqual(report["windows"][0]["burn_rate"], 0.5)
        self.assertEqual(report["verdict"], "within_budget")

    def test_thresholds_object_and_mapping_agree(self):
        by_object = evaluate_slo_burn(
            [window()], thresholds=SloBurnThresholds(slo_target=0.99))
        by_mapping = evaluate_slo_burn(
            [window()], thresholds={"slo_target": 0.99})
        self.assertEqual(by_object, by_mapping)

    def test_report_thresholds_round_trip(self):
        report = evaluate_slo_burn(
            [window()],
            thresholds={"required_window_names": ["1h"]})
        self.assertEqual(report["thresholds"]["required_window_names"],
                         ["1h"])
        rebuilt = SloBurnThresholds.from_dict(report["thresholds"])
        self.assertEqual(rebuilt.required_window_names, ("1h",))

    def test_format_mentions_verdict_window_and_budget(self):
        text = format_slo_burn(evaluate_slo_burn(
            [window()], budget_remaining_fraction=0.72))
        self.assertIn("within_budget", text)
        self.assertIn("1h", text)
        self.assertIn("budget", text)

    def test_format_held_window(self):
        text = format_slo_burn(evaluate_slo_burn([]))
        self.assertIn("hold", text)


class SloBurnThresholdValidationTests(unittest.TestCase):
    def test_invalid_targets_raise(self):
        for value in (0, 1, 1.5, -0.5, "0.999", True):
            with self.assertRaises(ValueError, msg=str(value)):
                SloBurnThresholds(slo_target=value)

    def test_fast_below_slow_raises(self):
        with self.assertRaises(ValueError):
            SloBurnThresholds(fast_burn_rate=2.0, slow_burn_rate=3.0)

    def test_non_positive_burn_thresholds_raise(self):
        for kwargs in ({"fast_burn_rate": 0}, {"slow_burn_rate": -1}):
            with self.assertRaises(ValueError):
                SloBurnThresholds(**kwargs)

    def test_invalid_window_hours_threshold_raises(self):
        with self.assertRaises(ValueError):
            SloBurnThresholds(slo_window_hours=0)

    def test_invalid_min_events_raises(self):
        for value in (-1, 1.5, True):
            with self.assertRaises(ValueError, msg=str(value)):
                SloBurnThresholds(min_events=value)

    def test_invalid_confidence_raises(self):
        for value in (0, 1, 1.5):
            with self.assertRaises(ValueError, msg=str(value)):
                SloBurnThresholds(confidence=value)

    def test_invalid_required_names_raise(self):
        for value in ("1h", [""], ["1h", "1h"], [42]):
            with self.assertRaises(ValueError, msg=str(value)):
                SloBurnThresholds(required_window_names=value)

    def test_invalid_budget_floor_raises(self):
        for value in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                SloBurnThresholds(min_budget_remaining_fraction=value)

    def test_unknown_threshold_key_raises(self):
        with self.assertRaises(ValueError):
            evaluate_slo_burn([window()],
                              thresholds={"burn_rate": 2.0})


class SloBurnCliTests(unittest.TestCase):
    def _run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slo.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["slo-burn", str(path)])
            return code, out.getvalue()

    def test_cli_exit_codes(self):
        code, _ = self._run_cli({"windows": [window()]})
        self.assertEqual(code, 0)
        code, _ = self._run_cli({"windows": []})
        self.assertEqual(code, 2)
        code, _ = self._run_cli({"windows": [window(bad=400)]})
        self.assertEqual(code, 3)

    def test_cli_unknown_config_key_errors(self):
        code, _ = self._run_cli({"windows": [window()], "slo": 0.999})
        self.assertEqual(code, 1)

    def test_demo_includes_slo_burn(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_demo(as_json=True)
        self.assertEqual(report["slo_burn"]["verdict"], "within_budget")


if __name__ == "__main__":
    unittest.main()
