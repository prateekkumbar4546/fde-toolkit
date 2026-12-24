import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from fde_toolkit.cli import main, run_demo
from fde_toolkit.readiness import (
    DEFAULT_CHECKLIST,
    checklist_as_markdown,
    format_readiness,
    score_readiness,
)
from fde_toolkit.synthetic import SYNTHETIC_LABEL, synthetic_readiness_answers
from fde_toolkit.templates import (
    list_templates,
    load_template,
    render_template,
    write_template,
)


def all_done():
    return {item.item_id: "done" for item in DEFAULT_CHECKLIST}


class ReadinessTests(unittest.TestCase):
    def test_all_done_ready(self):
        result = score_readiness(all_done())
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["verdict"], "ready")
        self.assertEqual(result["blockers"], [])

    def test_empty_answers_not_ready(self):
        result = score_readiness({})
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["verdict"], "not_ready")
        self.assertTrue(result["blockers"])

    def test_required_missing_blocks_despite_high_score(self):
        answers = all_done()
        answers["rollback"] = "missing"
        result = score_readiness(answers)
        self.assertGreater(result["score"], 0.85)
        self.assertEqual(result["verdict"], "not_ready")
        self.assertEqual([b["item_id"] for b in result["blockers"]], ["rollback"])

    def test_partial_and_na(self):
        answers = all_done()
        answers["load_test"] = "partial"
        answers["vendor_fallback"] = "na"
        result = score_readiness(answers)
        self.assertEqual(result["verdict"], "ready")
        self.assertLess(result["score"], 1.0)
        self.assertEqual(result["counts"]["na"], 1)

    def test_required_na_reported(self):
        answers = all_done()
        answers["secrets"] = "na"
        result = score_readiness(answers)
        self.assertEqual(result["required_marked_na"], ["secrets"])

    def test_unknown_item_and_status(self):
        with self.assertRaises(ValueError):
            score_readiness({"nope": "done"})
        with self.assertRaises(ValueError):
            score_readiness({"rollback": "probably"})

    def test_synthetic_has_one_blocker(self):
        result = score_readiness(synthetic_readiness_answers())
        self.assertEqual(result["verdict"], "not_ready")
        self.assertEqual([b["item_id"] for b in result["blockers"]], ["rollback"])
        text = format_readiness(result)
        self.assertIn("blockers", text)
        self.assertIn("rollback", text.lower())

    def test_checklist_markdown(self):
        text = checklist_as_markdown()
        self.assertIn("`rollback`", text)
        self.assertTrue(text.startswith("| Item |"))


class TemplateTests(unittest.TestCase):
    def test_eight_templates_discovery_to_review(self):
        rows = list_templates()
        self.assertEqual(len(rows), 8)
        names = [row["name"] for row in rows]
        self.assertEqual(names[0], "01-customer-discovery")
        self.assertEqual(names[-1], "08-success-review")
        for row in rows:
            self.assertTrue(row["title"])
            self.assertIn("customer", row["placeholders"])

    def test_render_fills_and_leaves_unfilled_visible(self):
        text = render_template(
            "01-customer-discovery", {"customer": "Acme", "use_case": "support"}
        )
        self.assertIn("Acme", text)
        self.assertIn("{{success_metric}}", text)

    def test_unknown_and_traversal_rejected(self):
        with self.assertRaises(KeyError):
            load_template("99-nope")
        with self.assertRaises(ValueError):
            load_template("../pyproject")

    def test_write_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = write_template(
                "05-pilot-plan", Path(tmp) / "pilot.md", {"customer": "Acme"}
            )
            self.assertIn("Acme", target.read_text(encoding="utf-8"))


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_demo_text_is_labelled_synthetic(self):
        code, out, _ = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn(SYNTHETIC_LABEL, out)
        self.assertIn("recall@5", out)
        self.assertIn("readiness", out)

    def test_demo_json(self):
        code, out, _ = self.run_cli(["demo", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["data_label"], SYNTHETIC_LABEL)
        self.assertEqual(report["rag_eval"]["n_cases"], 4)
        self.assertEqual(len(report["templates"]), 8)

    def test_run_demo_returns_report(self):
        with redirect_stdout(io.StringIO()):
            report = run_demo(as_json=True)
        self.assertIn("trace_summary", report)

    def test_readiness_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / "ready.json"
            ready.write_text(json.dumps(all_done()), encoding="utf-8")
            code, out, _ = self.run_cli(["readiness", str(ready)])
            self.assertEqual(code, 0)
            self.assertIn("ready", out)

            blocked = Path(tmp) / "blocked.json"
            blocked.write_text(json.dumps({}), encoding="utf-8")
            code, _, _ = self.run_cli(["readiness", str(blocked)])
            self.assertEqual(code, 2)

        code, out, _ = self.run_cli(["readiness", "--checklist"])
        self.assertEqual(code, 0)
        self.assertIn("rollback", out)

    def test_templates_cli(self):
        code, out, _ = self.run_cli(["templates", "list"])
        self.assertEqual(code, 0)
        self.assertIn("01-customer-discovery", out)
        code, out, _ = self.run_cli(
            ["templates", "show", "01-customer-discovery",
             "--set", "customer=Acme", "--set", "use_case=support"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Acme", out)

    def test_missing_file_is_clean_error(self):
        code, _, err = self.run_cli(["traces", "/nonexistent/traces.jsonl"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
