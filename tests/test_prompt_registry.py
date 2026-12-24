import json
import tempfile
import unittest
from pathlib import Path

from fde_toolkit.prompt_registry import (
    EvalRun,
    PromptRegistry,
    PromptVersion,
    compare_evals,
)
from fde_toolkit.synthetic import synthetic_registry


def make_prompt(version="1.0.0", template="Hi {name}, answer {question}."):
    return PromptVersion(name="greeter", version=version, template=template)


class PromptVersionTests(unittest.TestCase):
    def test_variables_and_render(self):
        prompt = make_prompt()
        self.assertEqual(prompt.variables, ["name", "question"])
        self.assertEqual(
            prompt.render(name="Sam", question="why"), "Hi Sam, answer why."
        )

    def test_render_missing_and_extra(self):
        prompt = make_prompt()
        with self.assertRaises(KeyError):
            prompt.render(name="Sam")
        with self.assertRaises(KeyError):
            prompt.render(name="Sam", question="why", extra=1)

    def test_bad_version_and_empty(self):
        with self.assertRaises(ValueError):
            make_prompt(version="v1")
        with self.assertRaises(ValueError):
            PromptVersion(name="", version="1.0.0", template="x")
        with self.assertRaises(ValueError):
            PromptVersion(name="x", version="1.0.0", template="  ")

    def test_content_hash_stable_and_sensitive(self):
        self.assertEqual(make_prompt().content_hash, make_prompt().content_hash)
        self.assertNotEqual(
            make_prompt().content_hash,
            make_prompt(template="Different {name} {question}").content_hash,
        )


class RegistryTests(unittest.TestCase):
    def test_register_get_latest(self):
        registry = PromptRegistry()
        registry.register(make_prompt("1.0.0"))
        registry.register(make_prompt("1.2.0", "New {name} {question}"))
        registry.register(make_prompt("1.10.0", "Newer {name} {question}"))
        self.assertEqual(registry.versions("greeter"), ["1.0.0", "1.2.0", "1.10.0"])
        self.assertEqual(registry.get("greeter").version, "1.10.0")
        self.assertEqual(registry.get("greeter", "1.0.0").version, "1.0.0")
        with self.assertRaises(KeyError):
            registry.get("missing")

    def test_immutable_version(self):
        registry = PromptRegistry()
        registry.register(make_prompt())
        # Same content again is a no-op.
        registry.register(make_prompt())
        with self.assertRaises(ValueError):
            registry.register(make_prompt(template="Changed {name} {question}"))

    def test_diff(self):
        registry = PromptRegistry()
        registry.register(make_prompt("1.0.0", "line one\nline two {name} {question}"))
        registry.register(make_prompt("1.1.0", "line one\nline 2 {name} {question}"))
        diff = registry.diff("greeter", "1.0.0", "1.1.0")
        self.assertIn("-line two", diff)
        self.assertIn("+line 2", diff)

    def test_eval_must_reference_known_prompt(self):
        registry = PromptRegistry()
        with self.assertRaises(KeyError):
            registry.record_eval(
                EvalRun("ghost", "1.0.0", "ds", {"mrr": 0.5}, n_cases=50)
            )

    def test_save_load_round_trip(self):
        registry = synthetic_registry()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            registry.save(path)
            loaded = PromptRegistry.load(path)
            raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded.names(), ["support-answer"])
        self.assertEqual(loaded.versions("support-answer"), ["1.0.0", "1.1.0"])
        self.assertEqual(len(loaded.evals_for("support-answer")), 2)
        self.assertEqual(len(raw["prompts"]), 2)


class CompareEvalsTests(unittest.TestCase):
    def run_pair(self, base_metrics, cand_metrics, n=100):
        baseline = EvalRun("p", "1.0.0", "ds", base_metrics, n_cases=n)
        candidate = EvalRun("p", "1.1.0", "ds", cand_metrics, n_cases=n)
        return compare_evals(baseline, candidate, tolerance=0.01)

    def test_improvement(self):
        result = self.run_pair({"faithfulness": 0.8}, {"faithfulness": 0.9})
        self.assertEqual(result["verdict"], "improvement")
        self.assertEqual(result["improvements"], ["faithfulness"])

    def test_regression_higher_is_better(self):
        result = self.run_pair({"faithfulness": 0.9}, {"faithfulness": 0.8})
        self.assertEqual(result["verdict"], "regression")

    def test_regression_lower_is_better(self):
        result = self.run_pair(
            {"p95_latency_ms": 2000.0}, {"p95_latency_ms": 2600.0}
        )
        self.assertEqual(result["verdict"], "regression")
        self.assertEqual(result["metrics"][0]["direction"], "lower_is_better")

    def test_within_tolerance_is_no_change(self):
        result = self.run_pair({"faithfulness": 0.800}, {"faithfulness": 0.805})
        self.assertEqual(result["verdict"], "no_change")

    def test_insufficient_data(self):
        result = self.run_pair(
            {"faithfulness": 0.8}, {"faithfulness": 0.9}, n=5
        )
        self.assertEqual(result["verdict"], "insufficient_data")

    def test_unshared_metrics_reported_not_judged(self):
        result = self.run_pair(
            {"faithfulness": 0.8, "old_metric": 1.0},
            {"faithfulness": 0.8, "new_metric": 1.0},
        )
        self.assertEqual(result["only_in_baseline"], ["old_metric"])
        self.assertEqual(result["only_in_candidate"], ["new_metric"])
        self.assertEqual(result["verdict"], "no_change")

    def test_synthetic_comparison(self):
        registry = synthetic_registry()
        result = registry.compare_versions(
            "support-answer", "1.0.0", "1.1.0", tolerance=0.01
        )
        # Faithfulness and citations improve, latency regresses beyond
        # tolerance, so the honest verdict is regression. That trade-off
        # is exactly what the comparison exists to surface.
        self.assertIn("faithfulness", result["improvements"])
        self.assertIn("p95_latency_ms", result["regressions"])
        self.assertEqual(result["verdict"], "regression")
        self.assertTrue(result["same_dataset"])


if __name__ == "__main__":
    unittest.main()
