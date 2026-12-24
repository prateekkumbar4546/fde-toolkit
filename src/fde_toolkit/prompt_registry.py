"""Prompt and version registry with eval comparison.

The registry is a plain JSON file a team can keep in version control.
Versions are immutable once registered: registering the same name and
version with different content raises, so an eval result always points
at exactly one prompt text.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from string import Formatter
from typing import Iterable, Mapping, Sequence

_VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,2}(?:[-+][A-Za-z0-9.-]+)?$")


def _version_key(version: str) -> tuple:
    core = re.split(r"[-+]", version, maxsplit=1)[0]
    parts = [int(p) for p in core.split(".")]
    while len(parts) < 3:
        parts.append(0)
    # A pre-release suffix sorts before the plain release.
    suffix = version[len(core):]
    return (*parts, 0 if suffix.startswith("-") else 1, suffix)


def template_variables(template: str) -> list[str]:
    """Sorted unique ``{variable}`` names used by a template."""
    names = {
        field_name.split(".")[0].split("[")[0]
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name
    }
    return sorted(names)


@dataclass
class PromptVersion:
    name: str
    version: str
    template: str
    description: str = ""
    model_hint: str = ""
    created_at: str = ""
    author_role: str = ""
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("prompt name must not be empty")
        if not _VERSION_RE.match(self.version):
            raise ValueError(
                f"version {self.version!r} must look like 1, 1.2, or 1.2.3"
            )
        if not self.template.strip():
            raise ValueError("prompt template must not be empty")

    @property
    def variables(self) -> list[str]:
        return template_variables(self.template)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.template.encode("utf-8")).hexdigest()[:16]

    def render(self, **values: object) -> str:
        """Render the template, failing loudly on missing or extra values."""
        required = set(self.variables)
        supplied = set(values)
        missing = sorted(required - supplied)
        extra = sorted(supplied - required)
        if missing:
            raise KeyError(f"missing template variables: {', '.join(missing)}")
        if extra:
            raise KeyError(f"unexpected template variables: {', '.join(extra)}")
        return self.template.format(**values)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["variables"] = self.variables
        data["content_hash"] = self.content_hash
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "PromptVersion":
        allowed = {
            "name", "version", "template", "description", "model_hint",
            "created_at", "author_role", "tags", "metadata",
        }
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class EvalRun:
    """One eval result pinned to a prompt name and version."""

    prompt_name: str
    prompt_version: str
    dataset: str
    metrics: dict[str, float]
    n_cases: int
    run_at: str = ""
    model: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.n_cases < 0:
            raise ValueError("n_cases must not be negative")
        for key, value in self.metrics.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"metric {key!r} must be a number")
        self.metrics = {k: float(v) for k, v in self.metrics.items()}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "EvalRun":
        return cls(
            prompt_name=data["prompt_name"],
            prompt_version=data["prompt_version"],
            dataset=data.get("dataset", ""),
            metrics=dict(data.get("metrics", {})),
            n_cases=int(data.get("n_cases", 0)),
            run_at=data.get("run_at", ""),
            model=data.get("model", ""),
            notes=data.get("notes", ""),
        )


# Metrics where a lower number is better. Anything else is treated as
# higher-is-better unless the caller overrides it.
LOWER_IS_BETTER = frozenset(
    {
        "latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
        "cost_usd", "mean_cost_usd", "total_cost_usd", "error_rate",
        "hallucination_rate", "unsupported_number_rate",
    }
)


def compare_evals(
    baseline: EvalRun,
    candidate: EvalRun,
    tolerance: float = 0.0,
    min_cases: int = 20,
    lower_is_better: Iterable[str] | None = None,
) -> dict:
    """Compare two eval runs metric by metric.

    A metric regresses when it moves the wrong way by more than
    ``tolerance``. The verdict is ``insufficient_data`` when either run
    has fewer than ``min_cases`` cases, because small eval sets flip on
    noise. Metrics present in only one run are reported, not judged.
    """
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    lower = set(LOWER_IS_BETTER if lower_is_better is None else lower_is_better)
    shared = sorted(set(baseline.metrics) & set(candidate.metrics))
    rows = []
    regressions: list[str] = []
    improvements: list[str] = []
    for metric in shared:
        base = baseline.metrics[metric]
        cand = candidate.metrics[metric]
        delta = cand - base
        if metric in lower:
            status = "regression" if delta > tolerance else (
                "improvement" if delta < -tolerance else "unchanged"
            )
        else:
            status = "regression" if delta < -tolerance else (
                "improvement" if delta > tolerance else "unchanged"
            )
        if status == "regression":
            regressions.append(metric)
        elif status == "improvement":
            improvements.append(metric)
        rows.append(
            {
                "metric": metric,
                "baseline": base,
                "candidate": cand,
                "delta": round(delta, 10),
                "direction": "lower_is_better" if metric in lower else "higher_is_better",
                "status": status,
            }
        )
    enough = baseline.n_cases >= min_cases and candidate.n_cases >= min_cases
    if not enough:
        verdict = "insufficient_data"
    elif regressions:
        verdict = "regression"
    elif improvements:
        verdict = "improvement"
    else:
        verdict = "no_change"
    return {
        "baseline": f"{baseline.prompt_name}@{baseline.prompt_version}",
        "candidate": f"{candidate.prompt_name}@{candidate.prompt_version}",
        "dataset_baseline": baseline.dataset,
        "dataset_candidate": candidate.dataset,
        "same_dataset": baseline.dataset == candidate.dataset,
        "n_cases_baseline": baseline.n_cases,
        "n_cases_candidate": candidate.n_cases,
        "min_cases": min_cases,
        "tolerance": tolerance,
        "metrics": rows,
        "regressions": regressions,
        "improvements": improvements,
        "only_in_baseline": sorted(set(baseline.metrics) - set(candidate.metrics)),
        "only_in_candidate": sorted(set(candidate.metrics) - set(baseline.metrics)),
        "verdict": verdict,
    }


class PromptRegistry:
    """In-memory registry with JSON save and load."""

    def __init__(self) -> None:
        self._prompts: dict[tuple[str, str], PromptVersion] = {}
        self._evals: list[EvalRun] = []

    def register(self, prompt: PromptVersion) -> PromptVersion:
        key = (prompt.name, prompt.version)
        existing = self._prompts.get(key)
        if existing is not None:
            if existing.template != prompt.template:
                raise ValueError(
                    f"{prompt.name}@{prompt.version} already exists with "
                    "different content; bump the version instead"
                )
            return existing
        self._prompts[key] = prompt
        return prompt

    def get(self, name: str, version: str | None = None) -> PromptVersion:
        if version is not None:
            try:
                return self._prompts[(name, version)]
            except KeyError:
                raise KeyError(f"no prompt {name}@{version}") from None
        versions = self.versions(name)
        if not versions:
            raise KeyError(f"no prompt named {name!r}")
        return self._prompts[(name, versions[-1])]

    def names(self) -> list[str]:
        return sorted({name for name, _ in self._prompts})

    def versions(self, name: str) -> list[str]:
        found = [v for (n, v) in self._prompts if n == name]
        return sorted(found, key=_version_key)

    def list_prompts(self) -> list[dict]:
        rows = []
        for name in self.names():
            for version in self.versions(name):
                prompt = self._prompts[(name, version)]
                rows.append(
                    {
                        "name": name,
                        "version": version,
                        "variables": prompt.variables,
                        "content_hash": prompt.content_hash,
                        "model_hint": prompt.model_hint,
                        "tags": list(prompt.tags),
                    }
                )
        return rows

    def diff(self, name: str, from_version: str, to_version: str) -> str:
        old = self.get(name, from_version)
        new = self.get(name, to_version)
        lines = difflib.unified_diff(
            old.template.splitlines(),
            new.template.splitlines(),
            fromfile=f"{name}@{from_version}",
            tofile=f"{name}@{to_version}",
            lineterm="",
        )
        return "\n".join(lines)

    def record_eval(self, run: EvalRun) -> EvalRun:
        # The prompt must exist, so results cannot point at a phantom version.
        self.get(run.prompt_name, run.prompt_version)
        self._evals.append(run)
        return run

    def evals_for(self, name: str, version: str | None = None) -> list[EvalRun]:
        return [
            run for run in self._evals
            if run.prompt_name == name
            and (version is None or run.prompt_version == version)
        ]

    def compare_versions(
        self,
        name: str,
        baseline_version: str,
        candidate_version: str,
        tolerance: float = 0.0,
        min_cases: int = 20,
    ) -> dict:
        """Compare the most recent eval of two versions of one prompt."""
        baseline_runs = self.evals_for(name, baseline_version)
        candidate_runs = self.evals_for(name, candidate_version)
        if not baseline_runs:
            raise KeyError(f"no eval recorded for {name}@{baseline_version}")
        if not candidate_runs:
            raise KeyError(f"no eval recorded for {name}@{candidate_version}")
        return compare_evals(
            baseline_runs[-1], candidate_runs[-1],
            tolerance=tolerance, min_cases=min_cases,
        )

    def to_dict(self) -> dict:
        return {
            "prompts": [
                self._prompts[(name, version)].to_dict()
                for name in self.names()
                for version in self.versions(name)
            ],
            "evals": [run.to_dict() for run in self._evals],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "PromptRegistry":
        registry = cls()
        for item in data.get("prompts", []):
            registry.register(PromptVersion.from_dict(item))
        for item in data.get("evals", []):
            registry.record_eval(EvalRun.from_dict(item))
        return registry

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "PromptRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
