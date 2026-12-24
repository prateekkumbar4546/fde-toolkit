"""Deployment readiness checklist scorer.

A weighted checklist across the areas that usually decide whether a
GenAI pilot survives contact with production: use case, data, eval,
security and privacy, reliability, observability, cost, and ownership.
Required items that are missing are blockers no matter how high the
weighted score is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

STATUSES = ("done", "partial", "missing", "na")
_STATUS_SCORE = {"done": 1.0, "partial": 0.5, "missing": 0.0}


@dataclass(frozen=True)
class ChecklistItem:
    item_id: str
    category: str
    title: str
    weight: float = 1.0
    required: bool = False
    evidence_hint: str = ""

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError("weight must be positive")


DEFAULT_CHECKLIST: tuple[ChecklistItem, ...] = (
    # Use case and ownership
    ChecklistItem("use_case_owner", "use_case", "Named business owner for the use case", 2, True, "Owner name and team in the pilot plan"),
    ChecklistItem("success_metric", "use_case", "Success metric with a baseline and a target", 2, True, "Baseline number, target number, measurement window"),
    ChecklistItem("user_workflow", "use_case", "Target users and workflow mapped end to end", 1, False, "Workflow diagram or step list"),
    ChecklistItem("human_fallback", "use_case", "Human fallback path when the system is unsure or down", 2, True, "Escalation path and who staffs it"),
    # Data
    ChecklistItem("data_access", "data", "Data access approved by the data owner", 2, True, "Approval record or ticket"),
    ChecklistItem("data_quality", "data", "Data quality profiled (coverage, freshness, duplicates)", 1, False, "Profiling summary with counts"),
    ChecklistItem("data_refresh", "data", "Refresh or ingestion schedule defined and owned", 1, False, "Schedule, owner, failure alert"),
    ChecklistItem("pii_handling", "data", "PII and sensitive data handling reviewed", 2, True, "Review note: what is sent to the model and what is not"),
    # Eval
    ChecklistItem("eval_set", "eval", "Eval set built from real or realistic cases", 2, True, "Dataset location, size, how cases were chosen"),
    ChecklistItem("eval_thresholds", "eval", "Pass thresholds set before launch", 2, True, "Threshold per metric, agreed with the owner"),
    ChecklistItem("regression_gate", "eval", "Prompt and model changes run the eval before release", 1, False, "CI job or release step that runs the eval"),
    ChecklistItem("failure_review", "eval", "Failure cases reviewed with domain experts", 1, False, "Review notes with the top failure modes"),
    # Security and privacy
    ChecklistItem("authn_authz", "security", "Authentication and per-user authorization enforced", 2, True, "How identity reaches retrieval and tools"),
    ChecklistItem("secrets", "security", "Secrets in a managed store, none in code or prompts", 2, True, "Secret store name, rotation owner"),
    ChecklistItem("prompt_injection", "security", "Prompt injection and data exfiltration tested", 1, False, "Test cases and results"),
    ChecklistItem("data_retention", "security", "Retention and deletion policy for prompts and logs", 1, False, "Retention period and deletion path"),
    # Reliability
    ChecklistItem("timeouts_retries", "reliability", "Timeouts, retries, and rate-limit handling in place", 1, False, "Config values and retry policy"),
    ChecklistItem("rollback", "reliability", "Rollback plan for prompt, model, and index changes", 2, True, "One-step rollback, tested at least once"),
    ChecklistItem("load_test", "reliability", "Load tested at expected peak volume", 1, False, "Peak assumption and test result"),
    ChecklistItem("vendor_fallback", "reliability", "Plan for model provider outage or deprecation", 1, False, "Fallback model or degraded mode"),
    # Observability
    ChecklistItem("tracing", "observability", "Traces capture model, prompt version, latency, cost", 2, True, "Sample trace with all fields present"),
    ChecklistItem("alerts", "observability", "Alerts on error rate, latency, and cost spikes", 1, False, "Alert rules and on-call owner"),
    ChecklistItem("feedback_loop", "observability", "User feedback captured and routed to eval set", 1, False, "Feedback control and triage owner"),
    # Cost
    ChecklistItem("cost_model", "cost", "Cost per request and monthly estimate at peak", 1, False, "Estimate with token and volume assumptions"),
    ChecklistItem("budget_alert", "cost", "Budget cap or alert agreed with the owner", 1, False, "Cap value and who gets paged"),
    # Support and handoff
    ChecklistItem("runbook", "support", "Runbook for common failures", 1, False, "Runbook link, tested by someone else"),
    ChecklistItem("training", "support", "Users trained, with known limitations stated", 1, False, "Training material and session record"),
    ChecklistItem("handoff_owner", "support", "Long-term owner after the deployment team leaves", 2, True, "Named team, not a named hero"),
)


def score_readiness(
    answers: Mapping[str, str],
    checklist: Sequence[ChecklistItem] = DEFAULT_CHECKLIST,
    ready_threshold: float = 0.85,
    conditional_threshold: float = 0.65,
) -> dict:
    """Score checklist answers.

    ``answers`` maps item id to one of ``done``, ``partial``, ``missing``,
    or ``na``. Items with no answer count as missing, so an untouched
    checklist scores zero instead of looking complete. ``na`` items are
    excluded from the denominator, but a required item marked ``na`` is
    still reported so the decision is visible.
    """
    if not 0 <= conditional_threshold <= ready_threshold <= 1:
        raise ValueError("thresholds must satisfy 0 <= conditional <= ready <= 1")
    known = {item.item_id: item for item in checklist}
    unknown = sorted(set(answers) - set(known))
    if unknown:
        raise ValueError(f"unknown checklist items: {', '.join(unknown)}")
    for item_id, status in answers.items():
        if status not in STATUSES:
            raise ValueError(
                f"status for {item_id!r} must be one of {STATUSES}, got {status!r}"
            )

    total_weight = 0.0
    earned = 0.0
    categories: dict[str, dict[str, float]] = {}
    blockers: list[dict] = []
    gaps: list[dict] = []
    required_na: list[str] = []
    counts = {status: 0 for status in STATUSES}

    for item in checklist:
        status = answers.get(item.item_id, "missing")
        counts[status] += 1
        bucket = categories.setdefault(
            item.category, {"earned": 0.0, "possible": 0.0}
        )
        if status == "na":
            if item.required:
                required_na.append(item.item_id)
            continue
        total_weight += item.weight
        gained = item.weight * _STATUS_SCORE[status]
        earned += gained
        bucket["earned"] += gained
        bucket["possible"] += item.weight
        if status != "done":
            gap = {
                "item_id": item.item_id,
                "category": item.category,
                "title": item.title,
                "status": status,
                "required": item.required,
                "weight": item.weight,
                "evidence_hint": item.evidence_hint,
            }
            gaps.append(gap)
            if item.required and status == "missing":
                blockers.append(gap)

    score = earned / total_weight if total_weight else 0.0
    if blockers or score < conditional_threshold:
        verdict = "not_ready"
    elif score >= ready_threshold:
        verdict = "ready"
    else:
        verdict = "conditional"

    gaps.sort(key=lambda g: (not g["required"], -g["weight"], g["item_id"]))
    return {
        "score": round(score, 6),
        "verdict": verdict,
        "ready_threshold": ready_threshold,
        "conditional_threshold": conditional_threshold,
        "counts": counts,
        "n_items": len(checklist),
        "category_scores": {
            name: (round(v["earned"] / v["possible"], 6) if v["possible"] else None)
            for name, v in sorted(categories.items())
        },
        "blockers": blockers,
        "required_marked_na": required_na,
        "gaps": gaps,
    }


def format_readiness(result: Mapping) -> str:
    """Plain text rendering of a readiness result."""
    lines = [
        f"readiness score: {result['score']:.0%}  verdict: {result['verdict']}",
        (
            "counts: "
            + ", ".join(f"{k}={v}" for k, v in result["counts"].items())
        ),
        "by category:",
    ]
    for name, score in result["category_scores"].items():
        rendered = "n/a" if score is None else f"{score:.0%}"
        lines.append(f"  {name}: {rendered}")
    if result["blockers"]:
        lines.append("blockers (required and missing):")
        for gap in result["blockers"]:
            lines.append(f"  - [{gap['category']}] {gap['title']}")
    if result["required_marked_na"]:
        lines.append(
            "required items marked na (decision should be recorded): "
            + ", ".join(result["required_marked_na"])
        )
    remaining = [g for g in result["gaps"] if g not in result["blockers"]]
    if remaining:
        lines.append("other gaps:")
        for gap in remaining:
            lines.append(
                f"  - [{gap['category']}] {gap['title']} ({gap['status']})"
            )
    return "\n".join(lines)


def checklist_as_markdown(
    checklist: Sequence[ChecklistItem] = DEFAULT_CHECKLIST,
) -> str:
    """Render the checklist as a Markdown table for a project doc."""
    lines = [
        "| Item | Category | Required | Weight | Evidence to show |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in checklist:
        lines.append(
            f"| {item.title} (`{item.item_id}`) | {item.category} | "
            f"{'yes' if item.required else 'no'} | {item.weight:g} | "
            f"{item.evidence_hint} |"
        )
    return "\n".join(lines) + "\n"
