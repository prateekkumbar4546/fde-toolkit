"""Command line interface.

Run ``fde-toolkit demo`` for a full tour on synthetic data, or use the
individual subcommands against real files: a RAG eval JSON file, a
traces JSONL file, a readiness answers JSON file, a prompt registry
JSON file, a deployment gate config JSON file, a canary rollout config
JSON file, a shadow comparison config JSON file, an inference
budget config JSON file, a checkpoint promotion config JSON file,
a prompt promotion config JSON file, an SLO burn config JSON file,
an embedding promotion config JSON file, a rollback readiness
config JSON file, a flag readiness config JSON file, a tokenizer
pinning config JSON file, a quantization promotion config JSON
file, an adapter promotion config JSON file, a speculative
decoding promotion config JSON file, a prompt cache promotion
config JSON file, a scheduler promotion config JSON file, a
calibration promotion config JSON file, a routing promotion
config JSON file, a context promotion config JSON file, and
the Markdown templates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .evidence import (
    build_evidence_bundle,
    format_evidence_bundle,
    format_evidence_verification,
    load_evidence_bundle,
    verify_evidence_bundle,
    write_evidence_bundle,
)
from .canary import evaluate_canary, format_canary
from .checkpoint_gate import (
    evaluate_checkpoint_promotion,
    format_checkpoint_gate,
)
from .inference_budget import evaluate_inference_budget, format_inference_budget
from .prompt_gate import (
    build_prompt_gate_bundle,
    evaluate_prompt_promotion,
    format_prompt_gate,
    format_prompt_gate_bundle,
    format_prompt_gate_verification,
    verify_prompt_gate_bundle,
)
from .shadow import evaluate_shadow, format_shadow
from .slo_burn import evaluate_slo_burn, format_slo_burn
from .embedding_gate import (
    evaluate_embedding_promotion,
    format_embedding_gate,
)
from .rollback_gate import (
    evaluate_rollback_readiness,
    format_rollback_readiness,
)
from .flag_gate import evaluate_flag_readiness, format_flag_readiness
from .tokenizer_gate import (
    evaluate_tokenizer_pinning,
    format_tokenizer_pinning,
)
from .quantization_gate import (
    evaluate_quantization_promotion,
    format_quantization_gate,
)
from .adapter_gate import (
    evaluate_adapter_promotion,
    format_adapter_gate,
)
from .speculative_gate import (
    evaluate_speculative_promotion,
    format_speculative_gate,
)
from .prompt_cache_gate import (
    evaluate_prompt_cache_promotion,
    format_prompt_cache_gate,
)
from .scheduler_gate import (
    evaluate_scheduler_promotion,
    format_scheduler_gate,
)
from .calibration_gate import (
    evaluate_calibration_promotion,
    format_calibration_gate,
)
from .routing_gate import (
    evaluate_routing_promotion,
    format_routing_gate,
)
from .context_gate import (
    evaluate_context_promotion,
    format_context_gate,
)
from .gate import evaluate_gate, format_gate
from .prompt_registry import PromptRegistry
from .rag_eval import RagCase, evaluate_rag_dataset
from .readiness import checklist_as_markdown, format_readiness, score_readiness
from .synthetic import (
    SYNTHETIC_INFERENCE_PRICING,
    SYNTHETIC_LABEL,
    SYNTHETIC_PRICING,
    synthetic_rag_cases,
    synthetic_readiness_answers,
    synthetic_canary_signals,
    synthetic_checkpoint_gate_inputs,
    synthetic_inference_records,
    synthetic_inference_thresholds,
    synthetic_prompt_gate_inputs,
    synthetic_shadow_pairs,
    synthetic_slo_burn_inputs,
    synthetic_embedding_gate_inputs,
    synthetic_flag_gate_inputs,
    synthetic_rollback_gate_inputs,
    synthetic_tokenizer_gate_inputs,
    synthetic_quantization_gate_inputs,
    synthetic_adapter_gate_inputs,
    synthetic_speculative_gate_inputs,
    synthetic_prompt_cache_gate_inputs,
    synthetic_scheduler_gate_inputs,
    synthetic_calibration_gate_inputs,
    synthetic_routing_gate_inputs,
    synthetic_context_gate_inputs,
    synthetic_registry,
    synthetic_traces,
)
from .templates import list_templates, load_template, render_template
from .traces import format_summary, load_traces_jsonl, summarize_traces


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def run_demo(as_json: bool = False) -> dict:
    """Run every module on synthetic data and return the report."""
    rag = evaluate_rag_dataset(synthetic_rag_cases())
    registry = synthetic_registry()
    comparison = registry.compare_versions(
        "support-answer", "1.0.0", "1.1.0", tolerance=0.01
    )
    traces = summarize_traces(
        synthetic_traces(),
        group_by=("model", "prompt"),
        pricing=SYNTHETIC_PRICING,
    )
    readiness = score_readiness(synthetic_readiness_answers())
    gate = evaluate_gate(readiness=readiness, traces=traces, rag=rag)
    bundle = build_evidence_bundle(
        readiness=readiness, traces=traces, rag=rag,
        metadata={"environment": "synthetic-demo"},
    )
    bundle_check = verify_evidence_bundle(bundle)
    canary = evaluate_canary(**synthetic_canary_signals())
    shadow = evaluate_shadow(pairs=synthetic_shadow_pairs())
    inference_budget = evaluate_inference_budget(
        synthetic_inference_records(),
        synthetic_inference_thresholds(),
        SYNTHETIC_INFERENCE_PRICING,
    )
    checkpoint_gate = evaluate_checkpoint_promotion(
        **synthetic_checkpoint_gate_inputs())
    prompt_gate_inputs = synthetic_prompt_gate_inputs()
    prompt_gate = evaluate_prompt_promotion(**prompt_gate_inputs)
    prompt_gate_bundle = build_prompt_gate_bundle(
        **prompt_gate_inputs,
        metadata={"environment": "synthetic-demo"},
    )
    prompt_gate_bundle_check = verify_prompt_gate_bundle(
        prompt_gate_bundle)
    slo_burn = evaluate_slo_burn(**synthetic_slo_burn_inputs())
    embedding_gate = evaluate_embedding_promotion(
        **synthetic_embedding_gate_inputs())
    rollback_gate = evaluate_rollback_readiness(
        **synthetic_rollback_gate_inputs())
    flag_gate = evaluate_flag_readiness(
        **synthetic_flag_gate_inputs())
    tokenizer_gate = evaluate_tokenizer_pinning(
        **synthetic_tokenizer_gate_inputs())
    quantization_gate = evaluate_quantization_promotion(
        **synthetic_quantization_gate_inputs())
    adapter_gate = evaluate_adapter_promotion(
        **synthetic_adapter_gate_inputs())
    speculative_gate = evaluate_speculative_promotion(
        **synthetic_speculative_gate_inputs())
    prompt_cache_gate = evaluate_prompt_cache_promotion(
        **synthetic_prompt_cache_gate_inputs())
    scheduler_gate = evaluate_scheduler_promotion(
        **synthetic_scheduler_gate_inputs())
    calibration_gate = evaluate_calibration_promotion(
        **synthetic_calibration_gate_inputs())
    routing_gate = evaluate_routing_promotion(
        **synthetic_routing_gate_inputs())
    context_gate = evaluate_context_promotion(
        **synthetic_context_gate_inputs())
    report = {
        "data_label": SYNTHETIC_LABEL,
        "rag_eval": {
            key: value for key, value in rag.items() if key != "per_case"
        },
        "prompt_eval_comparison": comparison,
        "trace_summary": traces,
        "readiness": readiness,
        "deployment_gate": gate,
        "evidence_bundle": {
            "verdict": bundle["gate"]["verdict"],
            "valid": bundle_check["valid"],
            "signed": bundle_check["signed"],
            "bundle_digest": bundle["digests"]["bundle"],
        },
        "canary_rollout": canary,
        "shadow_comparison": shadow,
        "inference_budget": inference_budget,
        "checkpoint_gate": checkpoint_gate,
        "prompt_gate": prompt_gate,
        "prompt_gate_bundle": {
            "verdict": prompt_gate_bundle["report"]["verdict"],
            "valid": prompt_gate_bundle_check["valid"],
            "signed": prompt_gate_bundle_check["signed"],
            "bundle_digest": prompt_gate_bundle["digests"]["bundle"],
        },
        "slo_burn": slo_burn,
        "embedding_gate": embedding_gate,
        "rollback_gate": rollback_gate,
        "flag_gate": flag_gate,
        "tokenizer_gate": tokenizer_gate,
        "quantization_gate": quantization_gate,
        "adapter_gate": adapter_gate,
        "speculative_gate": speculative_gate,
        "prompt_cache_gate": prompt_cache_gate,
        "scheduler_gate": scheduler_gate,
        "calibration_gate": calibration_gate,
        "routing_gate": routing_gate,
        "context_gate": context_gate,
        "templates": [row["name"] for row in list_templates()],
    }
    if as_json:
        _print_json(report)
        return report

    print(SYNTHETIC_LABEL)
    print()
    print("== RAG eval (synthetic cases) ==")
    retrieval = rag["retrieval"]
    print(f"cases: {rag['n_cases']}  MRR: {retrieval['mrr']:.3f}")
    for k, value in retrieval["recall_at_k"].items():
        print(f"  recall@{k}: {value:.3f}")
    print(f"mean faithfulness score: {rag['mean_faithfulness_score']:.3f}")
    print(f"mean citation coverage: {rag['mean_citation_coverage']:.3f}")
    print(f"mean citation validity: {rag['mean_citation_validity']:.3f}")
    print(
        "cases with unsupported numbers: "
        f"{rag['cases_with_unsupported_numbers']} (planted in the synthetic set)"
    )
    print(
        "cases with invalid citations: "
        f"{rag['cases_with_invalid_citations']} (planted in the synthetic set)"
    )
    print()
    print("== Prompt eval comparison (synthetic) ==")
    print(
        f"{comparison['baseline']} -> {comparison['candidate']}: "
        f"verdict {comparison['verdict']}"
    )
    for row in comparison["metrics"]:
        print(
            f"  {row['metric']}: {row['baseline']} -> {row['candidate']} "
            f"({row['status']})"
        )
    print()
    print("== Trace summary (synthetic traces) ==")
    print(format_summary(traces))
    print()
    print("== Deployment readiness (synthetic answers) ==")
    print(format_readiness(readiness))
    print()
    print("== Deployment gate (synthetic signals) ==")
    print(format_gate(gate))
    print("The synthetic set plants a readiness blocker and a weak")
    print("faithfulness case, so the gate fails. That is the point:")
    print("missing or weak evidence never reads as a pass.")
    print()
    print("== Evidence bundle (synthetic signals) ==")
    print(format_evidence_bundle(bundle))
    print(f"  verification: {'valid' if bundle_check['valid'] else 'INVALID'}")
    print()
    print("== Canary rollout (synthetic baseline and canary) ==")
    print(format_canary(canary))
    print("The synthetic canary is slightly better on every guardrail,")
    print("so it promotes. Missing or undersized evidence would hold.")
    print()
    print("== Shadow comparison (synthetic paired records) ==")
    print(format_shadow(shadow))
    print("The synthetic candidate is non-inferior on every paired")
    print("guardrail, so it advances. An interval straddling a margin")
    print("would hold for more shadow traffic instead of guessing.")
    print()
    print("== Inference budget gate (synthetic candidate records) ==")
    print(format_inference_budget(inference_budget))
    print("The synthetic candidate clears every budget with its whole")
    print("interval inside it. An interval straddling a budget would")
    print("hold for more records instead of guessing.")
    print()
    print("== Checkpoint promotion gate (synthetic fine-tune) ==")
    print(format_checkpoint_gate(checkpoint_gate))
    print("The synthetic checkpoint improves on every slice with a")
    print("clean lineage and no leaked eval records, so it promotes.")
    print("A leaked eval case or a collapsing slice would reject it.")
    print()
    print("== Prompt promotion gate (synthetic prompt version) ==")
    print(format_prompt_gate(prompt_gate))
    print(format_prompt_gate_bundle(prompt_gate_bundle))
    print(
        "  verification: "
        f"{'valid' if prompt_gate_bundle_check['valid'] else 'INVALID'}")
    print("The synthetic candidate clears every suite within the")
    print("tolerance, with evidence pinned to its version and the")
    print("incumbent recorded as the rollback target, so it promotes.")
    print("Evidence from an older edit, or no rollback target,")
    print("would hold it instead.")
    print()
    print("== SLO burn gate (synthetic windows) ==")
    print(format_slo_burn(slo_burn))
    print("The synthetic windows burn below the slow threshold on")
    print("their whole intervals, so the verdict is within budget.")
    print("A straddling interval would hold instead of guessing.")
    print()
    print("== Embedding promotion gate (synthetic index) ==")
    print(format_embedding_gate(embedding_gate))
    print("The synthetic candidate moves to a new embedding model")
    print("at a larger dimension with writer and reader in")
    print("agreement, backfill nearly complete, and recall ahead")
    print("on both suites, so it promotes. A reader still on the")
    print("incumbent model would reject it.")
    print()
    print("== Rollback readiness gate (synthetic rehearsal ledger) ==")
    print(format_rollback_readiness(rollback_gate))
    print("Six pinned rehearsals restore the incumbent from the")
    print("candidate inside the restore budget with smoke checks")
    print("passing, so the verdict is ready. A deleted target, an")
    print("uncompensated irreversible change, or a latest failed")
    print("rehearsal would read not ready instead.")
    print()
    print("== Flag readiness gate (synthetic drill ledger) ==")
    print(format_flag_readiness(flag_gate))
    print("Six pinned drills flip the flag to the safe state inside")
    print("the propagation budget with every surface verified, so")
    print("the verdict is ready. A startup-only surface, a long")
    print("cache, or a non-safe fallback would read not ready.")
    print()
    print("== Tokenizer pinning gate (synthetic probe ledger) ==")
    print(format_tokenizer_pinning(tokenizer_gate))
    print("Six pinned probes tokenize the golden prompts on every")
    print("declared surface with the observed digest, end of")
    print("sequence id, and vocabulary matching the identity, so")
    print("the verdict is ready. A floating tokenizer revision, a")
    print("template digest disagreement, or a golden digest")
    print("mismatch would read not ready instead.")
    print()
    print("== Quantization promotion gate (synthetic paired records) ==")
    print(format_quantization_gate(quantization_gate))
    print("Sixty paired synthetic records put the int4 candidate")
    print("inside the quality margin on every slice with lower")
    print("latency, near-equal output length, size arithmetic")
    print("matching the bit width, and calibration disjoint from")
    print("the eval cases, so it promotes. Calibration leakage, a")
    print("collapsing slice, or a size label the bytes do not")
    print("support would reject it instead.")
    print()
    print("== Adapter promotion gate (synthetic paired records) ==")
    print(format_adapter_gate(adapter_gate))
    print("Sixty paired synthetic records put the rank 16")
    print("candidate inside the quality margin on every slice")
    print("with two percent latency overhead, size arithmetic")
    print("matching the trainable parameter count, training")
    print("records disjoint from the eval cases, and both")
    print("surfaces able to load the rank inside their slot and")
    print("memory budgets, so it promotes. A rank past a surface")
    print("maximum, training leakage, or a scale the alpha and")
    print("rank do not imply would reject it instead.")
    print()
    print("== Speculative decoding gate (synthetic paired records) ==")
    print(format_speculative_gate(speculative_gate))
    print("Sixty paired synthetic records put the candidate")
    print("draft at 72 percent of the incumbent pairing latency")
    print("with acceptance counts matching the speculation")
    print("arithmetic, vocabulary and context matching the")
    print("target, rejection sampling verification, and both")
    print("surfaces inside their draft length and memory")
    print("limits, so it promotes. An unverified pairing, a")
    print("vocabulary mismatch, or acceptance counts that")
    print("cannot describe the run would reject it instead.")
    print()
    print("== Prompt cache gate (synthetic paired records) ==")
    print(format_prompt_cache_gate(prompt_cache_gate))
    print("Sixty paired synthetic records read most of the")
    print("candidate prefix from cache inside its namespace and")
    print("time to live, with token accounting matching the")
    print("block aligned cacheable prefix and input cost")
    print("matching the stated prices, so it promotes. A shared")
    print("cache across tenants, cached tokens past the block")
    print("aligned prefix, or a declared cost the token counts")
    print("do not support would reject it instead.")
    print()
    print("== Scheduler gate (synthetic paired records) ==")
    print(format_scheduler_gate(scheduler_gate))
    print("Sixty paired synthetic records run the candidate")
    print("configuration at 125 percent of the incumbent")
    print("throughput with lower latency, time to first token,")
    print("and queue wait, peak measurements inside every cap,")
    print("and KV capacity matching the memory arithmetic, so it")
    print("promotes. A token budget below the sequence cap, a")
    print("declared capacity the bytes do not support, or a slice")
    print("starved to buy the average would reject it instead.")
    print()
    print("== Calibration gate (synthetic paired records) ==")
    print(format_calibration_gate(calibration_gate))
    print("Six hundred paired synthetic records put the")
    print("temperature scaled candidate at an ECE of 0.005")
    print("against 0.080 for the uncalibrated incumbent, with")
    print("declared numbers recomputing from the records and")
    print("the fit disjoint from the eval cases, so it")
    print("promotes. A fit on the eval cases, a headline ECE")
    print("the records do not support, or a slice left")
    print("overconfident would reject it instead.")
    print()
    print("== Routing gate (synthetic paired batch records) ==")
    print(format_routing_gate(routing_gate))
    print("Sixty paired synthetic batch records spread assignments")
    print("near evenly over 32 experts with no dropped assignments,")
    print("declared capacity and parameter arithmetic matching the")
    print("configuration, and both surfaces able to place the")
    print("experts inside device memory, so it promotes. A hot")
    print("expert past capacity, dead experts, or a declared")
    print("capacity the arithmetic does not support would reject")
    print("it instead.")
    print()
    print("== Context gate (synthetic short and long records) ==")
    print(format_context_gate(context_gate))
    print("Forty five short synthetic records show a small quality")
    print("gain inside the incumbent window and forty five long")
    print("records reach near the far end of the candidate window")
    print("with bucket scores easing toward the far end, cache")
    print("arithmetic matching the architecture, and both surfaces")
    print("able to hold their planned concurrency, so it promotes.")
    print("A scaling factor that does not match the extension, a")
    print("far bucket collapse, or silent truncation would reject")
    print("it instead.")
    print()
    print("== Templates ==")
    for name in report["templates"]:
        print(f"  {name}")
    return report


def _cmd_demo(args: argparse.Namespace) -> int:
    run_demo(as_json=args.json)
    return 0


def _cmd_rag_eval(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
    cases = [
        RagCase(
            case_id=str(item.get("case_id", index)),
            question=item.get("question", ""),
            answer=item.get("answer", ""),
            retrieved_ids=list(item.get("retrieved_ids", [])),
            relevant_ids=list(item.get("relevant_ids", [])),
            contexts=list(item.get("contexts", [])),
            source_ids=list(item.get("source_ids", [])),
        )
        for index, item in enumerate(raw)
    ]
    report = evaluate_rag_dataset(cases)
    if args.json:
        _print_json(report)
    else:
        retrieval = report["retrieval"]
        print(f"cases: {report['n_cases']}  MRR: {retrieval['mrr']:.3f}")
        for k, value in retrieval["recall_at_k"].items():
            print(f"  recall@{k}: {value:.3f}")
        print(f"mean faithfulness score: {report['mean_faithfulness_score']:.3f}")
        print(f"mean citation coverage: {report['mean_citation_coverage']:.3f}")
        print(f"mean citation validity: {report['mean_citation_validity']:.3f}")
    return 0


def _cmd_traces(args: argparse.Namespace) -> int:
    traces = load_traces_jsonl(args.file)
    pricing = None
    if args.pricing:
        pricing = json.loads(Path(args.pricing).read_text(encoding="utf-8"))
    summary = summarize_traces(
        traces, group_by=tuple(args.group_by.split(",")), pricing=pricing
    )
    if args.json:
        _print_json(summary)
    else:
        print(format_summary(summary))
    return 0


def _cmd_readiness(args: argparse.Namespace) -> int:
    if args.checklist:
        print(checklist_as_markdown(), end="")
        return 0
    answers = json.loads(Path(args.file).read_text(encoding="utf-8"))
    result = score_readiness(answers)
    if args.json:
        _print_json(result)
    else:
        print(format_readiness(result))
    # Exit code 2 signals "not ready" so scripts and CI can gate on it.
    return 0 if result["verdict"] != "not_ready" else 2


def _cmd_prompts(args: argparse.Namespace) -> int:
    registry = PromptRegistry.load(args.registry)
    if args.action == "list":
        if args.json:
            _print_json(registry.list_prompts())
        else:
            for row in registry.list_prompts():
                print(
                    f"{row['name']}@{row['version']} "
                    f"hash={row['content_hash']} "
                    f"variables={','.join(row['variables']) or '-'}"
                )
        return 0
    if args.action == "compare":
        result = registry.compare_versions(
            args.name, args.baseline, args.candidate,
            tolerance=args.tolerance, min_cases=args.min_cases,
        )
        if args.json:
            _print_json(result)
        else:
            print(
                f"{result['baseline']} -> {result['candidate']}: "
                f"verdict {result['verdict']}"
            )
            for row in result["metrics"]:
                print(
                    f"  {row['metric']}: {row['baseline']} -> "
                    f"{row['candidate']} ({row['status']})"
                )
        return 0 if result["verdict"] != "regression" else 2
    if args.action == "diff":
        print(registry.diff(args.name, args.baseline, args.candidate))
        return 0
    raise AssertionError(args.action)


def _load_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("gate config must be a JSON object")
    known = {"readiness", "traces", "trace_summary", "rag", "rag_eval",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(f"unknown gate config keys: {', '.join(unknown)}")
    return {
        "readiness": config.get("readiness"),
        "traces": config.get("traces", config.get("trace_summary")),
        "rag": config.get("rag", config.get("rag_eval")),
        "thresholds": config.get("thresholds"),
    }


def _load_canary_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("canary config must be a JSON object")
    known = {"baseline", "canary", "baseline_traces", "canary_traces",
             "baseline_rag", "canary_rag", "thresholds", "_label",
             "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown canary config keys: {', '.join(unknown)}")

    def side(name: str) -> dict:
        section = config.get(name)
        if section is None:
            section = {}
        if not isinstance(section, dict):
            raise ValueError(f"canary config {name} must be a JSON object")
        merged = dict(section)
        if f"{name}_traces" in config:
            merged.setdefault("traces", config[f"{name}_traces"])
        if f"{name}_rag" in config:
            merged.setdefault("rag", config[f"{name}_rag"])
        return merged

    return {
        "baseline": side("baseline"),
        "canary": side("canary"),
        "thresholds": config.get("thresholds"),
    }


def _cmd_canary(args: argparse.Namespace) -> int:
    report = evaluate_canary(**_load_canary_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_canary(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 roll back.
    return {"promote": 0, "hold": 2, "rollback": 3}[report["verdict"]]


def _load_slo_burn_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("SLO burn config must be a JSON object")
    known = {"windows", "thresholds", "budget_remaining_fraction",
             "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown SLO burn config keys: {', '.join(unknown)}")
    if "windows" in config and not isinstance(config["windows"], list):
        raise ValueError("SLO burn config windows must be a JSON list")
    if "thresholds" in config \
            and not isinstance(config["thresholds"], dict):
        raise ValueError("SLO burn config thresholds must be a JSON object")
    return {
        "windows": config.get("windows"),
        "thresholds": config.get("thresholds"),
        "budget_remaining_fraction":
            config.get("budget_remaining_fraction"),
    }


def _cmd_slo_burn(args: argparse.Namespace) -> int:
    report = evaluate_slo_burn(**_load_slo_burn_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_slo_burn(report))
    # Exit codes let CI tell the three verdicts apart: 0 within
    # budget, 2 hold, 3 alert.
    return {"within_budget": 0, "hold": 2, "alert": 3}[report["verdict"]]


def _load_embedding_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("embedding gate config must be a JSON object")
    known = {"candidate", "incumbent", "writer", "reader",
             "recall_evidence", "coverage", "probe_vectors",
             "rollback", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown embedding gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "incumbent", "writer", "reader",
                "coverage", "rollback", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"embedding gate config {key} must be a JSON object")
    if config.get("probe_vectors") is not None \
            and not isinstance(config["probe_vectors"], list):
        raise ValueError(
            "embedding gate config probe_vectors must be a JSON list")
    if config.get("recall_evidence") is not None and not isinstance(
            config["recall_evidence"], (dict, list)):
        raise ValueError(
            "embedding gate config recall_evidence must be a JSON "
            "object with a suites list, or a list of suite records")
    return {key: config.get(key) for key in (
        "candidate", "incumbent", "writer", "reader",
        "recall_evidence", "coverage", "probe_vectors", "rollback",
        "thresholds")}


def _cmd_embedding_gate(args: argparse.Namespace) -> int:
    report = evaluate_embedding_promotion(
        **_load_embedding_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_embedding_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_rollback_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("rollback gate config must be a JSON object")
    known = {"candidate", "incumbent", "rollback_target",
             "state_changes", "rehearsals", "evaluated_at",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown rollback gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "incumbent", "rollback_target",
                "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"rollback gate config {key} must be a JSON object")
    for key in ("state_changes", "rehearsals"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"rollback gate config {key} must be a JSON list")
    return {key: config.get(key) for key in (
        "candidate", "incumbent", "rollback_target",
        "state_changes", "rehearsals", "evaluated_at",
        "thresholds")}


def _cmd_rollback_gate(args: argparse.Namespace) -> int:
    report = evaluate_rollback_readiness(
        **_load_rollback_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_rollback_readiness(report))
    # Exit codes let CI tell the three verdicts apart: 0 ready,
    # 2 hold, 3 not ready.
    return {"ready": 0, "hold": 2, "not_ready": 3}[report["verdict"]]


def _load_flag_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("flag gate config must be a JSON object")
    known = {"flag", "surfaces", "drills", "evaluated_at",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown flag gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("flag", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"flag gate config {key} must be a JSON object")
    for key in ("surfaces", "drills"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"flag gate config {key} must be a JSON list")
    return {key: config.get(key) for key in (
        "flag", "surfaces", "drills", "evaluated_at", "thresholds")}


def _cmd_flag_gate(args: argparse.Namespace) -> int:
    report = evaluate_flag_readiness(
        **_load_flag_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_flag_readiness(report))
    # Exit codes let CI tell the three verdicts apart: 0 ready,
    # 2 hold, 3 not ready.
    return {"ready": 0, "hold": 2, "not_ready": 3}[report["verdict"]]


def _load_tokenizer_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("tokenizer gate config must be a JSON object")
    known = {"model", "surfaces", "probes", "evaluated_at",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown tokenizer gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("model", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"tokenizer gate config {key} must be a JSON object")
    for key in ("surfaces", "probes"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"tokenizer gate config {key} must be a JSON list")
    return {key: config.get(key) for key in (
        "model", "surfaces", "probes", "evaluated_at", "thresholds")}


def _cmd_tokenizer_gate(args: argparse.Namespace) -> int:
    report = evaluate_tokenizer_pinning(
        **_load_tokenizer_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_tokenizer_pinning(report))
    # Exit codes let CI tell the three verdicts apart: 0 ready,
    # 2 hold, 3 not ready.
    return {"ready": 0, "hold": 2, "not_ready": 3}[report["verdict"]]


def _load_quantization_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("quantization gate config must be a JSON object")
    known = {"candidate", "baseline", "records", "evaluated_at",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown quantization gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"quantization gate config {key} must be a JSON object")
    if config.get("records") is not None \
            and not isinstance(config["records"], list):
        raise ValueError(
            "quantization gate config records must be a JSON list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "records", "evaluated_at",
        "thresholds")}


def _cmd_quantization_gate(args: argparse.Namespace) -> int:
    report = evaluate_quantization_promotion(
        **_load_quantization_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_quantization_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_adapter_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("adapter gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown adapter gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"adapter gate config {key} must be a JSON object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"adapter gate config {key} must be a JSON list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_adapter_gate(args: argparse.Namespace) -> int:
    report = evaluate_adapter_promotion(
        **_load_adapter_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_adapter_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_speculative_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "speculative gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown speculative gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"speculative gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"speculative gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_speculative_gate(args: argparse.Namespace) -> int:
    report = evaluate_speculative_promotion(
        **_load_speculative_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_speculative_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_prompt_cache_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "prompt cache gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown prompt cache gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"prompt cache gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"prompt cache gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_prompt_cache_gate(args: argparse.Namespace) -> int:
    report = evaluate_prompt_cache_promotion(
        **_load_prompt_cache_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_prompt_cache_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_scheduler_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "scheduler gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown scheduler gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"scheduler gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"scheduler gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_scheduler_gate(args: argparse.Namespace) -> int:
    report = evaluate_scheduler_promotion(
        **_load_scheduler_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_scheduler_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_calibration_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "calibration gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown calibration gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"calibration gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"calibration gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_calibration_gate(args: argparse.Namespace) -> int:
    report = evaluate_calibration_promotion(
        **_load_calibration_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_calibration_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_routing_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "routing gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown routing gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"routing gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"routing gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_routing_gate(args: argparse.Namespace) -> int:
    report = evaluate_routing_promotion(
        **_load_routing_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_routing_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_context_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            "context gate config must be a JSON object")
    known = {"candidate", "baseline", "surfaces", "records",
             "evaluated_at", "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown context gate config keys: "
            f"{', '.join(unknown)}")
    for key in ("candidate", "baseline", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"context gate config {key} must be a JSON "
                "object")
    for key in ("surfaces", "records"):
        if config.get(key) is not None \
                and not isinstance(config[key], list):
            raise ValueError(
                f"context gate config {key} must be a JSON "
                "list")
    return {key: config.get(key) for key in (
        "candidate", "baseline", "surfaces", "records",
        "evaluated_at", "thresholds")}


def _cmd_context_gate(args: argparse.Namespace) -> int:
    report = evaluate_context_promotion(
        **_load_context_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_context_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_shadow_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("shadow config must be a JSON object")
    known = {"pairs", "baseline", "candidate", "thresholds", "_label",
             "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown shadow config keys: {', '.join(unknown)}")
    if "pairs" in config and ("baseline" in config
                               or "candidate" in config):
        raise ValueError(
            "shadow config takes either pairs or baseline and "
            "candidate, not both")
    for key in ("pairs", "baseline", "candidate"):
        if key in config and not isinstance(config[key], list):
            raise ValueError(f"shadow config {key} must be a JSON list")
    return {
        "pairs": config.get("pairs"),
        "baseline": config.get("baseline"),
        "candidate": config.get("candidate"),
        "thresholds": config.get("thresholds"),
    }


def _cmd_shadow(args: argparse.Namespace) -> int:
    report = evaluate_shadow(**_load_shadow_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_shadow(report))
    # Exit codes let CI tell the three verdicts apart: 0 advance,
    # 2 hold, 3 reject.
    return {"advance": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_inference_budget_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("inference budget config must be a JSON object")
    known = {"records", "thresholds", "pricing", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown inference budget config keys: {', '.join(unknown)}")
    if "records" in config and not isinstance(config["records"], list):
        raise ValueError("inference budget config records must be a JSON list")
    if "pricing" in config and not isinstance(config["pricing"], dict):
        raise ValueError(
            "inference budget config pricing must be a JSON object")
    return {
        "records": config.get("records"),
        "thresholds": config.get("thresholds"),
        "pricing": config.get("pricing"),
    }


def _cmd_inference_budget(args: argparse.Namespace) -> int:
    report = evaluate_inference_budget(
        **_load_inference_budget_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_inference_budget(report))
    # Exit codes let CI tell the three verdicts apart: 0 within
    # budget, 2 hold, 3 over budget.
    return {"within_budget": 0, "hold": 2,
            "over_budget": 3}[report["verdict"]]


def _load_checkpoint_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("checkpoint gate config must be a JSON object")
    known = {"candidate", "baseline", "scores", "baseline_scores",
             "candidate_scores", "train_records", "eval_records",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown checkpoint gate config keys: "
            f"{', '.join(unknown)}")
    if "scores" in config and ("baseline_scores" in config
                                or "candidate_scores" in config):
        raise ValueError(
            "checkpoint gate config takes either scores or "
            "baseline_scores and candidate_scores, not both")
    for key in ("candidate", "baseline", "thresholds"):
        if key in config and not isinstance(config[key], dict):
            raise ValueError(
                f"checkpoint gate config {key} must be a JSON object")
    for key in ("scores", "baseline_scores", "candidate_scores",
                "train_records", "eval_records"):
        if key in config and not isinstance(config[key], list):
            raise ValueError(
                f"checkpoint gate config {key} must be a JSON list")
    return {
        "candidate": config.get("candidate"),
        "baseline": config.get("baseline"),
        "scores": config.get("scores"),
        "baseline_scores": config.get("baseline_scores"),
        "candidate_scores": config.get("candidate_scores"),
        "train_records": config.get("train_records"),
        "eval_records": config.get("eval_records"),
        "thresholds": config.get("thresholds"),
    }


def _cmd_checkpoint_gate(args: argparse.Namespace) -> int:
    report = evaluate_checkpoint_promotion(
        **_load_checkpoint_gate_config(args.file))
    if args.json:
        _print_json(report)
    else:
        print(format_checkpoint_gate(report))
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _load_prompt_gate_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("prompt gate config must be a JSON object")
    known = {"candidate", "incumbent", "eval_evidence", "rollback",
             "thresholds", "_label", "data_label"}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(
            f"unknown prompt gate config keys: {', '.join(unknown)}")
    for key in ("candidate", "incumbent", "rollback", "thresholds"):
        if config.get(key) is not None \
                and not isinstance(config[key], dict):
            raise ValueError(
                f"prompt gate config {key} must be a JSON object")
    if "eval_evidence" in config and not isinstance(
            config["eval_evidence"], (dict, list)):
        raise ValueError(
            "prompt gate config eval_evidence must be a JSON object "
            "with a suites list, or a list of suite records")
    return {
        "candidate": config.get("candidate"),
        "incumbent": config.get("incumbent"),
        "eval_evidence": config.get("eval_evidence"),
        "rollback": config.get("rollback"),
        "thresholds": config.get("thresholds"),
    }


def _cmd_prompt_gate(args: argparse.Namespace) -> int:
    inputs = _load_prompt_gate_config(args.file)
    report = evaluate_prompt_promotion(**inputs)
    if args.bundle_out:
        bundle = build_prompt_gate_bundle(
            **inputs,
            signing_key=_signing_key(args.signing_key_env),
        )
        write_evidence_bundle(bundle, args.bundle_out)
    if args.json:
        _print_json(report)
    else:
        print(format_prompt_gate(report))
        if args.bundle_out:
            print(f"evidence bundle written to {args.bundle_out}")
    # Exit codes let CI tell the three verdicts apart: 0 promote,
    # 2 hold, 3 reject.
    return {"promote": 0, "hold": 2, "reject": 3}[report["verdict"]]


def _cmd_prompt_gate_verify(args: argparse.Namespace) -> int:
    bundle = load_evidence_bundle(args.file)
    report = verify_prompt_gate_bundle(
        bundle, signing_key=_signing_key(args.signing_key_env))
    if args.json:
        _print_json(report)
    else:
        print(format_prompt_gate_verification(report))
    # Exit code 2 signals "invalid bundle" so CI can gate on it.
    return 0 if report["valid"] else 2


def _signing_key(env_name: str | None) -> str | None:
    """Read a signing key from an environment variable, never argv.

    Keys on the command line land in shell history and process lists.
    """
    if env_name is None:
        return None
    key = os.environ.get(env_name)
    if not key:
        raise ValueError(
            f"environment variable {env_name} is unset or empty; "
            "it must hold the bundle signing key")
    return key


def _cmd_gate(args: argparse.Namespace) -> int:
    signals = _load_gate_config(args.file)
    report = evaluate_gate(**signals)
    if args.bundle_out:
        bundle = build_evidence_bundle(
            **signals,
            signing_key=_signing_key(args.signing_key_env),
        )
        write_evidence_bundle(bundle, args.bundle_out)
    if args.json:
        _print_json(report)
    else:
        print(format_gate(report))
        if args.bundle_out:
            print(f"evidence bundle written to {args.bundle_out}")
    # Exit code 2 signals "no-go" so scripts and CI can gate on it.
    return 0 if report["passed"] else 2


def _cmd_evidence(args: argparse.Namespace) -> int:
    if args.action == "build":
        signals = _load_gate_config(args.file)
        metadata = {}
        for pair in args.metadata or []:
            if "=" not in pair:
                raise ValueError(f"--metadata expects key=value, got {pair!r}")
            key, value = pair.split("=", 1)
            metadata[key] = value
        bundle = build_evidence_bundle(
            **signals,
            metadata=metadata,
            created_at=args.created_at,
            signing_key=_signing_key(args.signing_key_env),
        )
        write_evidence_bundle(bundle, args.out)
        if args.json:
            _print_json(bundle)
        else:
            print(format_evidence_bundle(bundle))
            print(f"written to {args.out}")
        return 0
    bundle = load_evidence_bundle(args.file)
    report = verify_evidence_bundle(
        bundle, signing_key=_signing_key(args.signing_key_env))
    if args.json:
        _print_json(report)
    else:
        print(format_evidence_verification(report))
    # Exit code 2 signals "invalid bundle" so CI can gate on it.
    return 0 if report["valid"] else 2


def _cmd_templates(args: argparse.Namespace) -> int:
    if args.action == "list":
        if args.json:
            _print_json(list_templates())
        else:
            for row in list_templates():
                print(f"{row['name']}: {row['title']}")
        return 0
    values = {}
    for pair in args.set or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        values[key] = value
    text = render_template(args.name, values) if values else load_template(args.name)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fde-toolkit",
        description=(
            "Forward deployed engineer toolkit for GenAI: RAG eval, "
            "prompt registry, trace summaries, readiness scoring, "
            "a deployment gate, a canary rollout decision, a shadow "
            "mode comparison, an inference budget gate, a "
            "checkpoint promotion gate, a prompt and config "
            "promotion gate, an SLO burn gate, an embedding and "
            "index promotion gate, a rollback readiness gate, a "
            "flag readiness gate, a tokenizer pinning gate, a "
            "quantization promotion gate, an adapter promotion "
            "gate, a speculative decoding promotion gate, a "
            "prompt cache promotion gate, and deployment "
            "templates."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run every module on synthetic data")
    demo.add_argument("--json", action="store_true", help="print JSON report")
    demo.set_defaults(func=_cmd_demo)

    rag = sub.add_parser("rag-eval", help="evaluate RAG cases from a JSON file")
    rag.add_argument("file", help="JSON list of cases")
    rag.add_argument("--json", action="store_true")
    rag.set_defaults(func=_cmd_rag_eval)

    traces = sub.add_parser("traces", help="summarise traces from a JSONL file")
    traces.add_argument("file", help="JSON lines trace file")
    traces.add_argument(
        "--group-by", default="model,prompt",
        help="comma separated: model,prompt_name,prompt_version,prompt,operation,status",
    )
    traces.add_argument("--pricing", help="JSON price table, USD per 1M tokens")
    traces.add_argument("--json", action="store_true")
    traces.set_defaults(func=_cmd_traces)

    readiness = sub.add_parser(
        "readiness", help="score deployment readiness answers from a JSON file"
    )
    readiness.add_argument("file", nargs="?", help="JSON object of item id to status")
    readiness.add_argument(
        "--checklist", action="store_true", help="print the checklist as Markdown"
    )
    readiness.add_argument("--json", action="store_true")
    readiness.set_defaults(func=_cmd_readiness)

    prompts = sub.add_parser("prompts", help="inspect a prompt registry JSON file")
    prompts.add_argument("registry", help="registry JSON file")
    prompts.add_argument("action", choices=["list", "compare", "diff"])
    prompts.add_argument("--name", help="prompt name for compare and diff")
    prompts.add_argument("--baseline", help="baseline version")
    prompts.add_argument("--candidate", help="candidate version")
    prompts.add_argument("--tolerance", type=float, default=0.0)
    prompts.add_argument("--min-cases", type=int, default=20)
    prompts.add_argument("--json", action="store_true")
    prompts.set_defaults(func=_cmd_prompts)

    gate = sub.add_parser(
        "gate",
        help="go or no-go verdict from readiness, trace, and RAG signals "
        "in a JSON config (exit code 2 = no-go)",
    )
    gate.add_argument(
        "file",
        help="JSON object with readiness, traces, rag, and optional "
        "thresholds sections",
    )
    gate.add_argument("--json", action="store_true")
    gate.add_argument(
        "--bundle-out",
        help="also write a verifiable evidence bundle to this path",
    )
    gate.add_argument(
        "--signing-key-env",
        help="environment variable holding the bundle signing key",
    )
    gate.set_defaults(func=_cmd_gate)

    canary = sub.add_parser(
        "canary",
        help="promote, hold, or roll back a canary from baseline and "
        "canary trace and RAG signals in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = rollback)",
    )
    canary.add_argument(
        "file",
        help="JSON object with baseline and canary sections (each "
        "with traces and rag) and optional thresholds",
    )
    canary.add_argument("--json", action="store_true")
    canary.set_defaults(func=_cmd_canary)

    shadow = sub.add_parser(
        "shadow",
        help="advance, hold, or reject a shadow candidate from paired "
        "baseline and candidate records in a JSON config "
        "(exit code 0 = advance, 2 = hold, 3 = reject)",
    )
    shadow.add_argument(
        "file",
        help="JSON object with pairs, or baseline and candidate record "
        "lists joined on request_id, plus optional thresholds",
    )
    shadow.add_argument("--json", action="store_true")
    shadow.set_defaults(func=_cmd_shadow)

    inference_budget = sub.add_parser(
        "inference-budget",
        help="within budget, hold, or over budget for a candidate "
        "model from per task records in a JSON config "
        "(exit code 0 = within budget, 2 = hold, 3 = over budget)",
    )
    inference_budget.add_argument(
        "file",
        help="JSON object with a records list, optional thresholds "
        "(the budgets), and an optional pricing table",
    )
    inference_budget.add_argument("--json", action="store_true")
    inference_budget.set_defaults(func=_cmd_inference_budget)

    checkpoint_gate = sub.add_parser(
        "checkpoint-gate",
        help="promote, hold, or reject a fine-tuned checkpoint from "
        "lineage, paired eval scores, and train and eval records in "
        "a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    checkpoint_gate.add_argument(
        "file",
        help="JSON object with candidate lineage, baseline identity, "
        "scores, train_records, eval_records, and optional thresholds",
    )
    checkpoint_gate.add_argument("--json", action="store_true")
    checkpoint_gate.set_defaults(func=_cmd_checkpoint_gate)

    prompt_gate = sub.add_parser(
        "prompt-gate",
        help="promote, hold, or reject a prompt or config version "
        "from candidate and incumbent identity, pinned eval "
        "evidence, and a rollback target in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    prompt_gate.add_argument(
        "file",
        help="JSON object with candidate, incumbent, eval_evidence, "
        "rollback, and optional thresholds",
    )
    prompt_gate.add_argument("--json", action="store_true")
    prompt_gate.add_argument(
        "--bundle-out",
        help="also write a verifiable evidence bundle to this path",
    )
    prompt_gate.add_argument(
        "--signing-key-env",
        help="environment variable holding the bundle signing key",
    )
    prompt_gate.set_defaults(func=_cmd_prompt_gate)

    prompt_gate_verify = sub.add_parser(
        "prompt-gate-verify",
        help="verify a prompt gate evidence bundle "
        "(exit code 2 = invalid)",
    )
    prompt_gate_verify.add_argument(
        "file", help="bundle JSON written by prompt-gate --bundle-out")
    prompt_gate_verify.add_argument(
        "--signing-key-env",
        help="environment variable holding the bundle signing key; "
        "the key itself never goes on the command line",
    )
    prompt_gate_verify.add_argument("--json", action="store_true")
    prompt_gate_verify.set_defaults(func=_cmd_prompt_gate_verify)

    slo_burn = sub.add_parser(
        "slo-burn",
        help="within budget, hold, or alert from SLO burn windows "
        "in a JSON config "
        "(exit code 0 = within budget, 2 = hold, 3 = alert)",
    )
    slo_burn.add_argument(
        "file",
        help="JSON object with windows, optional thresholds, and "
        "optional budget_remaining_fraction",
    )
    slo_burn.add_argument("--json", action="store_true")
    slo_burn.set_defaults(func=_cmd_slo_burn)

    embedding_gate = sub.add_parser(
        "embedding-gate",
        help="promote, hold, or reject a candidate embedding index "
        "from writer and reader agreement, backfill coverage, "
        "probe vectors, and pinned recall evidence in a JSON "
        "config (exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    embedding_gate.add_argument(
        "file",
        help="JSON object with candidate, incumbent, writer, "
        "reader, recall_evidence, coverage, probe_vectors, "
        "rollback, and optional thresholds",
    )
    embedding_gate.add_argument("--json", action="store_true")
    embedding_gate.set_defaults(func=_cmd_embedding_gate)

    rollback_gate = sub.add_parser(
        "rollback-gate",
        help="ready, hold, or not ready for a recorded rollback "
        "from identity, state changes, and a pinned rehearsal "
        "ledger in a JSON config "
        "(exit code 0 = ready, 2 = hold, 3 = not ready)",
    )
    rollback_gate.add_argument(
        "file",
        help="JSON object with candidate, incumbent, "
        "rollback_target, state_changes, rehearsals, "
        "evaluated_at, and optional thresholds",
    )
    rollback_gate.add_argument("--json", action="store_true")
    rollback_gate.set_defaults(func=_cmd_rollback_gate)

    flag_gate = sub.add_parser(
        "flag-gate",
        help="ready, hold, or not ready for a feature flag kill "
        "switch from flag identity, surfaces, and a pinned drill "
        "ledger in a JSON config "
        "(exit code 0 = ready, 2 = hold, 3 = not ready)",
    )
    flag_gate.add_argument(
        "file",
        help="JSON object with flag, surfaces, drills, "
        "evaluated_at, and optional thresholds",
    )
    flag_gate.add_argument("--json", action="store_true")
    flag_gate.set_defaults(func=_cmd_flag_gate)

    tokenizer_gate = sub.add_parser(
        "tokenizer-gate",
        help="ready, hold, or not ready for a served model "
        "tokenizer and chat template pairing from model identity, "
        "surfaces, and a pinned golden probe ledger in a JSON "
        "config (exit code 0 = ready, 2 = hold, 3 = not ready)",
    )
    tokenizer_gate.add_argument(
        "file",
        help="JSON object with model, surfaces, probes, "
        "evaluated_at, and optional thresholds",
    )
    tokenizer_gate.add_argument("--json", action="store_true")
    tokenizer_gate.set_defaults(func=_cmd_tokenizer_gate)

    quantization_gate = sub.add_parser(
        "quantization-gate",
        help="promote, hold, or reject a quantized artifact "
        "against its full precision baseline from candidate and "
        "baseline identity and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    quantization_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, records, "
        "evaluated_at, and optional thresholds",
    )
    quantization_gate.add_argument("--json", action="store_true")
    quantization_gate.set_defaults(func=_cmd_quantization_gate)

    adapter_gate = sub.add_parser(
        "adapter-gate",
        help="promote, hold, or reject a LoRA style adapter "
        "against the incumbent adapter on the same base model "
        "from candidate and incumbent identity, serving "
        "surfaces, and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    adapter_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    adapter_gate.add_argument("--json", action="store_true")
    adapter_gate.set_defaults(func=_cmd_adapter_gate)

    speculative_gate = sub.add_parser(
        "speculative-gate",
        help="promote, hold, or reject a draft model against "
        "the incumbent draft on the same target model from "
        "candidate and incumbent identity, serving surfaces, "
        "and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    speculative_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    speculative_gate.add_argument("--json", action="store_true")
    speculative_gate.set_defaults(func=_cmd_speculative_gate)

    prompt_cache_gate = sub.add_parser(
        "prompt-cache-gate",
        help="promote, hold, or reject a prompt cache prefix "
        "configuration against the incumbent on the same model "
        "from candidate and incumbent identity, serving "
        "surfaces, and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    prompt_cache_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    prompt_cache_gate.add_argument("--json", action="store_true")
    prompt_cache_gate.set_defaults(func=_cmd_prompt_cache_gate)

    scheduler_gate = sub.add_parser(
        "scheduler-gate",
        help="promote, hold, or reject a continuous batching "
        "scheduler configuration against the incumbent on the "
        "same model from candidate and incumbent identity, "
        "serving surfaces, and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    scheduler_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    scheduler_gate.add_argument("--json", action="store_true")
    scheduler_gate.set_defaults(func=_cmd_scheduler_gate)

    calibration_gate = sub.add_parser(
        "calibration-gate",
        help="promote, hold, or reject a confidence "
        "recalibration against the incumbent calibration on "
        "the same model from candidate and incumbent identity, "
        "serving surfaces, and paired records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    calibration_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    calibration_gate.add_argument("--json", action="store_true")
    calibration_gate.set_defaults(func=_cmd_calibration_gate)

    routing_gate = sub.add_parser(
        "routing-gate",
        help="promote, hold, or reject a mixture of experts "
        "routing configuration against the incumbent on the "
        "same sparse model from candidate and incumbent "
        "identity, serving surfaces, and paired batch records "
        "in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    routing_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    routing_gate.add_argument("--json", action="store_true")
    routing_gate.set_defaults(func=_cmd_routing_gate)

    context_gate = sub.add_parser(
        "context-gate",
        help="promote, hold, or reject a long context "
        "configuration against the incumbent on the same model "
        "from candidate and incumbent identity, serving "
        "surfaces, and short and long records in a JSON config "
        "(exit code 0 = promote, 2 = hold, 3 = reject)",
    )
    context_gate.add_argument(
        "file",
        help="JSON object with candidate, baseline, surfaces, "
        "records, evaluated_at, and optional thresholds",
    )
    context_gate.add_argument("--json", action="store_true")
    context_gate.set_defaults(func=_cmd_context_gate)

    evidence = sub.add_parser(
        "evidence",
        help="build or verify a gate evidence bundle "
        "(verify exit code 2 = invalid)",
    )
    evidence.add_argument("action", choices=["build", "verify"])
    evidence.add_argument(
        "file",
        help="gate config JSON for build, bundle JSON for verify",
    )
    evidence.add_argument(
        "--out", help="bundle path to write (build only)")
    evidence.add_argument(
        "--metadata", action="append", metavar="KEY=VALUE",
        help="bundle metadata entry, repeat as needed (build only)",
    )
    evidence.add_argument(
        "--created-at",
        help="ISO 8601 timestamp to record (build only; "
        "defaults to now, UTC)",
    )
    evidence.add_argument(
        "--signing-key-env",
        help="environment variable holding the bundle signing key; "
        "the key itself never goes on the command line",
    )
    evidence.add_argument("--json", action="store_true")
    evidence.set_defaults(func=_cmd_evidence)

    templates = sub.add_parser("templates", help="list or render Markdown templates")
    templates.add_argument("action", choices=["list", "show"])
    templates.add_argument("name", nargs="?", help="template name for show")
    templates.add_argument(
        "--set", action="append", metavar="KEY=VALUE",
        help="fill a {{placeholder}}; repeat as needed",
    )
    templates.add_argument("--out", help="write the rendered template to this file")
    templates.add_argument("--json", action="store_true")
    templates.set_defaults(func=_cmd_templates)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "readiness" and not args.checklist and not args.file:
        parser.error("readiness needs an answers file or --checklist")
    if args.command == "prompts" and args.action in ("compare", "diff"):
        if not (args.name and args.baseline and args.candidate):
            parser.error("compare and diff need --name, --baseline, --candidate")
    if args.command == "templates" and args.action == "show" and not args.name:
        parser.error("templates show needs a template name")
    if args.command == "evidence" and args.action == "build" and not args.out:
        parser.error("evidence build needs --out")
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
