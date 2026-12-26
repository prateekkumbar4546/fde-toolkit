"""Gate evidence bundles: a verifiable record of one gate decision.

A gate verdict on its own is easy to quote and hard to audit. Weeks
later, nobody can tell which readiness result, trace summary, RAG
report, and thresholds produced a go or no-go call, or whether the
numbers in the handoff doc are the numbers the gate actually saw.

An evidence bundle fixes that. It packages, in one JSON object:

- the three input signals exactly as supplied (readiness, traces, RAG),
- the effective thresholds, with defaults already filled in,
- the gate report recomputed from those inputs,
- a SHA-256 digest of each section and of the whole bundle, computed
  over a canonical JSON encoding (sorted keys, tight separators), so
  reformatting or reordering keys does not change a digest,
- caller metadata (customer, environment, commit, ticket, and so on),
- an optional HMAC-SHA256 signature over the bundle digest.

``verify_evidence_bundle`` re-checks every digest and, more
importantly, recomputes the gate from the bundled inputs and
thresholds and compares it with the stored report. Editing a verdict,
an observed value, an input metric, or a threshold after the fact is
detected unless the editor also recomputes every digest.

That last clause is the honest limit. Digests give integrity against
accidental or casual edits, not authenticity. Anyone can rebuild a
self-consistent bundle from altered inputs. The optional signature is
what ties a bundle to a key holder: with a signing key, a rebuilt
bundle fails verification because the forger cannot reproduce the
HMAC. Keep the key out of the bundle and out of version control; the
CLI reads it from an environment variable for that reason.

A bundle of a failing gate is still valid evidence. Verification
answers "is this record intact and does the verdict follow from these
inputs", never "was the deployment safe".
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .gate import GateThresholds, evaluate_gate

BUNDLE_KIND = "fde-toolkit.evidence-bundle"
SCHEMA_VERSION = 1
_DIGEST_SECTIONS = ("readiness", "traces", "rag", "thresholds", "gate",
                    "metadata")


def canonical_json(value: object) -> str:
    """Canonical JSON encoding used for every digest in a bundle.

    Keys are sorted, separators are tight, and non-finite numbers are
    rejected. Only JSON values are accepted: objects with string keys,
    lists or tuples, strings, finite numbers, booleans, and None.
    Anything else raises ``ValueError`` instead of being silently
    stringified, because a digest over a lossy encoding would verify
    data that was never recorded.
    """
    return json.dumps(
        _normalize(value, "$"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _normalize(value: object, path: str) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {path} cannot be bundled")
        return value
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"object key at {path} is not a string: {key!r}")
            normalized[key] = _normalize(item, f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize(item, f"{path}[{i}]")
                for i, item in enumerate(value)]
    raise ValueError(
        f"value at {path} is not JSON data: {type(value).__name__}")


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _key_bytes(signing_key: str | bytes) -> bytes:
    if isinstance(signing_key, str):
        key = signing_key.encode("utf-8")
    elif isinstance(signing_key, (bytes, bytearray)):
        key = bytes(signing_key)
    else:
        raise ValueError("signing_key must be a string or bytes")
    if not key:
        raise ValueError("signing_key must not be empty")
    return key


def _sign(bundle_digest: str, signing_key: str | bytes) -> str:
    return hmac.new(
        _key_bytes(signing_key),
        bundle_digest.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def _bundle_digest(bundle: Mapping) -> str:
    """Digest over the bundle minus the bundle digest and signature."""
    payload = {key: value for key, value in bundle.items()
               if key not in ("digests", "signature")}
    payload["digests"] = {
        key: value for key, value in bundle.get("digests", {}).items()
        if key != "bundle"
    }
    return _digest(payload)


def build_evidence_bundle(
    readiness: Mapping | None = None,
    traces: Mapping | None = None,
    rag: Mapping | None = None,
    thresholds: GateThresholds | Mapping | None = None,
    metadata: Mapping | None = None,
    created_at: str | None = None,
    signing_key: str | bytes | None = None,
    toolkit_version: str | None = None,
) -> dict:
    """Build an evidence bundle for one gate decision.

    The gate is evaluated here, from the supplied inputs, so the stored
    report always matches the stored inputs at build time. Inputs may
    be None: the gate fails closed on them, and the bundle records
    that absence faithfully. ``metadata`` is a JSON object for context
    such as customer, environment, or commit; it is covered by the
    digests like everything else. ``created_at`` is an ISO 8601 string;
    it defaults to the current UTC time. Pass it explicitly when a
    reproducible bundle is needed. ``signing_key`` adds an HMAC-SHA256
    signature over the bundle digest.
    """
    if toolkit_version is None:
        from . import __version__

        toolkit_version = __version__
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()
    _parse_timestamp(created_at)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a JSON object")

    gate = evaluate_gate(
        readiness=readiness, traces=traces, rag=rag,
        thresholds=thresholds,
    )
    bundle: dict = {
        "kind": BUNDLE_KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at,
        "toolkit_version": toolkit_version,
        "metadata": _normalize(metadata, "$.metadata"),
        "inputs": {
            "readiness": _normalize(readiness, "$.inputs.readiness"),
            "traces": _normalize(traces, "$.inputs.traces"),
            "rag": _normalize(rag, "$.inputs.rag"),
        },
        "thresholds": gate["thresholds"],
        "gate": gate,
    }
    bundle["digests"] = {
        "algorithm": "sha256",
        "readiness": _digest(bundle["inputs"]["readiness"]),
        "traces": _digest(bundle["inputs"]["traces"]),
        "rag": _digest(bundle["inputs"]["rag"]),
        "thresholds": _digest(bundle["thresholds"]),
        "gate": _digest(bundle["gate"]),
        "metadata": _digest(bundle["metadata"]),
    }
    bundle["digests"]["bundle"] = _bundle_digest(bundle)
    if signing_key is None:
        bundle["signature"] = None
    else:
        bundle["signature"] = {
            "algorithm": "hmac-sha256",
            "value": _sign(bundle["digests"]["bundle"], signing_key),
        }
    return bundle


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("created_at must be an ISO 8601 string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"created_at is not an ISO 8601 timestamp: {value!r}") from None


def _check(name: str, passed: bool, reason: str) -> dict:
    return {"name": name, "passed": passed, "reason": reason}


def verify_evidence_bundle(
    bundle: object,
    signing_key: str | bytes | None = None,
) -> dict:
    """Verify an evidence bundle and report every check.

    Returns ``valid``, the gate ``verdict`` recorded in the bundle
    (None when unreadable), ``signed``, and per-check results.
    Malformed bundles fail checks with explicit reasons instead of
    raising. The one exception is an empty or wrongly typed
    ``signing_key``, which is a caller error and raises ``ValueError``.

    Signature handling fails closed. A signed bundle verified without
    a key is invalid, because its authenticity is unverified. A key
    supplied for an unsigned bundle is also invalid, because the
    caller expected authenticity the bundle does not carry. An
    unsigned bundle verified without a key can be valid, but that
    validity means integrity only, and the signature check says so.
    """
    if signing_key is not None:
        _key_bytes(signing_key)
    checks: list[dict] = []

    if not isinstance(bundle, Mapping):
        checks.append(_check(
            "structure", False, "bundle is not a JSON object"))
        return {"valid": False, "verdict": None, "signed": False,
                "checks": checks}

    kind_ok = bundle.get("kind") == BUNDLE_KIND
    schema_ok = bundle.get("schema_version") == SCHEMA_VERSION
    checks.append(_check(
        "structure",
        kind_ok and schema_ok,
        "kind and schema_version recognised"
        if kind_ok and schema_ok
        else f"unrecognised kind {bundle.get('kind')!r} or "
             f"schema_version {bundle.get('schema_version')!r}",
    ))
    try:
        _parse_timestamp(bundle.get("created_at"))
        checks.append(_check(
            "created_at", True,
            f"recorded at {bundle.get('created_at')}"))
    except ValueError as exc:
        checks.append(_check("created_at", False, str(exc)))
    version = bundle.get("toolkit_version")
    checks.append(_check(
        "toolkit_version",
        isinstance(version, str) and bool(version),
        f"built with toolkit version {version}"
        if isinstance(version, str) and version
        else "toolkit_version missing; provenance unknown",
    ))

    inputs = bundle.get("inputs")
    inputs = inputs if isinstance(inputs, Mapping) else {}
    sections = {
        "readiness": inputs.get("readiness"),
        "traces": inputs.get("traces"),
        "rag": inputs.get("rag"),
        "thresholds": bundle.get("thresholds"),
        "gate": bundle.get("gate"),
        "metadata": bundle.get("metadata"),
    }
    digests = bundle.get("digests")
    digests = digests if isinstance(digests, Mapping) else {}
    checks.append(_check(
        "digest_algorithm",
        digests.get("algorithm") == "sha256",
        "digests use sha256 over canonical JSON"
        if digests.get("algorithm") == "sha256"
        else f"unknown digest algorithm {digests.get('algorithm')!r}",
    ))
    for name in _DIGEST_SECTIONS:
        stored = digests.get(name)
        try:
            actual = _digest(sections[name])
        except ValueError as exc:
            checks.append(_check(f"digest:{name}", False, str(exc)))
            continue
        checks.append(_check(
            f"digest:{name}",
            isinstance(stored, str) and hmac.compare_digest(stored, actual),
            f"{name} section matches its digest"
            if stored == actual
            else f"{name} section does not match its recorded digest; "
                 "it was edited after bundling or the digest was replaced",
        ))
    try:
        actual_bundle = _bundle_digest(bundle)
        stored_bundle = digests.get("bundle")
        bundle_ok = (
            isinstance(stored_bundle, str)
            and hmac.compare_digest(stored_bundle, actual_bundle)
        )
        checks.append(_check(
            "digest:bundle",
            bundle_ok,
            "whole bundle matches its digest"
            if bundle_ok
            else "bundle contents do not match the recorded bundle digest",
        ))
    except ValueError as exc:
        actual_bundle = None
        checks.append(_check("digest:bundle", False, str(exc)))

    # Recompute the gate: the verdict must follow from the inputs.
    gate = sections["gate"] if isinstance(sections["gate"], Mapping) else {}
    verdict = gate.get("verdict") if gate.get("verdict") in (
        "pass", "fail") else None
    try:
        recomputed = evaluate_gate(
            readiness=sections["readiness"],
            traces=sections["traces"],
            rag=sections["rag"],
            thresholds=sections["thresholds"],
        )
        matches = canonical_json(recomputed) == canonical_json(
            sections["gate"])
        checks.append(_check(
            "gate_recomputation",
            matches,
            "stored gate report is exactly what the bundled inputs and "
            "thresholds produce"
            if matches
            else "stored gate report does not follow from the bundled "
                 "inputs and thresholds; recomputation gives verdict "
                 f"{recomputed['verdict']!r}",
        ))
    except (ValueError, TypeError) as exc:
        checks.append(_check(
            "gate_recomputation", False,
            f"gate cannot be recomputed from the bundle: {exc}"))

    signature = bundle.get("signature")
    signed = isinstance(signature, Mapping)
    if signed and signing_key is not None:
        expected = (
            _sign(actual_bundle, signing_key)
            if actual_bundle is not None else None
        )
        value = signature.get("value")
        ok = (
            signature.get("algorithm") == "hmac-sha256"
            and expected is not None
            and isinstance(value, str)
            and hmac.compare_digest(value, expected)
        )
        checks.append(_check(
            "signature", ok,
            "HMAC signature matches the supplied key"
            if ok
            else "HMAC signature does not match the supplied key; the "
                 "bundle was rebuilt or signed with a different key",
        ))
    elif signed:
        checks.append(_check(
            "signature", False,
            "bundle is signed but no signing key was supplied; "
            "authenticity is unverified, failing closed",
        ))
    elif signing_key is not None:
        checks.append(_check(
            "signature", False,
            "a signing key was supplied but the bundle is unsigned; "
            "expected authenticity is absent",
        ))
    else:
        checks.append(_check(
            "signature", True,
            "unsigned bundle; validity means integrity only, not "
            "authenticity",
        ))

    return {
        "valid": all(check["passed"] for check in checks),
        "verdict": verdict,
        "signed": signed,
        "checks": checks,
    }


def write_evidence_bundle(bundle: Mapping, path: str | Path) -> Path:
    """Write a bundle as indented JSON, creating parent folders."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(bundle, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def load_evidence_bundle(path: str | Path) -> dict:
    """Load a bundle JSON file. Verification is a separate step."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("evidence bundle file must contain a JSON object")
    return data


def format_evidence_bundle(bundle: Mapping) -> str:
    """Plain text summary of a bundle, for terminals and CI logs."""
    gate = bundle.get("gate") or {}
    digests = bundle.get("digests") or {}
    signature = bundle.get("signature")
    lines = [
        f"evidence bundle: gate verdict {gate.get('verdict')}",
        f"  created_at: {bundle.get('created_at')}",
        f"  toolkit_version: {bundle.get('toolkit_version')}",
        f"  bundle digest: {digests.get('bundle')}",
        "  signature: "
        + ("hmac-sha256" if isinstance(signature, Mapping) else "none"),
    ]
    metadata = bundle.get("metadata") or {}
    for key in sorted(metadata):
        lines.append(f"  metadata {key}: {metadata[key]}")
    return "\n".join(lines)


def format_evidence_verification(report: Mapping) -> str:
    """Plain text rendering of a verification report."""
    state = "valid" if report["valid"] else "INVALID"
    lines = [
        f"evidence bundle verification: {state} "
        f"(gate verdict {report['verdict']}, "
        f"signed {'yes' if report['signed'] else 'no'})"
    ]
    for check in report["checks"]:
        mark = "ok  " if check["passed"] else "FAIL"
        lines.append(f"  [{mark}] {check['name']}: {check['reason']}")
    return "\n".join(lines)
