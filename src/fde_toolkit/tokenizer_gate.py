"""Tokenizer and chat template pinning gate for a served model.

A model swap is usually judged on weights and eval scores. The
serving stack around the weights fails more quietly. One surface
loads the tokenizer from a floating revision, so the vocabulary
under a pinned model version changes when the upstream repo moves.
Another surface renders prompts with a chat template from a
different release, so the model sees role markers it was never
trained with. A generation config names a stop token the new
tokenizer maps elsewhere, so answers run past their end, or stop
inside a word. A surface advertises a longer context than the
model supports, so long requests truncate instead of failing.
None of these raise an error in most serving stacks; the output
just gets worse and nobody can say which release did it.

This module judges whether every declared serving surface is
pinned to the same tokenizer and chat template as the model being
served, on golden probe evidence pinned to that exact pairing.
The caller supplies the model identity, the surfaces that serve
it, and a probe ledger of actually tokenizing golden prompts and
rendering the chat template on those surfaces. The verdict is
ready only when every check passes:

- Model identity: name, version, and environment are required,
  along with the tokenizer name, version, and revision, SHA-256
  digests of the tokenizer files and the chat template, the
  vocabulary size, and the end of sequence token id. A floating
  tokenizer revision such as main or latest is not ready, because
  the pairing under a pinned model version can change without a
  deploy. Special token ids must sit inside the vocabulary; an
  id at or past the vocabulary size cannot be produced or read
  back. The declared stop token ids must include the end of
  sequence id, because a generation config that never stops on
  the token the model emits to finish will run to the length cap.
- Surfaces: every serving surface is declared, and required
  surfaces can be named. Each surface must agree with the model
  identity on model name and version, environment, tokenizer
  name, version, and revision, both digests, vocabulary size,
  special token ids the model declares, and the stop token set.
  A disagreement is not ready, not a warning: two surfaces
  tokenizing the same prompt differently are two different
  models as far as the weights are concerned. A surface that
  advertises a context longer than the model supports is not
  ready. An optional required context floor holds a surface that
  declares no context and rejects one below the floor. Duplicate
  surface names hold, since two records for one surface is how
  the stale reader gets dropped.
- Probes: only records pinned to this model name, version, and
  environment count, with both digests checked when present; a
  probe whose digests disagree with the model identity is not
  ready, because it exercised a different pairing than the one
  being judged. Probes of another model, version, or environment
  are reported and ignored, so a staging probe cannot vouch for
  production. The success rate over pinned probes is judged by a
  Wilson interval against a floor: the whole interval at or
  above the floor passes, entirely below it is not ready, and
  straddling it holds for more probes. Three clean probes hold
  under the defaults, which is the point: a small clean ledger
  cannot yet tell a pinned stack from a lucky one. The latest
  pinned probe must have succeeded. Duplicate probe ids hold.
- Golden output: a pinned probe that records both the expected
  and the observed digest of the golden token ids must show them
  equal; a mismatch is not ready even when the probe reports
  success, because the record contradicts itself in the dangerous
  direction. The latest successful probe must record that digest
  pair, the observed end of sequence id, and the observed
  vocabulary size, and the observed values must match the model
  identity. It must also name the surfaces it verified, covering
  every declared surface, because a probe on one surface says
  nothing about the surface still loading a floating revision.
  A successful probe that also lists failed surfaces is not
  ready.
- Recency: the latest pinned probe must sit inside a maximum
  age at the stated evaluation time; a stale probe holds until
  the pairing is probed again, and a future dated probe holds
  because the clocks disagree. An optional required environment
  must match the model and the latest probe.

The gate fails closed to hold on missing, duplicated, malformed,
or undersized evidence. A measured not ready still reports when
other evidence is missing, and the reasons list names every hold
next to it, because a floating revision should not wait for a
missing digest field to be fixed before anyone hears about it.

The gate cannot prove the probes ran where the records claim,
that the surface list names every place the model is served, or
that the golden prompts cover the inputs production sends; an
undeclared surface is invisible here, the same limit as an
undeclared reader in the flag gate. It also says nothing about
whether the pinned tokenizer and template are the right ones for
the weights, only that every declared surface agrees on them and
the golden output matches. A pairing can be consistently wrong.
Repeatedly probing until the interval passes and then stopping
spends the confidence the interval claims, the same peeking
caveat as the other interval gates: set the floor and the
minimum before looking at the ledger.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Mapping, Sequence

_FLOATING_REVISIONS = {
    "main", "master", "latest", "head", "trunk", "default",
}
_DIGEST_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")


@dataclass(frozen=True)
class TokenizerGateThresholds:
    """Thresholds for ``evaluate_tokenizer_pinning``.

    Defaults are starting points, not standards. ``min_probes``
    is the smallest pinned ledger a verdict may rest on, and
    ``min_success_rate`` is the floor the whole Wilson interval
    for the pinned success rate must clear at ``confidence``.
    ``max_probe_age_days`` bounds the age of the latest pinned
    probe at the evaluation time. ``required_surfaces`` names
    surfaces that must be declared and verified by the latest
    successful probe. ``required_environment``, when set, is the
    environment the model and the latest pinned probe must name.
    ``required_context_tokens``, when set, is the smallest
    context a surface may advertise. ``require_digests`` requires
    tokenizer and chat template digests on the model identity;
    surfaces and probes are checked against them whenever they
    record one, and a surface that records none holds while
    digests are required.
    """

    min_probes: int = 3
    min_success_rate: float = 0.5
    confidence: float = 0.95
    max_probe_age_days: float = 30.0
    required_surfaces: tuple = ()
    required_environment: str | None = None
    required_context_tokens: int | None = None
    require_digests: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.min_probes, int) \
                or isinstance(self.min_probes, bool) \
                or self.min_probes < 1:
            raise ValueError("min_probes must be a positive integer")
        if not _is_number(self.min_success_rate) \
                or not 0.0 <= float(self.min_success_rate) <= 1.0:
            raise ValueError(
                "min_success_rate must be between 0 and 1")
        if not _is_number(self.confidence) \
                or not 0.0 < float(self.confidence) < 1.0:
            raise ValueError(
                "confidence must be between 0 and 1, exclusive")
        if not _is_number(self.max_probe_age_days) \
                or float(self.max_probe_age_days) <= 0:
            raise ValueError(
                "max_probe_age_days must be a positive number")
        names = self.required_surfaces
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError("required_surfaces must be a list of names")
        cleaned = []
        for entry in names:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(
                    "required_surfaces must be non-empty strings")
            cleaned.append(entry.strip())
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("required_surfaces must not repeat")
        object.__setattr__(self, "required_surfaces", tuple(cleaned))
        if self.required_environment is not None:
            if not isinstance(self.required_environment, str) \
                    or not self.required_environment.strip():
                raise ValueError(
                    "required_environment must be a non-empty string "
                    "or None")
            object.__setattr__(
                self, "required_environment",
                self.required_environment.strip())
        if self.required_context_tokens is not None:
            value = self.required_context_tokens
            if not isinstance(value, int) \
                    or isinstance(value, bool) or value < 1:
                raise ValueError(
                    "required_context_tokens must be a positive "
                    "integer or None")
        if not isinstance(self.require_digests, bool):
            raise ValueError("require_digests must be true or false")

    @classmethod
    def from_dict(cls, data: Mapping) -> "TokenizerGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown tokenizer gate thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_surfaces"] = list(self.required_surfaces)
        return data


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _wilson_interval(successes: int, total: int, confidence: float):
    """Wilson score interval for a binomial proportion."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _digest(value: object) -> str | None:
    """Normalised SHA-256 hex digest, or None when unusable."""
    text = _text(value)
    if text is None:
        return None
    match = _DIGEST_RE.match(text)
    if match is None:
        return None
    return match.group(1).lower()


def _parse_time(value: object) -> datetime | None:
    """ISO 8601 timestamp as an aware datetime, else None.

    A trailing Z is accepted. A timestamp with no offset is read as
    UTC, so probe ages never depend on the host timezone. A bare
    date is read as midnight UTC at the start of that date.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


_MODEL_KEYS = {
    "name", "version", "environment", "tokenizer_name",
    "tokenizer_version", "tokenizer_revision", "tokenizer_digest",
    "chat_template_digest", "vocab_size", "bos_token_id",
    "eos_token_id", "pad_token_id", "stop_token_ids",
    "max_context_tokens",
}
_SURFACE_KEYS = {
    "name", "model_name", "model_version", "environment",
    "tokenizer_name", "tokenizer_version", "tokenizer_revision",
    "tokenizer_digest", "chat_template_digest", "vocab_size",
    "bos_token_id", "eos_token_id", "pad_token_id",
    "stop_token_ids", "max_context_tokens",
}
_PROBE_KEYS = {
    "probe_id", "id", "model_name", "model_version", "environment",
    "tokenizer_digest", "chat_template_digest", "completed_at",
    "outcome", "verified_surfaces", "failed_surfaces",
    "observed_eos_token_id", "observed_vocab_size",
    "expected_token_digest", "observed_token_digest",
}
_TEXT_FIELDS = (
    "tokenizer_name", "tokenizer_version", "tokenizer_revision",
)
_SPECIAL_FIELDS = ("bos_token_id", "eos_token_id", "pad_token_id")


class _Checks:
    """Ordered check rows; the verdict reads the worst status."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, status: str, reason: str) -> None:
        self.rows.append(
            {"check": check, "status": status, "reason": reason})

    def ok(self, check: str, reason: str) -> None:
        self.add(check, "ok", reason)

    def hold(self, check: str, reason: str) -> None:
        self.add(check, "hold", reason)

    def not_ready(self, check: str, reason: str) -> None:
        self.add(check, "not_ready", reason)


def _read_stop_tokens(record: Mapping, label: str, check: str,
                      checks: _Checks) -> list | None:
    raw = record.get("stop_token_ids")
    if raw is None:
        checks.hold(
            check,
            f"{label}: stop_token_ids not declared; holding, "
            "because the tokens generation stops on are part of "
            "the pairing being judged")
        return None
    if isinstance(raw, (str, Mapping)) \
            or not isinstance(raw, Sequence) or len(raw) == 0:
        checks.hold(
            check,
            f"{label}: stop_token_ids must be a non-empty list "
            "of token ids; holding")
        return None
    ids = []
    for entry in raw:
        if not _is_int(entry) or entry < 0:
            checks.hold(
                check,
                f"{label}: stop_token_ids entries must be "
                "non-negative integers; holding")
            return None
        ids.append(entry)
    if len(set(ids)) != len(ids):
        checks.hold(
            check,
            f"{label}: stop_token_ids repeats an id; holding, "
            "because a duplicated stop set is how an edited "
            "generation config hides")
        return None
    return sorted(ids)


def _read_model(model: object, checks: _Checks,
                limits: TokenizerGateThresholds) -> dict:
    """Read the model identity; missing pieces hold by name."""
    identity = {
        "name": None, "version": None, "environment": None,
        "tokenizer_name": None, "tokenizer_version": None,
        "tokenizer_revision": None, "tokenizer_digest": None,
        "chat_template_digest": None, "vocab_size": None,
        "bos_token_id": None, "eos_token_id": None,
        "pad_token_id": None, "stop_token_ids": None,
        "max_context_tokens": None,
    }
    if model is None:
        checks.hold(
            "model_identity",
            "model identity not supplied; holding")
        return identity
    if not isinstance(model, Mapping):
        checks.hold(
            "model_identity",
            "model identity must be an object; holding")
        return identity
    unknown = sorted(set(model) - _MODEL_KEYS)
    if unknown:
        checks.hold(
            "model_identity",
            f"model identity has unknown fields "
            f"{', '.join(unknown)}; holding instead of guessing "
            "what they mean")
    for field in ("name", "version", "environment") + _TEXT_FIELDS:
        identity[field] = _text(model.get(field))
        if identity[field] is None:
            checks.hold(
                "model_identity",
                f"model {field} missing or not a non-empty "
                "string; holding")
    revision = identity["tokenizer_revision"]
    if revision is not None \
            and revision.lower() in _FLOATING_REVISIONS:
        checks.not_ready(
            "tokenizer_revision",
            f"model tokenizer revision is {revision}, a floating "
            "revision; not ready, because the tokenizer under a "
            "pinned model version can change without a deploy")
    elif revision is not None:
        checks.ok(
            "tokenizer_revision",
            f"model tokenizer revision {revision} is pinned")
    for field in ("tokenizer_digest", "chat_template_digest"):
        raw = model.get(field)
        identity[field] = _digest(raw)
        if raw is not None and identity[field] is None:
            checks.hold(
                "model_identity",
                f"model {field} must be a 64 character SHA-256 "
                "hex digest; holding")
        elif raw is None and limits.require_digests:
            checks.hold(
                "model_identity",
                f"model {field} not supplied; holding, because a "
                "tokenizer or template name alone does not prove "
                "which files a surface loaded")
    vocab = model.get("vocab_size")
    if _is_int(vocab) and vocab > 0:
        identity["vocab_size"] = vocab
    else:
        checks.hold(
            "model_identity",
            "model vocab_size missing or not a positive integer; "
            "holding")
    for field in _SPECIAL_FIELDS:
        raw = model.get(field)
        if raw is None:
            if field == "eos_token_id":
                checks.hold(
                    "model_identity",
                    "model eos_token_id not supplied; holding, "
                    "because the token that ends generation is "
                    "part of the pairing")
            continue
        if not _is_int(raw) or raw < 0:
            checks.hold(
                "model_identity",
                f"model {field} must be a non-negative integer; "
                "holding")
            continue
        identity[field] = raw
        if identity["vocab_size"] is not None \
                and raw >= identity["vocab_size"]:
            checks.not_ready(
                "special_tokens",
                f"model {field} {raw} sits at or past the "
                f"vocabulary size {identity['vocab_size']}; not "
                "ready, because the model can neither produce "
                "nor read back that id")
    identity["stop_token_ids"] = _read_stop_tokens(
        model, "model", "stop_tokens", checks)
    if identity["stop_token_ids"] is not None:
        if identity["vocab_size"] is not None:
            outside = [entry for entry in identity["stop_token_ids"]
                       if entry >= identity["vocab_size"]]
            if outside:
                checks.not_ready(
                    "stop_tokens",
                    f"model stop_token_ids {outside} sit at or "
                    f"past the vocabulary size "
                    f"{identity['vocab_size']}; not ready, because "
                    "generation can never stop on an id the model "
                    "cannot produce")
        if identity["eos_token_id"] is not None \
                and identity["eos_token_id"] \
                not in identity["stop_token_ids"]:
            checks.not_ready(
                "stop_tokens",
                f"model stop_token_ids "
                f"{identity['stop_token_ids']} do not include "
                f"the eos_token_id {identity['eos_token_id']}; "
                "not ready, because generation would run past "
                "the token the model emits to finish")
        elif identity["eos_token_id"] is not None:
            checks.ok(
                "stop_tokens",
                "model stop_token_ids include the eos_token_id")
    context = model.get("max_context_tokens")
    if _is_int(context) and context > 0:
        identity["max_context_tokens"] = context
    else:
        checks.hold(
            "model_identity",
            "model max_context_tokens missing or not a positive "
            "integer; holding")
    if limits.required_environment is not None \
            and identity["environment"] is not None:
        if identity["environment"] != limits.required_environment:
            checks.hold(
                "model_environment",
                f"model environment is {identity['environment']}, "
                f"not the required "
                f"{limits.required_environment}; holding until "
                "the model in the required environment is "
                "supplied")
        else:
            checks.ok(
                "model_environment",
                f"model is in {identity['environment']}")
    return identity


def _check_surface(record: Mapping, label: str, model: dict,
                   checks: _Checks,
                   limits: TokenizerGateThresholds) -> None:
    """Agreement of one surface with the model identity."""
    pairs = (
        ("model_name", model["name"]),
        ("model_version", model["version"]),
        ("environment", model["environment"]),
        ("tokenizer_name", model["tokenizer_name"]),
        ("tokenizer_version", model["tokenizer_version"]),
        ("tokenizer_revision", model["tokenizer_revision"]),
    )
    for field, expected in pairs:
        value = _text(record.get(field))
        if value is None:
            checks.hold(
                "surfaces",
                f"{label}: {field} missing; holding, because the "
                "surface may serve a different pairing than the "
                "one being judged")
        elif expected is not None and value != expected:
            checks.not_ready(
                "surfaces",
                f"{label}: {field} is {value}, not {expected}; "
                "not ready, because surfaces that tokenize the "
                "same prompt differently are different models as "
                "far as the weights are concerned")
    revision = _text(record.get("tokenizer_revision"))
    if revision is not None \
            and revision.lower() in _FLOATING_REVISIONS:
        checks.not_ready(
            "surfaces",
            f"{label}: tokenizer revision {revision} is floating; "
            "not ready, because the pairing can change without a "
            "deploy")
    for field in ("tokenizer_digest", "chat_template_digest"):
        raw = record.get(field)
        value = _digest(raw)
        if raw is not None and value is None:
            checks.hold(
                "surfaces",
                f"{label}: {field} must be a 64 character "
                "SHA-256 hex digest; holding")
        elif raw is None:
            if limits.require_digests:
                checks.hold(
                    "surfaces",
                    f"{label}: {field} not recorded; holding, "
                    "because the surface may have loaded "
                    "different files than the identity names")
        elif model[field] is not None and value != model[field]:
            checks.not_ready(
                "surfaces",
                f"{label}: {field} disagrees with the model "
                "identity; not ready, because the surface loaded "
                "different files than the ones being judged")
    vocab = record.get("vocab_size")
    if not _is_int(vocab) or vocab <= 0:
        checks.hold(
            "surfaces",
            f"{label}: vocab_size missing or not a positive "
            "integer; holding")
    elif model["vocab_size"] is not None \
            and vocab != model["vocab_size"]:
        checks.not_ready(
            "surfaces",
            f"{label}: vocab_size {vocab} disagrees with the "
            f"model vocabulary size {model['vocab_size']}; not "
            "ready, because token ids do not mean the same "
            "thing on both sides")
    for field in _SPECIAL_FIELDS:
        raw = record.get(field)
        if raw is None:
            if model[field] is not None:
                checks.hold(
                    "surfaces",
                    f"{label}: {field} not recorded while the "
                    "model declares one; holding")
            continue
        if not _is_int(raw) or raw < 0:
            checks.hold(
                "surfaces",
                f"{label}: {field} must be a non-negative "
                "integer; holding")
        elif model[field] is not None and raw != model[field]:
            checks.not_ready(
                "surfaces",
                f"{label}: {field} is {raw}, not the model "
                f"{field} {model[field]}; not ready, because "
                "the surface and the weights disagree on where "
                "a sequence starts or stops")
    stop = _read_stop_tokens(record, label, "surfaces", checks)
    if stop is not None and model["stop_token_ids"] is not None \
            and stop != model["stop_token_ids"]:
        checks.not_ready(
            "surfaces",
            f"{label}: stop_token_ids {stop} disagree with the "
            f"model stop_token_ids {model['stop_token_ids']}; "
            "not ready, because generation stops at different "
            "places depending on which surface serves it")
    context = record.get("max_context_tokens")
    if context is not None:
        if not _is_int(context) or context <= 0:
            checks.hold(
                "surfaces",
                f"{label}: max_context_tokens must be a positive "
                "integer; holding")
        else:
            if model["max_context_tokens"] is not None \
                    and context > model["max_context_tokens"]:
                checks.not_ready(
                    "surfaces",
                    f"{label}: advertises a context of {context} "
                    f"tokens, past the model maximum "
                    f"{model['max_context_tokens']}; not ready, "
                    "because long requests would truncate instead "
                    "of failing")
            if limits.required_context_tokens is not None \
                    and context < limits.required_context_tokens:
                checks.not_ready(
                    "surfaces",
                    f"{label}: context of {context} tokens sits "
                    f"below the required "
                    f"{limits.required_context_tokens}; not "
                    "ready")
    elif limits.required_context_tokens is not None:
        checks.hold(
            "surfaces",
            f"{label}: max_context_tokens not declared while a "
            "context floor is required; holding")


def _check_surfaces(surfaces: object, model: dict, checks: _Checks,
                    limits: TokenizerGateThresholds) -> dict:
    summary = {"n_surfaces": 0, "surface_names": []}
    if surfaces is None:
        checks.hold(
            "surfaces",
            "serving surfaces not supplied; holding, because a "
            "pinned identity with no declared surface may serve "
            "nothing, or serve somewhere unlisted")
        return summary
    if isinstance(surfaces, (str, Mapping)) \
            or not isinstance(surfaces, Sequence):
        checks.hold(
            "surfaces", "surfaces must be a list of records; holding")
        return summary
    summary["n_surfaces"] = len(surfaces)
    if len(surfaces) == 0:
        checks.hold(
            "surfaces",
            "surface list is empty; holding, because a pinned "
            "identity with no declared surface may serve nothing, "
            "or serve somewhere unlisted")
        return summary
    names = []
    for index, surface in enumerate(surfaces):
        label = f"surface {index + 1}"
        if not isinstance(surface, Mapping):
            checks.hold(
                "surfaces",
                f"{label}: record must be an object; holding")
            continue
        name = _text(surface.get("name"))
        if name is not None:
            label = f"surface {name}"
            names.append(name)
        else:
            checks.hold(
                "surfaces", f"{label}: name missing; holding")
        unknown = sorted(set(surface) - _SURFACE_KEYS)
        if unknown:
            checks.hold(
                "surfaces",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        _check_surface(surface, label, model, checks, limits)
    duplicates = sorted({name for name in names
                         if names.count(name) > 1})
    if duplicates:
        checks.hold(
            "surfaces",
            f"duplicate surface names {', '.join(duplicates)}; "
            "holding, because two records for one surface is how "
            "the stale reader gets dropped")
    for required in limits.required_surfaces:
        if required not in names:
            checks.hold(
                "surfaces",
                f"required surface {required} not declared; "
                "holding, because the declared surfaces may be "
                "the careful ones")
    if names and not duplicates:
        checks.ok(
            "surfaces",
            f"{len(names)} declared surface(s) checked against "
            "the model identity")
    summary["surface_names"] = names
    return summary


def _name_list(value: object) -> list | None:
    """A list of non-empty names, or None when unusable."""
    if isinstance(value, (str, Mapping)) \
            or not isinstance(value, Sequence):
        return None
    names = []
    for entry in value:
        name = _text(entry)
        if name is None:
            return None
        names.append(name)
    return names


def _read_probes(probes: object, model: dict,
                 checks: _Checks) -> list[dict]:
    """Normalise probe records and mark the pinned ones."""
    rows = []
    if probes is None:
        checks.hold(
            "probes",
            "no golden probes supplied; holding, because a "
            "declared pairing with no probe is a plan, not "
            "evidence")
        return rows
    if isinstance(probes, (str, Mapping)) \
            or not isinstance(probes, Sequence):
        checks.hold(
            "probes", "probes must be a list of records; holding")
        return rows
    if len(probes) == 0:
        checks.hold(
            "probes",
            "probe ledger is empty; holding, because a declared "
            "pairing with no probe is a plan, not evidence")
        return rows
    ids = []
    for index, record in enumerate(probes):
        row = {
            "probe_id": f"probe-{index + 1}",
            "pinned": False,
            "outcome": None,
            "completed_at": None,
            "environment": None,
            "verified_surfaces": None,
            "failed_surfaces": None,
            "observed_eos_token_id": None,
            "observed_vocab_size": None,
            "expected_token_digest": None,
            "observed_token_digest": None,
        }
        rows.append(row)
        if not isinstance(record, Mapping):
            checks.hold(
                "probes",
                f"{row['probe_id']}: record must be an object; "
                "holding")
            continue
        raw_id = record.get("probe_id", record.get("id"))
        if _text(raw_id) is not None:
            row["probe_id"] = _text(raw_id)
            ids.append(row["probe_id"])
        elif raw_id is not None:
            checks.hold(
                "probes",
                f"{row['probe_id']}: probe_id must be a non-empty "
                "string; holding")
        label = row["probe_id"]
        unknown = sorted(set(record) - _PROBE_KEYS)
        if unknown:
            checks.hold(
                "probes",
                f"{label}: unknown fields {', '.join(unknown)}; "
                "holding instead of guessing what they mean")
        model_name = _text(record.get("model_name"))
        model_version = _text(record.get("model_version"))
        environment = _text(record.get("environment"))
        row["environment"] = environment
        if model_name is None or model_version is None \
                or environment is None:
            checks.hold(
                "probes",
                f"{label}: model_name, model_version, and "
                "environment are required to pin the probe; "
                "holding")
        elif model["name"] is not None \
                and model["version"] is not None \
                and model["environment"] is not None:
            row["pinned"] = (
                model_name == model["name"]
                and model_version == model["version"]
                and environment == model["environment"])
        for field in ("tokenizer_digest", "chat_template_digest"):
            raw = record.get(field)
            if raw is None:
                continue
            value = _digest(raw)
            if value is None:
                if row["pinned"]:
                    checks.hold(
                        "probes",
                        f"{label}: {field} must be a 64 character "
                        "SHA-256 hex digest; holding")
            elif row["pinned"] and model[field] is not None \
                    and value != model[field]:
                checks.not_ready(
                    "probes",
                    f"{label}: {field} disagrees with the model "
                    "identity; not ready, because the probe "
                    "exercised a different pairing than the one "
                    "being judged")
        outcome = record.get("outcome")
        if outcome in ("success", "failure", "partial"):
            row["outcome"] = outcome
        elif row["pinned"]:
            checks.hold(
                "probes",
                f"{label}: outcome must be success, failure, or "
                "partial on a pinned probe; holding")
        completed = _parse_time(record.get("completed_at"))
        if completed is not None:
            row["completed_at"] = completed
        elif row["pinned"]:
            checks.hold(
                "probes",
                f"{label}: completed_at missing or not an ISO "
                "8601 timestamp on a pinned probe; holding")
        for field in ("observed_eos_token_id",
                      "observed_vocab_size"):
            raw = record.get(field)
            if raw is None:
                continue
            if _is_int(raw) and raw >= 0:
                row[field] = raw
            elif row["pinned"]:
                checks.hold(
                    "probes",
                    f"{label}: {field} must be a non-negative "
                    "integer; holding")
        for field in ("expected_token_digest",
                      "observed_token_digest"):
            raw = record.get(field)
            if raw is None:
                continue
            value = _digest(raw)
            if value is None:
                if row["pinned"]:
                    checks.hold(
                        "probes",
                        f"{label}: {field} must be a 64 character "
                        "SHA-256 hex digest; holding")
            else:
                row[field] = value
        if row["pinned"] \
                and row["expected_token_digest"] is not None \
                and row["observed_token_digest"] is not None \
                and row["expected_token_digest"] \
                != row["observed_token_digest"]:
            checks.not_ready(
                "golden_output",
                f"{label}: observed golden token digest differs "
                "from the expected digest; not ready, because "
                "the surfaces tokenize the golden prompt "
                "differently than the pinned pairing should")
        for field in ("verified_surfaces", "failed_surfaces"):
            raw = record.get(field)
            if raw is None:
                continue
            names = _name_list(raw)
            if names is None:
                if row["pinned"]:
                    checks.hold(
                        "probes",
                        f"{label}: {field} must be a list of "
                        "surface names; holding")
            else:
                row[field] = names
        if row["pinned"] and row["outcome"] == "success" \
                and row["failed_surfaces"]:
            checks.not_ready(
                "probes",
                f"{label}: reports success but lists failed "
                f"surfaces {', '.join(row['failed_surfaces'])}; "
                "not ready, because the record contradicts "
                "itself in the dangerous direction")
    duplicates = sorted({entry for entry in ids
                         if ids.count(entry) > 1})
    if duplicates:
        checks.hold(
            "probes",
            f"duplicate probe ids {', '.join(duplicates)}; "
            "holding, because two records for one probe is how a "
            "failure gets dropped from the ledger")
    return rows


def _check_latest_success(row: dict, model: dict,
                          surface_names: list,
                          checks: _Checks) -> dict:
    summary = {"verified_surfaces": None}
    label = row["probe_id"]
    if row["expected_token_digest"] is None \
            or row["observed_token_digest"] is None:
        checks.hold(
            "golden_output",
            f"{label}: latest successful probe records no "
            "expected and observed golden token digest pair; "
            "holding, because a probe with no golden output "
            "cannot show the pairing tokenizes as pinned")
    elif row["expected_token_digest"] \
            == row["observed_token_digest"]:
        checks.ok(
            "golden_output",
            f"{label}: observed golden token digest matches the "
            "expected digest")
    if row["observed_eos_token_id"] is None:
        checks.hold(
            "observed_identity",
            f"{label}: no observed_eos_token_id on the latest "
            "successful probe; holding")
    elif model["eos_token_id"] is not None \
            and row["observed_eos_token_id"] != model["eos_token_id"]:
        checks.not_ready(
            "observed_identity",
            f"{label}: observed eos_token_id "
            f"{row['observed_eos_token_id']} differs from the "
            f"model eos_token_id {model['eos_token_id']}; not "
            "ready, because the served stack stops generation "
            "on a different token than the identity declares")
    else:
        checks.ok(
            "observed_identity",
            f"{label}: observed eos_token_id matches the model "
            "identity")
    if row["observed_vocab_size"] is None:
        checks.hold(
            "observed_identity",
            f"{label}: no observed_vocab_size on the latest "
            "successful probe; holding")
    elif model["vocab_size"] is not None \
            and row["observed_vocab_size"] != model["vocab_size"]:
        checks.not_ready(
            "observed_identity",
            f"{label}: observed vocab_size "
            f"{row['observed_vocab_size']} differs from the "
            f"model vocabulary size {model['vocab_size']}; not "
            "ready, because the loaded tokenizer is not the "
            "pinned one")
    else:
        checks.ok(
            "observed_identity",
            f"{label}: observed vocab_size matches the model "
            "identity")
    verified = row["verified_surfaces"]
    if verified is None:
        checks.hold(
            "probe_coverage",
            f"{label}: no verified_surfaces recorded on the "
            "latest successful probe; holding, because a probe "
            "verified nowhere says nothing about the surfaces "
            "that serve the model")
        return summary
    summary["verified_surfaces"] = list(verified)
    duplicates = sorted({name for name in verified
                         if verified.count(name) > 1})
    if duplicates:
        checks.hold(
            "probe_coverage",
            f"{label}: duplicate verified surface names "
            f"{', '.join(duplicates)}; holding")
    unknown = sorted(set(verified) - set(surface_names))
    if unknown and surface_names:
        checks.hold(
            "probe_coverage",
            f"{label}: verified surfaces "
            f"{', '.join(unknown)} are not declared surfaces; "
            "holding, because the probe may have checked a "
            "different deployment")
    missing = [name for name in surface_names
               if name not in verified]
    if missing:
        checks.hold(
            "probe_coverage",
            f"{label}: latest successful probe did not verify "
            f"surfaces {', '.join(missing)}; holding until a "
            "probe covers every declared surface")
    elif surface_names and not duplicates and not unknown:
        checks.ok(
            "probe_coverage",
            f"{label}: verified all {len(surface_names)} "
            "declared surfaces")
    return summary


def evaluate_tokenizer_pinning(
    model: Mapping | None = None,
    surfaces: Sequence[Mapping] | None = None,
    probes: Sequence[Mapping] | None = None,
    evaluated_at: str | None = None,
    thresholds: TokenizerGateThresholds | Mapping | None = None,
) -> dict:
    """Judge whether a served model is pinned to its tokenizer.

    ``model`` is an identity mapping with ``name``, ``version``,
    ``environment``, ``tokenizer_name``, ``tokenizer_version``,
    ``tokenizer_revision``, ``tokenizer_digest``,
    ``chat_template_digest``, ``vocab_size``, ``bos_token_id``,
    ``eos_token_id``, ``pad_token_id``, ``stop_token_ids``, and
    ``max_context_tokens``. ``surfaces`` lists every serving
    surface, each with ``name`` plus the same pairing fields
    under ``model_name`` and ``model_version``. ``probes`` is the
    golden probe ledger: records with ``probe_id``,
    ``model_name``, ``model_version``, ``environment``, both
    digests, ``completed_at``, ``outcome`` (success, failure, or
    partial), ``verified_surfaces``, ``failed_surfaces``,
    ``observed_eos_token_id``, ``observed_vocab_size``, and the
    expected and observed golden token digests. ``evaluated_at``
    is the ISO 8601 time probe age is judged at; it is an input,
    not the wall clock, so the same ledger always gives the same
    verdict. ``thresholds`` is a ``TokenizerGateThresholds`` or a
    mapping of overrides.

    Returns a report with ``verdict`` (``ready``, ``hold``, or
    ``not_ready``), per check rows, a probe ``summary``, the
    non-passing ``reasons``, and the effective ``thresholds``.
    Missing or thin evidence holds; a measured violation is not
    ready even when other evidence is missing.
    """
    if thresholds is None:
        limits = TokenizerGateThresholds()
    elif isinstance(thresholds, TokenizerGateThresholds):
        limits = thresholds
    else:
        limits = TokenizerGateThresholds.from_dict(thresholds)

    evaluated = _parse_time(evaluated_at)
    checks = _Checks()
    model_id = _read_model(model, checks, limits)
    surface_summary = _check_surfaces(
        surfaces, model_id, checks, limits)
    surface_names = surface_summary.pop("surface_names")

    rows = _read_probes(probes, model_id, checks)
    pinned = [row for row in rows if row["pinned"]]
    summary = {
        "n_probes": len(rows),
        "n_pinned_probes": len(pinned),
        "pinned_successes": None,
        "success_rate": None,
        "success_rate_ci_low": None,
        "success_rate_ci_high": None,
        "latest_pinned_probe": None,
        "latest_completed_at": None,
        "latest_age_days": None,
        "verified_surfaces": None,
        **surface_summary,
    }
    if rows and not pinned:
        checks.hold(
            "probes",
            f"{len(rows)} probe(s) supplied but none pinned to "
            f"model {model_id['name']} version "
            f"{model_id['version']} in "
            f"{model_id['environment']}; holding, because a "
            "probe of another model, version, or environment "
            "does not vouch for this pairing")
    if pinned:
        judged = [row for row in pinned if row["outcome"] is not None]
        successes = [row for row in judged
                     if row["outcome"] == "success"]
        summary["pinned_successes"] = len(successes)
        if len(pinned) < limits.min_probes:
            checks.hold(
                "probe_count",
                f"{len(pinned)} pinned probe(s), below the "
                f"minimum {limits.min_probes}; holding instead "
                "of judging a pairing on a thin ledger")
        if judged:
            low, high = _wilson_interval(
                len(successes), len(judged), float(limits.confidence))
            summary["success_rate"] = len(successes) / len(judged)
            summary["success_rate_ci_low"] = low
            summary["success_rate_ci_high"] = high
            floor = float(limits.min_success_rate)
            if low >= floor:
                checks.ok(
                    "probe_success_rate",
                    f"pinned probes {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} clears the floor {floor:g} on "
                    "the whole interval")
            elif high < floor:
                checks.not_ready(
                    "probe_success_rate",
                    f"pinned probes {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} sits below the floor {floor:g} "
                    "on the whole interval; not ready")
            else:
                checks.hold(
                    "probe_success_rate",
                    f"pinned probes {len(successes)}/"
                    f"{len(judged)} succeeded, interval {low:.3f} "
                    f"to {high:.3f} straddles the floor {floor:g}; "
                    "holding for more probes instead of reading a "
                    "small clean ledger as proof")
        dated = [row for row in pinned
                 if row["completed_at"] is not None]
        latest = max(dated, key=lambda row: row["completed_at"],
                     default=None)
        if latest is not None:
            summary["latest_pinned_probe"] = latest["probe_id"]
            summary["latest_completed_at"] = \
                latest["completed_at"].isoformat()
            if latest["outcome"] in ("failure", "partial"):
                checks.not_ready(
                    "latest_probe",
                    f"latest pinned probe {latest['probe_id']} "
                    f"ended in {latest['outcome']}; not ready, "
                    "because the most recent evidence is the "
                    "state of the pairing now, whatever older "
                    "probes did")
            elif latest["outcome"] == "success":
                checks.ok(
                    "latest_probe",
                    f"latest pinned probe {latest['probe_id']} "
                    "succeeded")
            if evaluated is None:
                checks.hold(
                    "probe_recency",
                    "evaluated_at missing or not an ISO 8601 "
                    "timestamp; holding, because probe age cannot "
                    "be judged without a stated evaluation time")
            else:
                age_days = (evaluated - latest["completed_at"]) \
                    .total_seconds() / 86400.0
                summary["latest_age_days"] = age_days
                if age_days < 0:
                    checks.hold(
                        "probe_recency",
                        f"latest pinned probe "
                        f"{latest['probe_id']} is dated after the "
                        "evaluation time; holding, because the "
                        "ledger clock and the evaluation clock "
                        "disagree")
                elif age_days > float(limits.max_probe_age_days):
                    checks.hold(
                        "probe_recency",
                        f"latest pinned probe "
                        f"{latest['probe_id']} is {age_days:.3g} "
                        "days old, past the maximum "
                        f"{float(limits.max_probe_age_days):g}; "
                        "holding until the pairing is probed "
                        "again")
                else:
                    checks.ok(
                        "probe_recency",
                        f"latest pinned probe "
                        f"{latest['probe_id']} is {age_days:.3g} "
                        "days old, inside the maximum")
            if limits.required_environment is not None:
                if latest["environment"] \
                        != limits.required_environment:
                    checks.hold(
                        "probe_environment",
                        f"latest pinned probe ran in "
                        f"{latest['environment']}, not the "
                        f"required {limits.required_environment}; "
                        "holding until the pairing is probed "
                        "where it serves")
                else:
                    checks.ok(
                        "probe_environment",
                        f"latest pinned probe ran in "
                        f"{latest['environment']}")
        successful_dated = [row for row in successes
                            if row["completed_at"] is not None]
        latest_success = max(
            successful_dated, key=lambda row: row["completed_at"],
            default=None)
        if latest_success is not None:
            summary.update(_check_latest_success(
                latest_success, model_id, surface_names, checks))
        elif judged:
            checks.hold(
                "golden_output",
                "no successful pinned probe to read the golden "
                "output from; holding")

    if any(row["status"] == "not_ready" for row in checks.rows):
        verdict = "not_ready"
    elif any(row["status"] == "hold" for row in checks.rows):
        verdict = "hold"
    else:
        verdict = "ready"
    return {
        "verdict": verdict,
        "model": model_id,
        "checks": checks.rows,
        "summary": summary,
        "reasons": [row["reason"] for row in checks.rows
                    if row["status"] != "ok"],
        "thresholds": limits.to_dict(),
    }


def format_tokenizer_pinning(report: Mapping) -> str:
    """One verdict line plus one line per check."""
    lines = [f"Tokenizer pinning verdict: {report['verdict']}"]
    summary = report.get("summary", {})
    if summary.get("n_pinned_probes"):
        lines.append(
            f"  pinned probes: {summary['n_pinned_probes']} of "
            f"{summary['n_probes']} supplied")
    for row in report.get("checks", []):
        lines.append(f"  [{row['status']}] {row['reason']}")
    return "\n".join(lines)
