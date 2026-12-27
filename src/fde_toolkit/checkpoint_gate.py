"""Checkpoint promotion gate: promote, hold, or reject a fine-tune.

The other gates judge a candidate at serving time. A fine-tuned or
post-trained checkpoint needs a decision before that, and it fails
in ways serving signals cannot see. Its eval score can be inflated
because eval cases leaked into the training data, exactly, nearly,
by shared source document, or by shared record id. Its headline
score can rise while one slice quietly collapses, which is how
catastrophic forgetting ships. And the artifact itself can be the
wrong one: trained from a different parent than claimed, tokenized
differently from the baseline it was compared against, or recorded
with no lineage at all, so nobody can say what produced it.

That is this gate. It takes the candidate checkpoint lineage, the
baseline identity, paired per case eval scores, and the training
and eval records, and checks four things:

- lineage: checkpoint id, parent, training run, dataset, config,
  and tokenizer digests, step, and declared training record count
  are all present and well formed; the parent is the baseline
  checkpoint, the tokenizer matches the baseline tokenizer, and the
  candidate is not the baseline renamed.
- contamination: no eval record appears in the training records,
  by record id, by exact normalized text, by near duplicate text
  (word shingle containment over distinctive shingles, so an eval
  case embedded in a longer training document still counts, while
  boilerplate shingles shared by much of the training set do not
  inflate similarity between templated records), or by shared
  group id, which catches a source document split across train
  and eval even when no single record matches.
- eval regression: the paired candidate minus baseline score
  difference, overall and per slice, judged as a non-inferiority
  test against margins. The whole confidence interval inside the
  margin passes, entirely beyond it rejects, and straddling it
  holds for a larger eval set. Slices are where forgetting shows
  up, so a slice can reject a checkpoint whose headline improved.
- manifest agreement: the records supplied are the records the
  lineage declares, and the cases scored are the eval records
  checked for contamination. A gate that checks one eval set and
  scores another proves nothing.

Missing evidence holds: absent lineage fields, absent training or
eval records, partial text coverage, undersized eval sets, missing
required slices, duplicate ids, and an interval straddling a margin
all hold with explicit reasons. A measured violation rejects even
when other evidence is missing, because an exact leaked eval case
or a tokenizer mismatch is definitive on its own; the reasons list
still names every hold next to the rejection. Record ids must be
globally unique across training and eval records, so prefix them
per split if each split numbers its own rows.

Limits, stated plainly. Text comparison is lexical: normalization
folds case, punctuation, and whitespace, and shingle containment
catches copies and light edits, but a paraphrased or translated
eval case will not be flagged, and neither will contamination that
arrived through the base model pretraining data, which this gate
never sees. Supplied text hashes are compared as supplied, so both
sides must use the same hashing; near duplicate checking needs the
text itself unless the caller explicitly waives it. Intervals are
normal approximations with no multiple comparison correction across
slices. Scores are whatever the caller recorded per case. A promote
verdict proves only that the supplied records cleared the supplied
margins; it does not prove the training data was licensed, consented,
or free of problems this gate does not check.
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class CheckpointGateThresholds:
    """Margins and evidence floors for ``evaluate_checkpoint_promotion``.

    ``max_overall_regression`` and ``max_slice_regression`` are the
    largest paired score drops (candidate minus baseline, scores in
    [0, 1]) tolerated overall and per slice. ``min_candidate_score``
    optionally floors the candidate mean score; unset means not
    checked. ``max_contamination_rate`` and
    ``max_group_leakage_rate`` cap the share of eval records found
    in training by id, text, or group; both default to zero.
    ``near_duplicate_threshold`` is the word shingle containment at
    or above which two records count as near duplicates, over
    shingles of ``shingle_size`` words. Shingles appearing in more
    than 5 percent of training records (at least 50) count as
    boilerplate and are excluded from containment, so a shared
    template does not make every pair of records look alike; exact
    copies are still caught by the exact check. ``confidence`` is the two
    sided level for every interval. ``min_eval_cases`` and
    ``min_slice_cases`` are the smallest samples a verdict may rest
    on; slices below the slice minimum are reported but only hold
    the verdict when named in ``required_slices``, which is also how
    retention slices are declared. ``min_coverage`` floors text
    coverage, scored case coverage, and manifest coverage.
    ``require_near_duplicate_check`` holds the verdict when text is
    missing on too many records to run the near duplicate check;
    set it to False only when exact hash comparison is the intended
    check. ``max_pairs_examined`` caps near duplicate candidate
    pairs; exceeding it holds rather than silently passing an
    incomplete search.
    """

    max_overall_regression: float = 0.01
    max_slice_regression: float = 0.03
    min_candidate_score: float | None = None
    max_contamination_rate: float = 0.0
    max_group_leakage_rate: float = 0.0
    near_duplicate_threshold: float = 0.8
    shingle_size: int = 5
    confidence: float = 0.95
    min_eval_cases: int = 100
    min_slice_cases: int = 30
    min_coverage: float = 0.95
    required_slices: tuple = ()
    require_near_duplicate_check: bool = True
    max_pairs_examined: int = 2_000_000

    def __post_init__(self) -> None:
        for name in ("max_overall_regression", "max_slice_regression",
                     "max_contamination_rate",
                     "max_group_leakage_rate"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.min_candidate_score is not None and (
                not _is_number(self.min_candidate_score)
                or not 0.0 <= self.min_candidate_score <= 1.0):
            raise ValueError("min_candidate_score must be in [0, 1] or None")
        if not _is_number(self.near_duplicate_threshold) \
                or not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError(
                "near_duplicate_threshold must be in the range (0, 1]")
        if not isinstance(self.shingle_size, int) \
                or isinstance(self.shingle_size, bool) \
                or not 2 <= self.shingle_size <= 16:
            raise ValueError("shingle_size must be an integer in [2, 16]")
        if not _is_number(self.confidence) \
                or not 0.5 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0.5 and 1.0")
        for name in ("min_eval_cases", "min_slice_cases",
                     "max_pairs_examined"):
            value = getattr(self, name)
            if not isinstance(value, int) \
                    or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not _is_number(self.min_coverage) \
                or not 0.0 < self.min_coverage <= 1.0:
            raise ValueError("min_coverage must be in the range (0, 1]")
        slices = self.required_slices
        if isinstance(slices, str) or not isinstance(slices, (tuple, list)) \
                or not all(isinstance(s, str) and s for s in slices):
            raise ValueError(
                "required_slices must be a list of non-empty strings")
        object.__setattr__(self, "required_slices", tuple(slices))
        if not isinstance(self.require_near_duplicate_check, bool):
            raise ValueError(
                "require_near_duplicate_check must be a boolean")

    @classmethod
    def from_dict(cls, data: Mapping) -> "CheckpointGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown checkpoint gate thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_slices"] = list(self.required_slices)
        return data


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _text_id(record: Mapping, keys: Sequence[str]) -> str | None:
    for key in keys:
        value = record.get(key)
        if value is None or isinstance(value, bool):
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _digest(value: object) -> str | None:
    """Normalized SHA-256 hex digest, or None when malformed."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    return text if _DIGEST_RE.match(text) else None


def _tokens(text: object) -> list[str]:
    if not isinstance(text, str):
        return []
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_RE.findall(folded)


def _record_text(record: Mapping) -> str | None:
    for key in ("text", "content"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    parts = []
    for key in ("prompt", "completion", "question", "answer",
                "input", "output"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    return "\n".join(parts) if parts else None


def _normalise_record(record: object) -> dict | None:
    """One train or eval record, or None when it is not a mapping."""
    if not isinstance(record, Mapping):
        return None
    tokens = _tokens(_record_text(record))
    supplied_hash = None
    for key in ("text_hash", "content_hash", "sha256"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            supplied_hash = value.strip().lower()
            if supplied_hash.startswith("sha256:"):
                supplied_hash = supplied_hash[len("sha256:"):]
            break
    return {
        "id": _text_id(record, ("id", "record_id", "case_id")),
        "group_id": _text_id(
            record, ("group_id", "source_id", "document_id")),
        "tokens": tokens,
        "text_digest": (
            hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()
            if tokens else None),
        "supplied_hash": supplied_hash,
    }


def _shingles(tokens: Sequence[str], size: int) -> set:
    if not tokens:
        return set()
    if len(tokens) < size:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + size])
            for i in range(len(tokens) - size + 1)}


def _containment(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _z(confidence: float) -> float:
    return statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)


def _mean_interval(values: Sequence[float],
                   confidence: float) -> tuple[float, float, float]:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return mean, mean, mean
    half = _z(confidence) * statistics.stdev(values) / math.sqrt(n)
    return mean, mean - half, mean + half


def _check(name: str, status: str, observed, ci_low, ci_high, budget,
           n: int, coverage, reason: str) -> dict:
    return {
        "name": name,
        "status": status,
        "observed": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "budget": budget,
        "n": n,
        "coverage": coverage,
        "reason": reason,
    }


def _judge_regression(name: str, label: str, diffs: Sequence[float],
                      margin: float, confidence: float) -> dict:
    """Non-inferiority judgement on paired score differences."""
    observed, ci_low, ci_high = _mean_interval(diffs, confidence)
    floor = -margin
    if ci_low >= floor:
        status = "pass"
        reason = (
            f"{label} paired score change {observed:.4g} with interval "
            f"[{ci_low:.4g}, {ci_high:.4g}] sits inside the allowed "
            f"regression {margin:.4g}")
    elif ci_high < floor:
        status = "fail"
        reason = (
            f"{label} paired score change {observed:.4g} with interval "
            f"[{ci_low:.4g}, {ci_high:.4g}] sits entirely beyond the "
            f"allowed regression {margin:.4g}")
    else:
        status = "hold"
        reason = (
            f"{label} paired score change {observed:.4g} with interval "
            f"[{ci_low:.4g}, {ci_high:.4g}] straddles the allowed "
            f"regression {margin:.4g}; the eval set cannot tell yet, "
            f"holding for more cases")
    return _check(name, status, observed, ci_low, ci_high, floor,
                  len(diffs), None, reason)


def _score_value(record: Mapping, keys: Sequence[str]) -> float | None:
    for key in keys:
        value = record.get(key)
        if _is_number(value) and 0.0 <= float(value) <= 1.0:
            return float(value)
        if value is not None:
            return None
    return None


def _paired_scores(scores, baseline_scores, candidate_scores):
    """Join score inputs into paired rows plus integrity counts.

    Returns (rows, problems) where each row carries case_id, slice,
    baseline, and candidate scores, and problems counts malformed
    rows, duplicate case ids, and unmatched ids.
    """
    problems = {"malformed": 0, "duplicate_case_ids": 0,
                "unmatched_case_ids": 0}
    rows = []
    if scores is not None:
        seen = set()
        for item in scores:
            if not isinstance(item, Mapping):
                problems["malformed"] += 1
                continue
            case_id = _text_id(item, ("case_id", "id", "record_id"))
            baseline = _score_value(
                item, ("baseline_score", "base_score", "baseline"))
            candidate = _score_value(
                item, ("candidate_score", "candidate"))
            if case_id is None or baseline is None or candidate is None:
                problems["malformed"] += 1
                continue
            if case_id in seen:
                problems["duplicate_case_ids"] += 1
                continue
            seen.add(case_id)
            rows.append({
                "case_id": case_id,
                "slice": _text_id(item, ("slice", "category"))
                or "unsliced",
                "baseline": baseline,
                "candidate": candidate,
            })
        return rows, problems

    def side(records):
        parsed = {}
        for item in records or []:
            if not isinstance(item, Mapping):
                problems["malformed"] += 1
                continue
            case_id = _text_id(item, ("case_id", "id", "record_id"))
            score = _score_value(item, ("score", "value"))
            if case_id is None or score is None:
                problems["malformed"] += 1
                continue
            if case_id in parsed:
                problems["duplicate_case_ids"] += 1
                continue
            parsed[case_id] = {
                "score": score,
                "slice": _text_id(item, ("slice", "category")),
            }
        return parsed

    baseline_side = side(baseline_scores)
    candidate_side = side(candidate_scores)
    for case_id in sorted(set(baseline_side) | set(candidate_side)):
        if case_id not in baseline_side or case_id not in candidate_side:
            problems["unmatched_case_ids"] += 1
            continue
        base = baseline_side[case_id]
        cand = candidate_side[case_id]
        if base["slice"] and cand["slice"] \
                and base["slice"] != cand["slice"]:
            problems["malformed"] += 1
            continue
        rows.append({
            "case_id": case_id,
            "slice": cand["slice"] or base["slice"] or "unsliced",
            "baseline": base["score"],
            "candidate": cand["score"],
        })
    return rows, problems


def _lineage_check(candidate, baseline):
    """Lineage completeness and identity agreement.

    Returns (check, declared_train_count). Missing or malformed
    fields hold; a parent, tokenizer, or identity mismatch against
    the baseline fails, because the artifact is definitively not
    what the comparison claims.
    """
    cand = candidate if isinstance(candidate, Mapping) else {}
    base = baseline if isinstance(baseline, Mapping) else {}
    missing = []
    for key in ("checkpoint_id", "parent_checkpoint_id",
                "training_run_id"):
        if not _text_id(cand, (key,)):
            missing.append(key)
    digests = {}
    for key in ("dataset_digest", "config_digest", "tokenizer_digest"):
        digests[key] = _digest(cand.get(key))
        if digests[key] is None:
            missing.append(f"{key} (64 hex SHA-256)")
    step = cand.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        missing.append("step (positive integer)")
    declared = cand.get("train_record_count")
    if not isinstance(declared, int) or isinstance(declared, bool) \
            or declared < 1:
        missing.append("train_record_count (positive integer)")
        declared = None
    if not _text_id(base, ("checkpoint_id",)):
        missing.append("baseline checkpoint_id")
    base_tokenizer = _digest(base.get("tokenizer_digest"))
    if base_tokenizer is None:
        missing.append("baseline tokenizer_digest (64 hex SHA-256)")

    failures = []
    checkpoint_id = _text_id(cand, ("checkpoint_id",))
    parent_id = _text_id(cand, ("parent_checkpoint_id",))
    baseline_id = _text_id(base, ("checkpoint_id",))
    if checkpoint_id and checkpoint_id == parent_id:
        failures.append("candidate is its own parent")
    if checkpoint_id and baseline_id and checkpoint_id == baseline_id:
        failures.append(
            "candidate checkpoint id equals the baseline checkpoint id")
    if parent_id and baseline_id and parent_id != baseline_id:
        failures.append(
            "parent checkpoint is not the baseline checkpoint the "
            "eval scores were measured against")
    if digests["tokenizer_digest"] and base_tokenizer \
            and digests["tokenizer_digest"] != base_tokenizer:
        failures.append(
            "candidate tokenizer digest differs from the baseline "
            "tokenizer digest")
    eval_digest = _digest(cand.get("eval_dataset_digest"))
    if eval_digest and digests["dataset_digest"] \
            and eval_digest == digests["dataset_digest"]:
        failures.append(
            "training dataset digest equals the eval dataset digest")

    if failures:
        status = "fail"
        reason = "lineage: " + "; ".join(failures)
        if missing:
            reason += "; also missing " + ", ".join(missing)
    elif missing:
        status = "hold"
        reason = ("lineage: missing or malformed " + ", ".join(missing)
                  + "; an unrecorded checkpoint cannot be promoted, "
                  "holding")
    else:
        status = "pass"
        reason = (
            "lineage: parent, tokenizer, dataset, config, run, and "
            "step recorded and consistent with the baseline")
    check = _check("lineage", status, None, None, None, None, 0, None,
                   reason)
    return check, declared


def _contamination(train_rows, eval_rows, limits):
    """Exact, near duplicate, id, and group overlap between splits.

    Returns (checks, summary fields, examples). Rates use all eval
    records as the denominator, so a rate found on partial text
    coverage is a lower bound: exceeding the cap on a lower bound
    fails outright, while staying under it on partial coverage
    holds instead of passing.
    """
    train_by_id = {}
    duplicate_train_ids = 0
    for row in train_rows:
        if row["id"] is None:
            continue
        if row["id"] in train_by_id:
            duplicate_train_ids += 1
            continue
        train_by_id[row["id"]] = row
    eval_by_id = {}
    duplicate_eval_ids = 0
    for row in eval_rows:
        if row["id"] is None:
            continue
        if row["id"] in eval_by_id:
            duplicate_eval_ids += 1
            continue
        eval_by_id[row["id"]] = row
    train_unique = list(train_by_id.values())
    eval_unique = list(eval_by_id.values())
    n_eval = len(eval_unique)

    contaminated = {}
    examples = []

    def flag(eval_id, train_id, kind, similarity):
        if eval_id not in contaminated:
            contaminated[eval_id] = kind
            if len(examples) < 5:
                examples.append({
                    "eval_id": eval_id,
                    "train_id": train_id,
                    "kind": kind,
                    "similarity": similarity,
                })

    # Shared record ids: the same row on both sides of the split.
    for eval_id in sorted(set(eval_by_id) & set(train_by_id)):
        flag(eval_id, eval_id, "shared_record_id", 1.0)

    # Exact normalized text and supplied hash matches.
    train_digests = {}
    train_hashes = {}
    for row in train_unique:
        if row["text_digest"]:
            train_digests.setdefault(row["text_digest"], row["id"])
        if row["supplied_hash"]:
            train_hashes.setdefault(row["supplied_hash"], row["id"])
    for row in eval_unique:
        if row["text_digest"] in train_digests:
            flag(row["id"], train_digests[row["text_digest"]],
                 "exact_text", 1.0)
        elif row["supplied_hash"] in train_hashes:
            flag(row["id"], train_hashes[row["supplied_hash"]],
                 "exact_hash", 1.0)

    # Near duplicates by shingle containment, through an inverted
    # index so only records sharing a shingle are ever compared.
    size = limits.shingle_size
    train_shingles = {}
    train_token_sets = {}
    for row in train_unique:
        train_shingles[row["id"]] = _shingles(row["tokens"], size)
        train_token_sets[row["id"]] = set(row["tokens"])
    # Boilerplate shingles appear across much of the training set:
    # a shared prompt template, a standard disclaimer. Counting
    # them would make every templated pair look similar and every
    # pair a candidate, so containment runs over distinctive
    # shingles. Exact copies are caught before this, by digest.
    document_frequency = defaultdict(int)
    for shingles in train_shingles.values():
        for shingle in shingles:
            document_frequency[shingle] += 1
    boilerplate_limit = max(50, 0.05 * len(train_unique))
    boilerplate = {shingle for shingle, count
                   in document_frequency.items()
                   if count > boilerplate_limit}
    train_distinctive = {
        record_id: shingles - boilerplate
        for record_id, shingles in train_shingles.items()}
    shingle_index = defaultdict(list)
    short_train_index = defaultdict(list)
    for row in train_unique:
        for shingle in train_distinctive[row["id"]]:
            shingle_index[shingle].append(row["id"])
        if 0 < len(row["tokens"]) < size:
            for token in train_token_sets[row["id"]]:
                short_train_index[token].append(row["id"])
    short_eval = [row for row in eval_unique
                  if 0 < len(row["tokens"]) < size]
    train_token_index = defaultdict(list)
    if short_eval:
        for row in train_unique:
            for token in train_token_sets[row["id"]]:
                train_token_index[token].append(row["id"])

    pairs_examined = 0
    search_incomplete = False
    max_similarity = 0.0
    for row in eval_unique:
        if search_incomplete:
            break
        if not row["tokens"]:
            continue
        eval_shingles = _shingles(row["tokens"], size)
        eval_distinctive = eval_shingles - boilerplate
        eval_tokens = set(row["tokens"])
        candidate_ids = set()
        if len(row["tokens"]) >= size:
            for shingle in eval_distinctive:
                candidate_ids.update(shingle_index.get(shingle, ()))
            for token in eval_tokens:
                candidate_ids.update(short_train_index.get(token, ()))
        else:
            for token in eval_tokens:
                candidate_ids.update(train_token_index.get(token, ()))
        for train_id in candidate_ids:
            pairs_examined += 1
            if pairs_examined > limits.max_pairs_examined:
                search_incomplete = True
                break
            if len(row["tokens"]) >= size \
                    and len(train_by_id[train_id]["tokens"]) >= size:
                # A record made only of boilerplate has no
                # distinctive shingles; fall back to the full sets
                # for that pair rather than calling it clean.
                if eval_distinctive and train_distinctive[train_id]:
                    similarity = _containment(
                        eval_distinctive, train_distinctive[train_id])
                else:
                    similarity = _containment(
                        eval_shingles, train_shingles[train_id])
            else:
                similarity = _containment(
                    eval_tokens, train_token_sets[train_id])
            max_similarity = max(max_similarity, similarity)
            if similarity >= limits.near_duplicate_threshold:
                flag(row["id"], train_id, "near_duplicate",
                     round(similarity, 4))

    train_text = sum(1 for row in train_unique if row["tokens"])
    eval_text = sum(1 for row in eval_unique if row["tokens"])
    text_coverage = min(
        train_text / len(train_unique) if train_unique else 0.0,
        eval_text / n_eval if n_eval else 0.0)
    hash_coverage = min(
        sum(1 for row in train_unique if row["supplied_hash"])
        / len(train_unique) if train_unique else 0.0,
        sum(1 for row in eval_unique if row["supplied_hash"])
        / n_eval if n_eval else 0.0)
    rate = len(contaminated) / n_eval if n_eval else 0.0
    if rate > limits.max_contamination_rate:
        status = "fail"
        reason = (
            f"contamination: {len(contaminated)} of {n_eval} eval "
            f"records found in training (rate {rate:.4g}, cap "
            f"{limits.max_contamination_rate:.4g}); the eval score is "
            f"inflated by leaked cases")
    elif not train_unique or not eval_unique:
        status = "hold"
        reason = (
            "contamination: training or eval records missing, so "
            "leakage cannot be checked; holding")
    elif search_incomplete:
        status = "hold"
        reason = (
            f"contamination: near duplicate search exceeded "
            f"{limits.max_pairs_examined} candidate pairs and stopped "
            f"incomplete; an unfinished search cannot certify the "
            f"split, holding")
    elif limits.require_near_duplicate_check \
            and text_coverage < limits.min_coverage:
        status = "hold"
        reason = (
            f"contamination: text coverage {text_coverage:.4g} below "
            f"the minimum {limits.min_coverage:.4g}, so the near "
            f"duplicate check cannot run on every record; holding. "
            f"Supply the text, or waive the check explicitly and "
            f"rely on exact hashes")
    elif not limits.require_near_duplicate_check \
            and text_coverage < limits.min_coverage \
            and hash_coverage < limits.min_coverage:
        status = "hold"
        reason = (
            f"contamination: neither text coverage "
            f"{text_coverage:.4g} nor hash coverage "
            f"{hash_coverage:.4g} reaches the minimum "
            f"{limits.min_coverage:.4g}; holding")
    else:
        status = "pass"
        checked = ("exact and near duplicate text"
                   if text_coverage >= limits.min_coverage
                   else "exact hashes, near duplicate check waived "
                   "by the caller")
        reason = (
            f"contamination: {len(contaminated)} of {n_eval} eval "
            f"records found in training by shared id or {checked} "
            f"(rate {rate:.4g}, cap "
            f"{limits.max_contamination_rate:.4g})")
    checks = [_check(
        "contamination", status, rate, None, None,
        limits.max_contamination_rate, n_eval, text_coverage, reason)]

    # Group leakage: one source document on both sides of the split.
    train_groups = {row["group_id"] for row in train_unique
                    if row["group_id"]}
    eval_grouped = [row for row in eval_unique if row["group_id"]]
    leaked = [row for row in eval_grouped
              if row["group_id"] in train_groups]
    group_rate = len(leaked) / n_eval if n_eval else 0.0
    if group_rate > limits.max_group_leakage_rate:
        group_status = "fail"
        group_reason = (
            f"group leakage: {len(leaked)} of {n_eval} eval records "
            f"share a group id with training records (rate "
            f"{group_rate:.4g}, cap "
            f"{limits.max_group_leakage_rate:.4g}); the split cut "
            f"through source documents")
    elif bool(train_groups) != bool(eval_grouped):
        group_status = "hold"
        group_reason = (
            "group leakage: group ids supplied on only one side of "
            "the split, so shared source documents cannot be "
            "checked; holding")
    elif not train_groups:
        group_status = "pass"
        group_reason = (
            "group leakage: no group ids supplied on either side, "
            "so this check did not run; supply group ids when "
            "records come from shared source documents")
    else:
        group_status = "pass"
        group_reason = (
            f"group leakage: {len(leaked)} of {n_eval} eval records "
            f"share a group id with training (rate {group_rate:.4g}, "
            f"cap {limits.max_group_leakage_rate:.4g})")
    checks.append(_check(
        "group_leakage", group_status, group_rate, None, None,
        limits.max_group_leakage_rate, n_eval, None, group_reason))

    summary = {
        "n_train_records": len(train_unique),
        "n_eval_records": n_eval,
        "contaminated_eval_records": len(contaminated),
        "contamination_rate": rate,
        "group_leakage_records": len(leaked),
        "group_leakage_rate": group_rate,
        "max_near_duplicate_similarity": max_similarity,
        "pairs_examined": pairs_examined,
        "boilerplate_shingles": len(boilerplate),
        "near_duplicate_search_incomplete": search_incomplete,
        "text_coverage": text_coverage,
        "duplicate_train_ids": duplicate_train_ids,
        "duplicate_eval_ids": duplicate_eval_ids,
        "train_ids": set(train_by_id),
        "eval_ids": set(eval_by_id),
    }
    return checks, summary, examples


def evaluate_checkpoint_promotion(
    candidate: Mapping | None = None,
    baseline: Mapping | None = None,
    scores: Iterable | None = None,
    baseline_scores: Iterable | None = None,
    candidate_scores: Iterable | None = None,
    train_records: Iterable | None = None,
    eval_records: Iterable | None = None,
    thresholds: CheckpointGateThresholds | Mapping | None = None,
) -> dict:
    """Judge a fine-tuned checkpoint for promotion.

    ``candidate`` is the lineage mapping described in the module
    docs; ``baseline`` carries the baseline ``checkpoint_id`` and
    ``tokenizer_digest``. Scores come either as paired ``scores``
    rows (``case_id``, ``slice``, ``baseline_score``,
    ``candidate_score``) or as ``baseline_scores`` and
    ``candidate_scores`` lists joined on ``case_id``; scores are in
    [0, 1]. ``train_records`` and ``eval_records`` are mappings with
    ``id``, ``text`` (or prompt and completion style fields), and
    optional ``group_id`` and ``text_hash``. Ids must be globally
    unique across both splits.

    Returns a report with ``verdict`` (``promote``, ``hold``, or
    ``reject``), one check per guardrail, a ``summary`` including
    per slice paired changes and contamination counts, up to five
    contamination ``examples`` by record id (never record text), and
    ``reasons`` for every check that did not pass.
    """
    if thresholds is None:
        limits = CheckpointGateThresholds()
    elif isinstance(thresholds, CheckpointGateThresholds):
        limits = thresholds
    else:
        limits = CheckpointGateThresholds.from_dict(thresholds)

    rows, score_problems = _paired_scores(
        scores, baseline_scores, candidate_scores)
    train_rows = []
    malformed_train = 0
    for record in train_records or []:
        row = _normalise_record(record)
        if row is None or row["id"] is None:
            malformed_train += 1
        else:
            train_rows.append(row)
    eval_rows = []
    malformed_eval = 0
    for record in eval_records or []:
        row = _normalise_record(record)
        if row is None or row["id"] is None:
            malformed_eval += 1
        else:
            eval_rows.append(row)

    checks = []
    lineage, declared_train = _lineage_check(candidate, baseline)
    checks.append(lineage)

    contamination_checks, contamination, examples = _contamination(
        train_rows, eval_rows, limits)
    checks.extend(contamination_checks)

    # Manifest agreement: supplied records against declared counts,
    # and scored cases against the eval records just checked.
    manifest_problems = []
    if declared_train is not None and contamination["n_train_records"]:
        ratio = contamination["n_train_records"] / declared_train
        if ratio < limits.min_coverage:
            manifest_problems.append(
                f"supplied {contamination['n_train_records']} unique "
                f"training records against {declared_train} declared "
                f"(coverage {ratio:.4g}, minimum "
                f"{limits.min_coverage:.4g}); contamination was "
                f"checked on a sample, not the training set")
        elif ratio > 1.0:
            manifest_problems.append(
                f"supplied {contamination['n_train_records']} unique "
                f"training records but the lineage declares "
                f"{declared_train}; the records and the manifest "
                f"disagree")
    scored_ids = {row["case_id"] for row in rows}
    eval_ids = contamination["eval_ids"]
    if rows and eval_ids:
        scored_coverage = len(scored_ids & eval_ids) / len(eval_ids)
        checked_coverage = len(scored_ids & eval_ids) / len(scored_ids)
        if min(scored_coverage, checked_coverage) < limits.min_coverage:
            manifest_problems.append(
                f"scored cases and eval records overlap only "
                f"{len(scored_ids & eval_ids)} ids (eval coverage "
                f"{scored_coverage:.4g}, scored coverage "
                f"{checked_coverage:.4g}, minimum "
                f"{limits.min_coverage:.4g}); the set scored is not "
                f"the set checked for contamination")
    elif rows and not eval_ids:
        manifest_problems.append(
            "no eval records supplied, so the scored cases were "
            "never checked for contamination")
    checks.append(_check(
        "manifest_agreement",
        "hold" if manifest_problems else "pass",
        None, None, None, None, len(rows), None,
        "manifest agreement: " + (
            "; ".join(manifest_problems) + "; holding"
            if manifest_problems else
            "supplied records match the declared training count and "
            "the scored cases are the eval records checked")))

    # Eval integrity: duplicates, malformed rows, and the signature
    # of an eval run that loaded the baseline twice.
    integrity_problems = []
    if score_problems["malformed"]:
        integrity_problems.append(
            f"{score_problems['malformed']} malformed score rows")
    if score_problems["duplicate_case_ids"]:
        integrity_problems.append(
            f"{score_problems['duplicate_case_ids']} duplicate "
            f"scored case ids")
    if score_problems["unmatched_case_ids"]:
        integrity_problems.append(
            f"{score_problems['unmatched_case_ids']} case ids "
            f"present on only one side of the score join")
    if malformed_train or malformed_eval:
        integrity_problems.append(
            f"{malformed_train + malformed_eval} train or eval "
            f"records without a usable id")
    if contamination["duplicate_train_ids"]:
        integrity_problems.append(
            f"{contamination['duplicate_train_ids']} duplicate "
            f"training record ids")
    if contamination["duplicate_eval_ids"]:
        integrity_problems.append(
            f"{contamination['duplicate_eval_ids']} duplicate eval "
            f"record ids")
    eval_digests = [row["text_digest"] for row in eval_rows
                    if row["text_digest"]]
    duplicate_eval_texts = len(eval_digests) - len(set(eval_digests))
    if duplicate_eval_texts:
        integrity_problems.append(
            f"{duplicate_eval_texts} eval records repeat another "
            f"eval record text exactly, inflating the sample")
    diffs = [row["candidate"] - row["baseline"] for row in rows]
    binary = all(row["baseline"] in (0.0, 1.0)
                 and row["candidate"] in (0.0, 1.0) for row in rows)
    if rows and not binary and all(diff == 0.0 for diff in diffs):
        integrity_problems.append(
            "every paired score difference is exactly zero on "
            "non-binary scores, which is the signature of the eval "
            "run loading the baseline twice")
    checks.append(_check(
        "eval_integrity",
        "hold" if integrity_problems else "pass",
        None, None, None, None, len(rows), None,
        "eval integrity: " + (
            "; ".join(integrity_problems) + "; holding"
            if integrity_problems else
            "no duplicate, malformed, or self-contradicting rows")))

    if len(rows) < limits.min_eval_cases:
        checks.append(_check(
            "sample_size", "hold", float(len(rows)), None, None,
            float(limits.min_eval_cases), len(rows), None,
            f"sample covers {len(rows)} scored cases, below the "
            f"minimum {limits.min_eval_cases}; holding"))
    else:
        checks.append(_check(
            "sample_size", "pass", float(len(rows)), None, None,
            float(limits.min_eval_cases), len(rows), None,
            f"sample covers {len(rows)} scored cases, at least the "
            f"minimum {limits.min_eval_cases}"))

    summary = {
        "n_eval_cases": len(rows),
        "baseline_mean_score": (
            statistics.fmean(row["baseline"] for row in rows)
            if rows else None),
        "candidate_mean_score": (
            statistics.fmean(row["candidate"] for row in rows)
            if rows else None),
        "mean_score_change": (
            statistics.fmean(diffs) if diffs else None),
        "slices": {},
        "worst_slice": None,
    }
    for key, value in contamination.items():
        if key not in ("train_ids", "eval_ids"):
            summary[key] = value

    if rows:
        checks.append(_judge_regression(
            "overall_regression", "overall", diffs,
            limits.max_overall_regression, limits.confidence))
    else:
        checks.append(_check(
            "overall_regression", "hold", None, None, None,
            -limits.max_overall_regression, 0, None,
            "overall regression: no scored cases supplied; holding"))

    if limits.min_candidate_score is not None:
        if rows:
            observed, ci_low, ci_high = _mean_interval(
                [row["candidate"] for row in rows], limits.confidence)
            floor = limits.min_candidate_score
            if ci_low >= floor:
                status = "pass"
                reason = (
                    f"candidate mean score {observed:.4g} with "
                    f"interval [{ci_low:.4g}, {ci_high:.4g}] sits at "
                    f"or above the floor {floor:.4g}")
            elif ci_high < floor:
                status = "fail"
                reason = (
                    f"candidate mean score {observed:.4g} with "
                    f"interval [{ci_low:.4g}, {ci_high:.4g}] sits "
                    f"entirely below the floor {floor:.4g}")
            else:
                status = "hold"
                reason = (
                    f"candidate mean score {observed:.4g} with "
                    f"interval [{ci_low:.4g}, {ci_high:.4g}] "
                    f"straddles the floor {floor:.4g}; holding")
            checks.append(_check(
                "candidate_score_floor", status, observed, ci_low,
                ci_high, floor, len(rows), None, reason))
        else:
            checks.append(_check(
                "candidate_score_floor", "hold", None, None, None,
                limits.min_candidate_score, 0, None,
                "candidate score floor: no scored cases supplied; "
                "holding"))

    by_slice = defaultdict(list)
    for row in rows:
        by_slice[row["slice"]].append(row)
    worst = None
    for name in sorted(by_slice):
        slice_rows = by_slice[name]
        slice_diffs = [row["candidate"] - row["baseline"]
                       for row in slice_rows]
        observed, ci_low, ci_high = _mean_interval(
            slice_diffs, limits.confidence)
        judged = len(slice_rows) >= limits.min_slice_cases
        summary["slices"][name] = {
            "n": len(slice_rows),
            "baseline_mean_score": statistics.fmean(
                row["baseline"] for row in slice_rows),
            "candidate_mean_score": statistics.fmean(
                row["candidate"] for row in slice_rows),
            "mean_score_change": observed,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "judged": judged,
        }
        if worst is None or observed < worst[1]:
            worst = (name, observed)
        if judged:
            checks.append(_judge_regression(
                f"slice_regression:{name}", f"slice {name}",
                slice_diffs, limits.max_slice_regression,
                limits.confidence))
    if worst is not None:
        summary["worst_slice"] = {
            "slice": worst[0], "mean_score_change": worst[1]}

    for name in limits.required_slices:
        slice_rows = by_slice.get(name, [])
        if not slice_rows:
            checks.append(_check(
                f"required_slice:{name}", "hold", 0.0, None, None,
                float(limits.min_slice_cases), 0, None,
                f"required slice {name}: no scored cases; a "
                f"retention slice with no evidence cannot pass, "
                f"holding"))
        elif len(slice_rows) < limits.min_slice_cases:
            checks.append(_check(
                f"required_slice:{name}", "hold",
                float(len(slice_rows)), None, None,
                float(limits.min_slice_cases), len(slice_rows), None,
                f"required slice {name}: {len(slice_rows)} scored "
                f"cases, below the slice minimum "
                f"{limits.min_slice_cases}; holding"))

    statuses = {check["status"] for check in checks}
    if "fail" in statuses:
        verdict = "reject"
    elif statuses == {"pass"}:
        verdict = "promote"
    else:
        verdict = "hold"
    cand = candidate if isinstance(candidate, Mapping) else {}
    base = baseline if isinstance(baseline, Mapping) else {}
    return {
        "verdict": verdict,
        "checks": checks,
        "summary": summary,
        "examples": examples,
        "lineage": {
            "checkpoint_id": _text_id(cand, ("checkpoint_id",)),
            "parent_checkpoint_id": _text_id(
                cand, ("parent_checkpoint_id",)),
            "baseline_checkpoint_id": _text_id(
                base, ("checkpoint_id",)),
            "training_run_id": _text_id(cand, ("training_run_id",)),
        },
        "reasons": [c["reason"] for c in checks
                    if c["status"] != "pass"],
        "thresholds": limits.to_dict(),
    }


def format_checkpoint_gate(report: Mapping) -> str:
    """Plain text rendering of a promotion report, for terminals and CI."""
    lines = [f"checkpoint promotion gate: {report['verdict']}"]
    for check in report["checks"]:
        observed = check["observed"]
        rendered = "n/a" if observed is None else f"{observed:.6g}"
        if check["ci_low"] is not None:
            rendered += (f" [{check['ci_low']:.6g}, "
                         f"{check['ci_high']:.6g}]")
        budget = check["budget"]
        budget_text = "n/a" if budget is None else f"{budget:.6g}"
        lines.append(
            f"  [{check['status']:<6}] {check['name']}: "
            f"observed {rendered}, budget {budget_text}, "
            f"n {check['n']}")
    if report["reasons"]:
        lines.append("reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)
