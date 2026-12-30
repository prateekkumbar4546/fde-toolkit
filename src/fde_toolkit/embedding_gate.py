"""Embedding and index promotion gate: promote, hold, or reject.

The RAG eval scores retrieval quality, and the prompt gate decides
whether a prompt version may replace the incumbent. Neither decides
the index question that breaks retrieval quietly: may this new
embedding model and index version take over from the incumbent,
given who writes documents into it, who reads queries from it, how
much of the corpus has actually been re-embedded, and what recall
did on judged queries?

Index failures are mostly agreement failures. A writer embedding
documents with one model while the reader embeds queries with
another produces vectors that share a dimension and nothing else;
nearest neighbours still return, they are just meaningless. The
same holds for a dimension change shipped to the reader before the
writer, unit length vectors read with a dot product threshold tuned
for raw vectors, or a model swapped in place under the same index
version so no record shows the space changed. None of these raise
an error in most vector stores. They read as a quality dip nobody
can explain.

This module checks four things before promotion:

- Identity and agreement. Candidate and incumbent name the same
  index, the candidate version is new (a changed model, dimension,
  normalization, or distance metric under the incumbent version
  rejects as an in-place mutation), and the writer and reader each
  declare the candidate index version, embedding model, dimension,
  normalization, and distance metric. A measured disagreement
  between writer, reader, and candidate rejects, because mixed
  embedding spaces do not get better with more traffic. A missing
  declaration holds.
- Backfill coverage. Indexed documents against the expected corpus
  count, and the stale fraction, against floors. Incomplete
  backfill holds rather than rejects: it can finish, and promoting
  before it does silently drops the unindexed tail from results.
- Probe vectors. A sample of vectors read back from the candidate
  index, checked for the declared dimension, finite values, zero
  vectors, and, when unit normalization is declared, norms near 1.
  Declared settings are claims; probe vectors are evidence. A
  dimension mismatch, a non-finite value, a zero vector, or norms
  far from 1 under a unit claim reject.
- Recall evidence. Judged query suites with candidate and incumbent
  recall at k, pinned to the index versions they measured, judged
  as a non-inferiority test against a stated regression tolerance:
  the whole interval for the change inside the tolerance passes,
  entirely beyond it rejects, and straddling it holds for a larger
  judged set. Hit counts get a Wilson interval from the gate; a
  supplied score needs its own interval and confidence level.

The rollback target, normally the incumbent index kept readable
until the candidate has served, must be recorded before promotion.
Missing evidence of any kind holds with an explicit reason; a
measured violation rejects even when other evidence is missing, and
the reasons list names every hold next to the rejection.

Limits, stated plainly. The gate checks declarations against each
other and against the probe sample supplied; it cannot prove the
writer and reader declarations describe the deployed code, that the
probe sample was drawn from the whole index rather than one healthy
shard, or that the judged queries resemble production queries. A
suite that measures the wrong queries promotes. Recall evidence is
aggregate, so the change interval treats the sides as independent
samples and is wider than a paired analysis; that errs toward
holding. Norm checks catch a normalization claim that is false,
not an embedding space that is rotated, collapsed in a subspace no
probe exercises, or simply worse in ways the judged set misses.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Mapping, Sequence


@dataclass(frozen=True)
class EmbeddingGateThresholds:
    """Thresholds for ``evaluate_embedding_promotion``.

    Defaults are starting points. ``max_recall_regression`` is the
    largest recall drop, in recall points, the candidate may show
    against the incumbent on any suite. ``min_sample_size`` is the
    smallest judged query count per side a verdict may rest on.
    ``required_suites`` names suites that must be present, so a
    missing slice cannot leave only the headline. ``min_coverage``
    is the indexed fraction of the expected corpus required before
    promotion, and ``max_stale_fraction`` caps documents embedded
    from an older source version as a fraction of the expected
    corpus. ``min_probe_vectors`` is the smallest probe sample,
    ``norm_tolerance`` the allowed deviation from unit length, and
    ``max_norm_violation_fraction`` the share of probe vectors
    allowed outside that tolerance under a unit claim.
    ``min_candidate_recall`` is an optional absolute recall floor.
    ``require_rollback_is_incumbent`` tightens the rollback target
    to the incumbent index exactly.
    """

    max_recall_regression: float = 0.01
    min_sample_size: int = 200
    confidence: float = 0.95
    required_suites: tuple = ()
    min_coverage: float = 0.99
    max_stale_fraction: float = 0.01
    min_probe_vectors: int = 32
    norm_tolerance: float = 0.05
    max_norm_violation_fraction: float = 0.0
    min_candidate_recall: float | None = None
    require_rollback_is_incumbent: bool = False

    def __post_init__(self) -> None:
        for name in ("max_recall_regression", "min_coverage",
                     "max_stale_fraction", "norm_tolerance",
                     "max_norm_violation_fraction"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("min_sample_size", "min_probe_vectors"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) \
                    or value < 0:
                raise ValueError(
                    f"{name} must be a non-negative integer")
        if not _is_number(self.confidence) \
                or not 0.0 < float(self.confidence) < 1.0:
            raise ValueError("confidence must be between 0 and 1, "
                             "exclusive")
        names = self.required_suites
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError("required_suites must be a list of names")
        cleaned = []
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "required_suites must be non-empty strings")
            cleaned.append(name.strip())
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("required_suites must not repeat")
        object.__setattr__(self, "required_suites", tuple(cleaned))
        if self.min_candidate_recall is not None and (
                not _is_number(self.min_candidate_recall)
                or not 0.0 <= float(self.min_candidate_recall) <= 1.0):
            raise ValueError(
                "min_candidate_recall must be between 0 and 1")
        if not isinstance(self.require_rollback_is_incumbent, bool):
            raise ValueError(
                "require_rollback_is_incumbent must be a boolean")

    @classmethod
    def from_dict(cls, data: Mapping) -> "EmbeddingGateThresholds":
        """Build thresholds from a mapping, rejecting unknown keys."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown embedding gate thresholds: "
                f"{', '.join(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_suites"] = list(self.required_suites)
        return data


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _count(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) \
            and value >= 0 and value.is_integer():
        return int(value)
    return None


def _wilson_interval(hits: int, total: int, confidence: float):
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = hits / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


_NORMALIZATION_ALIASES = {
    "unit": "unit",
    "unit_length": "unit",
    "l2": "unit",
    "normalized": "unit",
    "none": "none",
    "unnormalized": "none",
    "raw": "none",
}

_METRIC_ALIASES = {
    "cosine": "cosine",
    "dot_product": "dot_product",
    "dot": "dot_product",
    "inner_product": "dot_product",
    "ip": "dot_product",
    "euclidean": "euclidean",
    "euclidean_distance": "euclidean",
}

_IDENTITY_KEYS = {
    "index_name", "name", "index_version", "version",
    "embedding_model", "model", "dimension", "dimensions",
    "normalization", "distance_metric", "metric",
}


def _clean_identity(raw: object, label: str, checks: list) -> dict:
    """Normalize one identity mapping, recording holds for gaps.

    Returns a dict with index_name, index_version, embedding_model,
    dimension, normalization, and distance_metric, each None when
    missing or unusable. ``checks`` collects (status, reason) pairs.
    """
    identity = {
        "index_name": None,
        "index_version": None,
        "embedding_model": None,
        "dimension": None,
        "normalization": None,
        "distance_metric": None,
    }
    if raw is None:
        checks.append(("hold", f"{label} identity missing; holding"))
        return identity
    if not isinstance(raw, Mapping):
        checks.append(("hold",
                       f"{label} identity must be an object; holding"))
        return identity
    unknown = sorted(set(raw) - _IDENTITY_KEYS)
    if unknown:
        checks.append((
            "hold",
            f"{label} identity has unknown fields "
            f"{', '.join(unknown)}; holding instead of guessing "
            "what they mean"))
    name = raw.get("index_name", raw.get("name"))
    if isinstance(name, str) and name.strip():
        identity["index_name"] = name.strip()
    version = raw.get("index_version", raw.get("version"))
    if isinstance(version, bool):
        version = None
    if isinstance(version, int):
        identity["index_version"] = str(version)
    elif isinstance(version, str) and version.strip():
        identity["index_version"] = version.strip()
    model = raw.get("embedding_model", raw.get("model"))
    if isinstance(model, str) and model.strip():
        identity["embedding_model"] = model.strip()
    dimension = _count(raw.get("dimension", raw.get("dimensions")))
    if dimension is not None and dimension > 0:
        identity["dimension"] = dimension
    normalization = raw.get("normalization")
    if isinstance(normalization, str):
        identity["normalization"] = _NORMALIZATION_ALIASES.get(
            normalization.strip().lower())
        if identity["normalization"] is None and normalization.strip():
            checks.append((
                "hold",
                f"{label} normalization {normalization!r} is not a "
                "known value (unit or none); holding"))
    metric = raw.get("distance_metric", raw.get("metric"))
    if isinstance(metric, str):
        identity["distance_metric"] = _METRIC_ALIASES.get(
            metric.strip().lower())
        if identity["distance_metric"] is None and metric.strip():
            checks.append((
                "hold",
                f"{label} distance metric {metric!r} is not a known "
                "value (cosine, dot_product, or euclidean); holding"))
    return identity


def _require_fields(identity: dict, label: str, fields: Sequence,
                    checks: list) -> None:
    missing = [field for field in fields if identity[field] is None]
    if missing:
        checks.append((
            "hold",
            f"{label} identity missing {', '.join(missing)}; holding"))


def _version_key(version: str):
    """Dotted numeric version as a tuple, else None."""
    parts = version.lstrip("vV").split(".")
    if all(part.isdigit() for part in parts):
        return tuple(int(part) for part in parts)
    return None


def _agreement_row(label: str, party: dict, candidate: dict,
                   checks: list) -> dict:
    """Writer or reader agreement with the candidate identity."""
    fields = ("index_version", "embedding_model", "dimension",
              "normalization", "distance_metric")
    row = {"party": label, "status": "ok", "identity": party,
           "mismatches": []}
    if party["index_name"] is not None \
            and candidate["index_name"] is not None \
            and party["index_name"] != candidate["index_name"]:
        row["mismatches"].append(
            f"index_name {party['index_name']} against candidate "
            f"{candidate['index_name']}")
    for field in fields:
        if party[field] is None or candidate[field] is None:
            continue
        if party[field] != candidate[field]:
            row["mismatches"].append(
                f"{field} {party[field]} against candidate "
                f"{candidate[field]}")
    if row["mismatches"]:
        row["status"] = "reject"
        checks.append((
            "reject",
            f"{label} disagrees with the candidate index "
            f"({'; '.join(row['mismatches'])}); mixed embedding "
            "spaces return neighbours that mean nothing, rejecting"))
    elif any(party[field] is None for field in fields):
        row["status"] = "hold"
    return row


def _coverage_section(coverage: object, limits: EmbeddingGateThresholds,
                      checks: list) -> dict:
    section = {
        "status": "hold",
        "indexed_documents": None,
        "expected_documents": None,
        "stale_documents": None,
        "coverage_fraction": None,
        "stale_fraction": None,
    }
    if coverage is None:
        checks.append((
            "hold",
            "backfill coverage missing; holding, because an index "
            "that has not finished re-embedding silently drops the "
            "unindexed tail from results"))
        return section
    if not isinstance(coverage, Mapping):
        checks.append(("hold", "coverage must be an object; holding"))
        return section
    known = {"indexed_documents", "indexed", "expected_documents",
             "expected", "stale_documents", "stale"}
    unknown = sorted(set(coverage) - known)
    if unknown:
        checks.append((
            "hold",
            f"coverage has unknown fields {', '.join(unknown)}; "
            "holding instead of guessing what they mean"))
        return section
    indexed = _count(coverage.get(
        "indexed_documents", coverage.get("indexed")))
    expected = _count(coverage.get(
        "expected_documents", coverage.get("expected")))
    stale = _count(coverage.get(
        "stale_documents", coverage.get("stale")))
    section["indexed_documents"] = indexed
    section["expected_documents"] = expected
    section["stale_documents"] = stale
    if indexed is None or expected is None or expected == 0:
        checks.append((
            "hold",
            "coverage needs whole indexed_documents and a positive "
            "expected_documents; holding"))
        return section
    if indexed > expected:
        checks.append((
            "hold",
            f"coverage counts disagree (indexed {indexed} above "
            f"expected {expected}); holding"))
        return section
    if stale is not None and stale > indexed:
        checks.append((
            "hold",
            f"coverage counts disagree (stale {stale} above indexed "
            f"{indexed}); holding"))
        return section
    section["coverage_fraction"] = indexed / expected
    if stale is not None:
        section["stale_fraction"] = stale / expected
    held = False
    if section["coverage_fraction"] < float(limits.min_coverage):
        held = True
        checks.append((
            "hold",
            f"backfill coverage {section['coverage_fraction']:.4f} "
            f"({indexed} of {expected} documents) is below the "
            f"floor {float(limits.min_coverage):.4f}; holding "
            "until the re-embedding finishes"))
    if stale is None:
        held = True
        checks.append((
            "hold",
            "stale document count not supplied; holding, because "
            "documents embedded from an older source version are "
            "invisible to coverage alone"))
    elif section["stale_fraction"] > float(limits.max_stale_fraction):
        held = True
        checks.append((
            "hold",
            f"stale fraction {section['stale_fraction']:.4f} "
            f"({stale} of {expected} documents) is above the cap "
            f"{float(limits.max_stale_fraction):.4f}; holding"))
    section["status"] = "hold" if held else "ok"
    return section


def _probe_section(probe_vectors: object, candidate: dict,
                   limits: EmbeddingGateThresholds,
                   checks: list) -> dict:
    section = {
        "status": "hold",
        "n_vectors": 0,
        "dimension": candidate["dimension"],
        "norm_mean": None,
        "norm_min": None,
        "norm_max": None,
        "zero_vectors": 0,
        "norm_violations": 0,
        "norm_violation_fraction": None,
    }
    if probe_vectors is None or isinstance(
            probe_vectors, (str, Mapping)) \
            or not isinstance(probe_vectors, Sequence) \
            or len(probe_vectors) == 0:
        checks.append((
            "hold",
            "no probe vectors supplied; holding, because declared "
            "dimension and normalization are claims until vectors "
            "read back from the index confirm them"))
        return section
    section["n_vectors"] = len(probe_vectors)
    ids = []
    norms = []
    rejected = False
    held = False
    for index, item in enumerate(probe_vectors):
        vector = item
        if isinstance(item, Mapping):
            unknown = sorted(set(item) - {
                "id", "document_id", "vector", "embedding"})
            if unknown:
                held = True
                checks.append((
                    "hold",
                    f"probe vector {index} has unknown fields "
                    f"{', '.join(unknown)}; holding"))
                continue
            doc_id = item.get("id", item.get("document_id"))
            if doc_id is not None:
                ids.append(str(doc_id))
            vector = item.get("vector", item.get("embedding"))
        if isinstance(vector, (str, Mapping)) \
                or not isinstance(vector, Sequence):
            held = True
            checks.append((
                "hold",
                f"probe vector {index} is not a list of numbers; "
                "holding"))
            continue
        if candidate["dimension"] is not None \
                and len(vector) != candidate["dimension"]:
            rejected = True
            checks.append((
                "reject",
                f"probe vector {index} has dimension {len(vector)} "
                f"against the declared {candidate['dimension']}; "
                "the index does not hold what the identity claims, "
                "rejecting"))
            continue
        if not all(_is_number(value) for value in vector):
            rejected = True
            checks.append((
                "reject",
                f"probe vector {index} holds a non-finite or "
                "non-numeric value; rejecting"))
            continue
        norm = math.sqrt(sum(float(value) ** 2 for value in vector))
        norms.append(norm)
        if norm == 0.0:
            section["zero_vectors"] += 1
    duplicates = sorted({doc_id for doc_id in ids
                         if ids.count(doc_id) > 1})
    if duplicates:
        held = True
        checks.append((
            "hold",
            f"probe vectors repeat document ids "
            f"{', '.join(duplicates[:5])}; holding, because a "
            "sample with repeats overstates its own coverage"))
    if section["zero_vectors"]:
        rejected = True
        checks.append((
            "reject",
            f"{section['zero_vectors']} probe vector(s) are zero "
            "vectors; a zero vector has no direction and ranks by "
            "accident, rejecting"))
    if norms:
        section["norm_mean"] = sum(norms) / len(norms)
        section["norm_min"] = min(norms)
        section["norm_max"] = max(norms)
        if candidate["normalization"] == "unit":
            violations = sum(
                1 for norm in norms
                if abs(norm - 1.0) > float(limits.norm_tolerance))
            section["norm_violations"] = violations
            section["norm_violation_fraction"] = violations / len(norms)
            if section["norm_violation_fraction"] > float(
                    limits.max_norm_violation_fraction):
                rejected = True
                checks.append((
                    "reject",
                    f"{violations} of {len(norms)} probe vectors "
                    f"sit outside unit length by more than "
                    f"{float(limits.norm_tolerance):.3g} (norms "
                    f"{section['norm_min']:.4g} to "
                    f"{section['norm_max']:.4g}) under a unit "
                    "normalization claim; rejecting"))
    if len(probe_vectors) < limits.min_probe_vectors:
        held = True
        checks.append((
            "hold",
            f"{len(probe_vectors)} probe vectors, below the "
            f"minimum {limits.min_probe_vectors}; holding instead "
            "of judging the index on a handful of vectors"))
    section["status"] = "reject" if rejected else "hold" if held else "ok"
    return section


def _recall_side(raw: object, label: str, limits: EmbeddingGateThresholds,
                 checks: list):
    """One side of a recall suite: (recall, ci_low, ci_high, n)."""
    if not isinstance(raw, Mapping):
        checks.append(("hold", f"{label} recall side missing; holding"))
        return None
    unknown = sorted(set(raw) - {
        "n", "hits", "recall", "score", "ci_low", "ci_high",
        "confidence"})
    if unknown:
        checks.append((
            "hold",
            f"{label} recall side has unknown fields "
            f"{', '.join(unknown)}; holding"))
        return None
    n = _count(raw.get("n"))
    if n is None or n == 0:
        checks.append((
            "hold", f"{label} recall side needs a positive n; holding"))
        return None
    if n < limits.min_sample_size:
        checks.append((
            "hold",
            f"{label} recall judged on {n} queries, below the "
            f"minimum {limits.min_sample_size}; holding"))
        return None
    hits = _count(raw.get("hits"))
    if hits is not None:
        if hits > n:
            checks.append((
                "hold",
                f"{label} recall hits {hits} above n {n}; holding"))
            return None
        low, high = _wilson_interval(
            hits, n, float(limits.confidence))
        return hits / n, low, high, n
    score = raw.get("recall", raw.get("score"))
    low, high = raw.get("ci_low"), raw.get("ci_high")
    confidence = raw.get("confidence")
    if not _is_number(score) or not 0.0 <= float(score) <= 1.0:
        checks.append((
            "hold",
            f"{label} recall side needs hits, or a recall score "
            "between 0 and 1 with an interval; holding"))
        return None
    if not _is_number(low) or not _is_number(high) \
            or not _is_number(confidence):
        checks.append((
            "hold",
            f"{label} recall score supplied without ci_low, "
            "ci_high, and confidence; holding instead of treating "
            "a point estimate as proven"))
        return None
    if float(confidence) < float(limits.confidence):
        checks.append((
            "hold",
            f"{label} recall interval confidence "
            f"{float(confidence):.3g} is below the gate confidence "
            f"{float(limits.confidence):.3g}; holding"))
        return None
    if not float(low) <= float(score) <= float(high) \
            or float(low) < 0.0 or float(high) > 1.0:
        checks.append((
            "hold",
            f"{label} recall interval {float(low):.4g} to "
            f"{float(high):.4g} does not contain its score "
            f"{float(score):.4g} inside [0, 1]; holding"))
        return None
    wilson_low, wilson_high = _wilson_interval(
        round(float(score) * n), n, float(limits.confidence))
    if float(high) - float(low) < 0.5 * (wilson_high - wilson_low):
        checks.append((
            "hold",
            f"{label} recall interval width "
            f"{float(high) - float(low):.4g} claims far more "
            f"precision than {n} judged queries support; holding"))
        return None
    return float(score), float(low), float(high), n


def _recall_section(recall_evidence: object, candidate: dict,
                    incumbent: dict, limits: EmbeddingGateThresholds,
                    checks: list) -> list:
    rows = []
    suites = None
    pins = {}
    if isinstance(recall_evidence, Mapping):
        unknown = sorted(set(recall_evidence) - {
            "suites", "candidate_index_version",
            "incumbent_index_version", "candidate_embedding_model"})
        if unknown:
            checks.append((
                "hold",
                f"recall evidence has unknown fields "
                f"{', '.join(unknown)}; holding"))
        suites = recall_evidence.get("suites")
        pins = {key: recall_evidence.get(key) for key in (
            "candidate_index_version", "incumbent_index_version",
            "candidate_embedding_model")}
    elif isinstance(recall_evidence, Sequence) \
            and not isinstance(recall_evidence, str):
        suites = list(recall_evidence)
    if not suites:
        checks.append((
            "hold",
            "no recall evidence supplied; holding, because an "
            "embedding change with no judged queries is a quality "
            "claim with no measurement behind it"))
        return rows
    pin_specs = (
        ("candidate_index_version", candidate["index_version"],
         "candidate index version"),
        ("incumbent_index_version", incumbent["index_version"],
         "incumbent index version"),
        ("candidate_embedding_model", candidate["embedding_model"],
         "candidate embedding model"),
    )
    for key, expected, label in pin_specs:
        pinned = pins.get(key)
        if pinned is None:
            checks.append((
                "hold",
                f"recall evidence is not pinned to the {label}; "
                "holding, because evidence measured on another "
                "index cannot promote this one"))
        elif expected is not None and str(pinned) != str(expected):
            checks.append((
                "reject",
                f"recall evidence was measured on {label} "
                f"{pinned}, not {expected}; rejecting"))
    seen = {}
    present = set()
    z = NormalDist().inv_cdf((1.0 + float(limits.confidence)) / 2.0)
    for index, suite in enumerate(suites):
        row = {"suite": f"suite-{index + 1}", "k": None,
               "slice": None, "status": "hold",
               "candidate_recall": None, "incumbent_recall": None,
               "change": None, "change_ci_low": None,
               "change_ci_high": None, "reason": ""}
        rows.append(row)
        if not isinstance(suite, Mapping):
            row["reason"] = "recall suite must be an object; holding"
            checks.append(("hold", row["reason"]))
            continue
        name = suite.get("suite", suite.get("name"))
        if isinstance(name, str) and name.strip():
            row["suite"] = name.strip()
            present.add(row["suite"])
        k = _count(suite.get("k"))
        if k is not None and k > 0:
            row["k"] = k
        slice_name = suite.get("slice")
        if isinstance(slice_name, str) and slice_name.strip():
            row["slice"] = slice_name.strip()
        unknown = sorted(set(suite) - {
            "suite", "name", "k", "slice", "candidate", "incumbent",
            "baseline"})
        if unknown:
            row["reason"] = (
                f"{row['suite']}: unknown fields "
                f"{', '.join(unknown)}; holding")
            checks.append(("hold", row["reason"]))
            continue
        key = (row["suite"], row["k"], row["slice"])
        if key in seen:
            row["reason"] = (
                f"{row['suite']}: duplicate recall record for the "
                "same suite, k, and slice; holding, because two "
                "records for one suite is how a worse run gets "
                "dropped")
            checks.append(("hold", row["reason"]))
            continue
        seen[key] = row
        if row["k"] is None:
            row["reason"] = (
                f"{row['suite']}: recall depth k missing; holding, "
                "because recall without a depth is not a number "
                "that can regress or pass")
            checks.append(("hold", row["reason"]))
            continue
        candidate_side = _recall_side(
            suite.get("candidate"), f"{row['suite']} candidate",
            limits, checks)
        incumbent_side = _recall_side(
            suite.get("incumbent", suite.get("baseline")),
            f"{row['suite']} incumbent", limits, checks)
        if candidate_side is None or incumbent_side is None:
            row["reason"] = (
                f"{row['suite']}: recall evidence incomplete; holding")
            continue
        cand, cand_low, cand_high, cand_n = candidate_side
        inc, inc_low, inc_high, inc_n = incumbent_side
        row["candidate_recall"] = cand
        row["incumbent_recall"] = inc
        row["candidate_n"] = cand_n
        row["incumbent_n"] = inc_n
        change = cand - inc
        cand_se = (cand_high - cand_low) / (2.0 * z)
        inc_se = (inc_high - inc_low) / (2.0 * z)
        half = z * math.sqrt(cand_se ** 2 + inc_se ** 2)
        row["change"] = change
        row["change_ci_low"] = change - half
        row["change_ci_high"] = change + half
        tolerance = float(limits.max_recall_regression)
        floor = limits.min_candidate_recall
        if row["change_ci_high"] < -tolerance:
            row["status"] = "reject"
            row["reason"] = (
                f"{row['suite']} recall@{row['k']} change "
                f"{change:.4f} (interval {row['change_ci_low']:.4f} "
                f"to {row['change_ci_high']:.4f}) is beyond the "
                f"regression tolerance {tolerance:.4f} on the whole "
                "interval; rejecting")
            checks.append(("reject", row["reason"]))
        elif floor is not None and cand_high < float(floor):
            row["status"] = "reject"
            row["reason"] = (
                f"{row['suite']} candidate recall@{row['k']} "
                f"{cand:.4f} is below the floor {float(floor):.4f} "
                "on its whole interval; rejecting")
            checks.append(("reject", row["reason"]))
        elif row["change_ci_low"] < -tolerance:
            row["reason"] = (
                f"{row['suite']} recall@{row['k']} change "
                f"{change:.4f} (interval {row['change_ci_low']:.4f} "
                f"to {row['change_ci_high']:.4f}) straddles the "
                f"regression tolerance {tolerance:.4f}; holding "
                "for a larger judged set instead of guessing")
            checks.append(("hold", row["reason"]))
        elif floor is not None and cand_low < float(floor):
            row["reason"] = (
                f"{row['suite']} candidate recall@{row['k']} "
                f"interval {cand_low:.4f} to {cand_high:.4f} "
                f"straddles the floor {float(floor):.4f}; holding")
            checks.append(("hold", row["reason"]))
        else:
            row["status"] = "ok"
            row["reason"] = (
                f"{row['suite']} recall@{row['k']} change "
                f"{change:.4f} (interval {row['change_ci_low']:.4f} "
                f"to {row['change_ci_high']:.4f}) stays inside the "
                f"regression tolerance {tolerance:.4f}")
    for required in limits.required_suites:
        if required not in present:
            checks.append((
                "hold",
                f"required recall suite {required} missing; "
                "holding, because the suites that remain may be "
                "the easy ones"))
    return rows


def evaluate_embedding_promotion(
    candidate: Mapping | None = None,
    incumbent: Mapping | None = None,
    writer: Mapping | None = None,
    reader: Mapping | None = None,
    recall_evidence: Mapping | Sequence | None = None,
    coverage: Mapping | None = None,
    probe_vectors: Sequence | None = None,
    rollback: Mapping | None = None,
    thresholds: EmbeddingGateThresholds | Mapping | None = None,
) -> dict:
    """Decide whether a candidate embedding index may take over.

    ``candidate`` and ``incumbent`` are identity mappings with
    ``index_name``, ``index_version``, ``embedding_model``,
    ``dimension``, ``normalization`` (``unit`` or ``none``), and
    ``distance_metric`` (``cosine``, ``dot_product``, or
    ``euclidean``). ``writer`` and ``reader`` declare the same
    fields for the document writer and the query reader; each must
    agree with the candidate. ``recall_evidence`` is a mapping with
    ``suites`` plus version and model pins, or a bare suite list
    (unpinned, so it holds). Each suite carries ``suite``, ``k``,
    optional ``slice``, and ``candidate`` and ``incumbent`` sides
    with ``n`` plus ``hits``, or a ``recall`` score with
    ``ci_low``, ``ci_high``, and ``confidence``. ``coverage``
    carries ``indexed_documents``, ``expected_documents``, and
    ``stale_documents``. ``probe_vectors`` is a sample of vectors
    read back from the candidate index, as bare lists or mappings
    with ``id`` and ``vector``. ``rollback`` is the index identity
    recorded for rollback, normally the incumbent.

    Returns ``promote``, ``hold``, or ``reject`` with per section
    detail and every non-passing reason. Missing evidence holds; a
    measured disagreement, in-place mutation, probe violation, or
    recall regression beyond tolerance rejects.
    """
    if thresholds is None:
        limits = EmbeddingGateThresholds()
    elif isinstance(thresholds, EmbeddingGateThresholds):
        limits = thresholds
    else:
        limits = EmbeddingGateThresholds.from_dict(thresholds)

    checks: list = []
    cand = _clean_identity(candidate, "candidate", checks)
    inc = _clean_identity(incumbent, "incumbent", checks)
    identity_fields = ("index_name", "index_version",
                       "embedding_model", "dimension",
                       "normalization", "distance_metric")
    _require_fields(cand, "candidate", identity_fields, checks)
    _require_fields(inc, "incumbent", identity_fields, checks)

    changes = []
    if cand["index_name"] is not None and inc["index_name"] is not None \
            and cand["index_name"] != inc["index_name"]:
        checks.append((
            "reject",
            f"candidate index {cand['index_name']} is not the "
            f"incumbent index {inc['index_name']}; promoting a "
            "different index under this decision rejects"))
    for field in ("embedding_model", "dimension", "normalization",
                  "distance_metric"):
        if cand[field] is not None and inc[field] is not None \
                and cand[field] != inc[field]:
            changes.append(
                f"{field}: {inc[field]} -> {cand[field]}")
    if cand["index_version"] is not None \
            and inc["index_version"] is not None:
        if cand["index_version"] == inc["index_version"]:
            if changes:
                checks.append((
                    "reject",
                    "candidate keeps the incumbent index version "
                    f"{inc['index_version']} while changing "
                    f"{'; '.join(changes)}; an embedding space "
                    "swapped in place leaves no record of the "
                    "change, rejecting"))
            else:
                checks.append((
                    "hold",
                    "candidate is the incumbent index version with "
                    "no declared change; holding, because there is "
                    "nothing to promote"))
        else:
            cand_key = _version_key(cand["index_version"])
            inc_key = _version_key(inc["index_version"])
            if cand_key is not None and inc_key is not None \
                    and cand_key < inc_key:
                checks.append((
                    "reject",
                    f"candidate index version "
                    f"{cand['index_version']} sorts before the "
                    f"incumbent {inc['index_version']}; a downgrade "
                    "labelled as a promotion rejects"))

    writer_id = _clean_identity(writer, "writer", checks)
    reader_id = _clean_identity(reader, "reader", checks)
    agreement_fields = ("index_version", "embedding_model",
                        "dimension", "normalization",
                        "distance_metric")
    _require_fields(writer_id, "writer", agreement_fields, checks)
    _require_fields(reader_id, "reader", agreement_fields, checks)
    agreement = [
        _agreement_row("writer", writer_id, cand, checks),
        _agreement_row("reader", reader_id, cand, checks),
    ]

    rollback_id = _clean_identity(rollback, "rollback", checks)
    rollback_status = "ok"
    if rollback is None:
        rollback_status = "hold"
    else:
        _require_fields(rollback_id, "rollback",
                        ("index_name", "index_version"), checks)
        if rollback_id["index_name"] is None \
                or rollback_id["index_version"] is None:
            rollback_status = "hold"
        if cand["index_name"] is not None \
                and rollback_id["index_name"] is not None \
                and rollback_id["index_name"] != cand["index_name"]:
            rollback_status = "reject"
            checks.append((
                "reject",
                f"rollback index {rollback_id['index_name']} is "
                f"not the candidate index {cand['index_name']}; "
                "rejecting"))
        if cand["index_version"] is not None \
                and rollback_id["index_version"] is not None \
                and rollback_id["index_version"] \
                == cand["index_version"]:
            rollback_status = "reject"
            checks.append((
                "reject",
                "rollback target is the candidate index version "
                "itself; rejecting, because that records no way "
                "back"))
        if limits.require_rollback_is_incumbent \
                and inc["index_version"] is not None \
                and rollback_id["index_version"] is not None \
                and rollback_id["index_version"] \
                != inc["index_version"]:
            rollback_status = "reject"
            checks.append((
                "reject",
                f"rollback target version "
                f"{rollback_id['index_version']} is not the "
                f"incumbent {inc['index_version']} as required; "
                "rejecting"))

    coverage_section = _coverage_section(coverage, limits, checks)
    probe_section = _probe_section(probe_vectors, cand, limits, checks)
    recall_rows = _recall_section(
        recall_evidence, cand, inc, limits, checks)

    rejected = any(status == "reject" for status, _ in checks)
    held = any(status == "hold" for status, _ in checks)
    verdict = "reject" if rejected else "hold" if held else "promote"
    return {
        "verdict": verdict,
        "candidate": cand,
        "incumbent": inc,
        "changes": changes,
        "agreement": agreement,
        "coverage": coverage_section,
        "probe": probe_section,
        "recall_suites": recall_rows,
        "rollback": {"status": rollback_status,
                     "identity": rollback_id},
        "summary": {
            "index_name": cand["index_name"],
            "candidate_version": cand["index_version"],
            "incumbent_version": inc["index_version"],
            "dimension_change": (
                inc["dimension"] is not None
                and cand["dimension"] is not None
                and cand["dimension"] != inc["dimension"]),
            "coverage_fraction":
                coverage_section["coverage_fraction"],
            "n_probe_vectors": probe_section["n_vectors"],
            "n_recall_suites": len(recall_rows),
        },
        "reasons": [reason for _, reason in checks],
        "thresholds": limits.to_dict(),
    }


def format_embedding_gate(report: Mapping) -> str:
    """One verdict line plus the agreement, coverage, probe, and
    recall detail behind it."""
    cand = report.get("candidate", {})
    inc = report.get("incumbent", {})
    lines = [
        f"Embedding gate verdict: {report['verdict']}",
        f"  index {cand.get('index_name')} "
        f"{inc.get('index_version')} -> {cand.get('index_version')} "
        f"({cand.get('embedding_model')}, dimension "
        f"{cand.get('dimension')}, {cand.get('normalization')} "
        f"normalization, {cand.get('distance_metric')})",
    ]
    for change in report.get("changes", []):
        lines.append(f"  change: {change}")
    for row in report.get("agreement", []):
        lines.append(f"  [{row['status']}] {row['party']} agreement")
    coverage = report.get("coverage", {})
    if coverage.get("coverage_fraction") is not None:
        lines.append(
            f"  [{coverage['status']}] backfill coverage "
            f"{coverage['coverage_fraction']:.4f} "
            f"({coverage['indexed_documents']} of "
            f"{coverage['expected_documents']} documents, stale "
            f"fraction {coverage['stale_fraction']})")
    probe = report.get("probe", {})
    if probe.get("n_vectors"):
        lines.append(
            f"  [{probe['status']}] {probe['n_vectors']} probe "
            f"vectors, norms {probe['norm_min']:.4g} to "
            f"{probe['norm_max']:.4g}, zero vectors "
            f"{probe['zero_vectors']}, norm violations "
            f"{probe['norm_violations']}")
    for row in report.get("recall_suites", []):
        lines.append(f"  [{row['status']}] {row['reason']}")
    rollback = report.get("rollback", {})
    lines.append(f"  [{rollback.get('status')}] rollback target "
                 f"{rollback.get('identity', {}).get('index_version')}")
    for reason in report.get("reasons", []):
        lines.append(f"  reason: {reason}")
    return "\n".join(lines)
