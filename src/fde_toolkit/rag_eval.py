"""RAG evaluation helpers: retrieval metrics and answer heuristics.

The faithfulness and citation checks here are transparent heuristics, not
model judges. They flag sentences whose content words or numbers are not
supported by the supplied contexts, so a human or a stronger judge can
review them. They do not prove an answer is correct.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.:-]*)\]")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or "
    "that the their this to was were will with".split()
)


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant ids found in the first k retrieved ids.

    Returns 0.0 when there are no relevant ids, because recall is undefined
    and a silent 1.0 would hide a broken eval set. Callers that aggregate
    should also report how many cases had no relevant ids.
    """
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    found = set(_dedupe(list(retrieved))[:k]) & relevant_set
    return len(found) / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the first k retrieved ids that are relevant."""
    _validate_k(k)
    top = _dedupe(list(retrieved))[:k]
    if not top:
        return 0.0
    relevant_set = set(relevant)
    return sum(1 for item in top if item in relevant_set) / len(top)


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> bool:
    """True when at least one relevant id appears in the first k results."""
    _validate_k(k)
    relevant_set = set(relevant)
    return any(item in relevant_set for item in _dedupe(list(retrieved))[:k])


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant result, or 0.0 when none is found."""
    relevant_set = set(relevant)
    for index, item in enumerate(_dedupe(list(retrieved)), start=1):
        if item in relevant_set:
            return 1.0 / index
    return 0.0


def mean_reciprocal_rank(cases: Iterable[tuple[Sequence[str], Iterable[str]]]) -> float:
    """Mean reciprocal rank over (retrieved, relevant) pairs."""
    scores = [reciprocal_rank(retrieved, relevant) for retrieved, relevant in cases]
    return sum(scores) / len(scores) if scores else 0.0


def ndcg_at_k(
    retrieved: Sequence[str], relevance: Mapping[str, float], k: int
) -> float:
    """Normalised discounted cumulative gain with graded relevance."""
    _validate_k(k)
    top = _dedupe(list(retrieved))[:k]
    dcg = sum(
        float(relevance.get(item, 0.0)) / math.log2(index + 2)
        for index, item in enumerate(top)
    )
    ideal = sorted((float(v) for v in relevance.values()), reverse=True)[:k]
    idcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RetrievalCase:
    case_id: str
    retrieved_ids: list[str]
    relevant_ids: list[str]
    relevance: dict[str, float] = field(default_factory=dict)


def evaluate_retrieval(cases: Sequence[RetrievalCase], ks: Sequence[int] = (1, 3, 5, 10)) -> dict:
    """Aggregate retrieval metrics over a set of cases."""
    for k in ks:
        _validate_k(k)
    if not cases:
        return {
            "n_cases": 0,
            "cases_without_relevant": 0,
            "mrr": 0.0,
            "recall_at_k": {str(k): 0.0 for k in ks},
            "precision_at_k": {str(k): 0.0 for k in ks},
            "hit_rate_at_k": {str(k): 0.0 for k in ks},
            "ndcg_at_k": {str(k): 0.0 for k in ks},
            "per_case": [],
        }
    per_case = []
    for case in cases:
        relevance = case.relevance or {doc_id: 1.0 for doc_id in case.relevant_ids}
        per_case.append(
            {
                "case_id": case.case_id,
                "reciprocal_rank": reciprocal_rank(case.retrieved_ids, case.relevant_ids),
                "recall_at_k": {
                    str(k): recall_at_k(case.retrieved_ids, case.relevant_ids, k) for k in ks
                },
                "precision_at_k": {
                    str(k): precision_at_k(case.retrieved_ids, case.relevant_ids, k) for k in ks
                },
                "hit_at_k": {
                    str(k): hit_at_k(case.retrieved_ids, case.relevant_ids, k) for k in ks
                },
                "ndcg_at_k": {
                    str(k): ndcg_at_k(case.retrieved_ids, relevance, k) for k in ks
                },
            }
        )

    def mean(key: str, k: int | None = None) -> float:
        if k is None:
            values = [row[key] for row in per_case]
        else:
            values = [float(row[key][str(k)]) for row in per_case]
        return sum(values) / len(values)

    return {
        "n_cases": len(cases),
        "cases_without_relevant": sum(1 for c in cases if not c.relevant_ids),
        "mrr": mean("reciprocal_rank"),
        "recall_at_k": {str(k): mean("recall_at_k", k) for k in ks},
        "precision_at_k": {str(k): mean("precision_at_k", k) for k in ks},
        "hit_rate_at_k": {str(k): mean("hit_at_k", k) for k in ks},
        "ndcg_at_k": {str(k): mean("ndcg_at_k", k) for k in ks},
        "per_case": per_case,
    }


def content_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences. Simple and predictable by design."""
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "").rstrip("%") for n in _NUMBER_RE.findall(text)]


@dataclass
class SentenceCheck:
    sentence: str
    supported: bool
    token_overlap: float
    unsupported_numbers: list[str]
    citations: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FaithfulnessResult:
    score: float
    n_sentences: int
    n_supported: int
    sentences: list[SentenceCheck]
    unsupported_numbers: list[str]

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


def check_faithfulness(
    answer: str,
    contexts: Sequence[str],
    overlap_threshold: float = 0.5,
) -> FaithfulnessResult:
    """Heuristic faithfulness check of an answer against its contexts.

    A sentence counts as supported when at least ``overlap_threshold`` of
    its content tokens appear somewhere in the contexts and every number
    in the sentence appears in the contexts. Numbers are checked strictly
    because invented figures are a common and costly failure mode.
    """
    if not 0.0 <= overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be between 0 and 1")
    context_tokens = set(content_tokens(" ".join(contexts)))
    context_numbers = set(_numbers(" ".join(contexts)))
    sentences = split_sentences(answer)
    checks: list[SentenceCheck] = []
    all_unsupported: list[str] = []
    for sentence in sentences:
        tokens = content_tokens(_CITATION_RE.sub(" ", sentence))
        if tokens:
            overlap = sum(1 for t in tokens if t in context_tokens) / len(tokens)
        else:
            overlap = 1.0
        unsupported = [n for n in _numbers(sentence) if n not in context_numbers]
        all_unsupported.extend(unsupported)
        checks.append(
            SentenceCheck(
                sentence=sentence,
                supported=overlap >= overlap_threshold and not unsupported,
                token_overlap=round(overlap, 6),
                unsupported_numbers=unsupported,
                citations=_CITATION_RE.findall(sentence),
            )
        )
    supported = sum(1 for c in checks if c.supported)
    score = supported / len(checks) if checks else 0.0
    return FaithfulnessResult(
        score=score,
        n_sentences=len(checks),
        n_supported=supported,
        sentences=checks,
        unsupported_numbers=sorted(set(all_unsupported)),
    )


@dataclass
class CitationResult:
    coverage: float
    validity: float
    n_sentences: int
    n_cited_sentences: int
    n_citations: int
    valid_citations: list[str]
    invalid_citations: list[str]
    cited_source_ids: list[str]
    uncited_source_ids: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def check_citation_coverage(
    answer: str, source_ids: Sequence[str]
) -> CitationResult:
    """Measure how well an answer cites the supplied sources.

    Citations use bracket form, for example ``[doc-3]`` or ``[2]``.
    Coverage is cited sentences over all sentences. Validity is citations
    that name a real source id over all citations. A citation to a source
    that was not retrieved is invalid even if it looks well formed.
    """
    known = set(source_ids)
    sentences = split_sentences(answer)
    cited_sentences = 0
    all_citations: list[str] = []
    for sentence in sentences:
        found = _CITATION_RE.findall(sentence)
        if found:
            cited_sentences += 1
            all_citations.extend(found)
    valid = [c for c in all_citations if c in known]
    invalid = [c for c in all_citations if c not in known]
    cited_sources = sorted(set(valid))
    return CitationResult(
        coverage=cited_sentences / len(sentences) if sentences else 0.0,
        validity=len(valid) / len(all_citations) if all_citations else 0.0,
        n_sentences=len(sentences),
        n_cited_sentences=cited_sentences,
        n_citations=len(all_citations),
        valid_citations=valid,
        invalid_citations=invalid,
        cited_source_ids=cited_sources,
        uncited_source_ids=sorted(known - set(cited_sources)),
    )


@dataclass
class RagCase:
    case_id: str
    question: str
    answer: str
    retrieved_ids: list[str]
    relevant_ids: list[str]
    contexts: list[str]
    source_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.source_ids:
            self.source_ids = list(self.retrieved_ids)


def evaluate_rag_case(case: RagCase, ks: Sequence[int] = (1, 3, 5, 10)) -> dict:
    """Full per-case report: retrieval, faithfulness, and citations."""
    faithfulness = check_faithfulness(case.answer, case.contexts)
    citations = check_citation_coverage(case.answer, case.source_ids)
    return {
        "case_id": case.case_id,
        "reciprocal_rank": reciprocal_rank(case.retrieved_ids, case.relevant_ids),
        "recall_at_k": {
            str(k): recall_at_k(case.retrieved_ids, case.relevant_ids, k) for k in ks
        },
        "faithfulness_score": faithfulness.score,
        "unsupported_numbers": faithfulness.unsupported_numbers,
        "citation_coverage": citations.coverage,
        "citation_validity": citations.validity,
        "invalid_citations": citations.invalid_citations,
        "faithfulness": faithfulness.to_dict(),
        "citations": citations.to_dict(),
    }


def evaluate_rag_dataset(cases: Sequence[RagCase], ks: Sequence[int] = (1, 3, 5, 10)) -> dict:
    """Aggregate report over RAG cases, with per-case detail attached."""
    retrieval = evaluate_retrieval(
        [RetrievalCase(c.case_id, c.retrieved_ids, c.relevant_ids) for c in cases], ks=ks
    )
    per_case = [evaluate_rag_case(c, ks=ks) for c in cases]

    def mean_of(key: str) -> float:
        values = [row[key] for row in per_case]
        return sum(values) / len(values) if values else 0.0

    return {
        "n_cases": len(cases),
        "retrieval": {k: v for k, v in retrieval.items() if k != "per_case"},
        "mean_faithfulness_score": mean_of("faithfulness_score"),
        "mean_citation_coverage": mean_of("citation_coverage"),
        "mean_citation_validity": mean_of("citation_validity"),
        "cases_with_unsupported_numbers": sum(
            1 for row in per_case if row["unsupported_numbers"]
        ),
        "cases_with_invalid_citations": sum(
            1 for row in per_case if row["invalid_citations"]
        ),
        "per_case": per_case,
    }
