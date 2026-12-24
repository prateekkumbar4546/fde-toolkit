import unittest

from fde_toolkit.rag_eval import (
    RagCase,
    RetrievalCase,
    check_citation_coverage,
    check_faithfulness,
    evaluate_rag_dataset,
    evaluate_retrieval,
    hit_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from fde_toolkit.synthetic import synthetic_rag_cases


class RetrievalMetricTests(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], ["b", "d"], 2), 0.5)
        self.assertEqual(recall_at_k(["a", "b", "c"], ["b", "d"], 1), 0.0)
        self.assertEqual(recall_at_k(["a", "b"], ["a", "b"], 5), 1.0)

    def test_recall_no_relevant_is_zero(self):
        self.assertEqual(recall_at_k(["a"], [], 1), 0.0)

    def test_recall_dedupes_retrieved(self):
        # A duplicated id must not consume two of the k slots.
        self.assertEqual(recall_at_k(["a", "a", "b"], ["b"], 2), 1.0)

    def test_precision_and_hit(self):
        self.assertAlmostEqual(precision_at_k(["a", "x", "b"], ["a", "b"], 3), 2 / 3)
        self.assertEqual(precision_at_k([], ["a"], 3), 0.0)
        self.assertTrue(hit_at_k(["x", "a"], ["a"], 2))
        self.assertFalse(hit_at_k(["x", "a"], ["a"], 1))

    def test_reciprocal_rank_and_mrr(self):
        self.assertEqual(reciprocal_rank(["x", "y", "a"], ["a"]), 1 / 3)
        self.assertEqual(reciprocal_rank(["x"], ["a"]), 0.0)
        mrr = mean_reciprocal_rank([(["a"], ["a"]), (["x", "b"], ["b"])])
        self.assertEqual(mrr, 0.75)
        self.assertEqual(mean_reciprocal_rank([]), 0.0)

    def test_ndcg(self):
        self.assertEqual(ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 2), 1.0)
        self.assertLess(ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2), 1.0)
        self.assertEqual(ndcg_at_k(["x"], {"a": 1}, 1), 0.0)

    def test_invalid_k(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                recall_at_k(["a"], ["a"], bad)

    def test_evaluate_retrieval_aggregate(self):
        cases = [
            RetrievalCase("c1", ["a", "x"], ["a"]),
            RetrievalCase("c2", ["x", "b"], ["b", "c"]),
            RetrievalCase("c3", ["x"], []),
        ]
        report = evaluate_retrieval(cases, ks=(1, 2))
        self.assertEqual(report["n_cases"], 3)
        self.assertEqual(report["cases_without_relevant"], 1)
        self.assertAlmostEqual(report["mrr"], (1 + 0.5 + 0) / 3)
        self.assertAlmostEqual(report["recall_at_k"]["2"], (1 + 0.5 + 0) / 3)
        self.assertEqual(len(report["per_case"]), 3)

    def test_evaluate_retrieval_empty(self):
        report = evaluate_retrieval([])
        self.assertEqual(report["n_cases"], 0)
        self.assertEqual(report["mrr"], 0.0)


class FaithfulnessTests(unittest.TestCase):
    def test_supported_sentence(self):
        result = check_faithfulness(
            "Refunds are available within 30 days.",
            ["Refunds are available within 30 days with a receipt."],
        )
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.unsupported_numbers, [])

    def test_invented_number_flagged(self):
        result = check_faithfulness(
            "The plan costs 499 dollars per month.",
            ["The plan is priced per seat with annual billing."],
        )
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.unsupported_numbers, ["499"])

    def test_unsupported_sentence_flagged(self):
        result = check_faithfulness(
            "The moon landing happened in a studio.",
            ["Refunds are available within 30 days."],
        )
        self.assertEqual(result.n_supported, 0)

    def test_mixed_answer_partial_score(self):
        result = check_faithfulness(
            "Refunds are available within 30 days. "
            "The chief executive lives on a boat.",
            ["Refunds are available within 30 days with a receipt."],
        )
        self.assertEqual(result.score, 0.5)

    def test_empty_answer_scores_zero(self):
        result = check_faithfulness("", ["anything"])
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.n_sentences, 0)

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            check_faithfulness("x", ["y"], overlap_threshold=2.0)


class CitationTests(unittest.TestCase):
    def test_full_coverage(self):
        result = check_citation_coverage(
            "Refunds take 30 days [policy]. Shipping is fast [shipping].",
            ["policy", "shipping"],
        )
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.validity, 1.0)
        self.assertEqual(result.uncited_source_ids, [])

    def test_partial_and_invalid(self):
        result = check_citation_coverage(
            "Refunds take 30 days [policy]. Shipping is fast. "
            "Returns are free [nope].",
            ["policy", "shipping"],
        )
        self.assertAlmostEqual(result.coverage, 2 / 3)
        self.assertEqual(result.validity, 0.5)
        self.assertEqual(result.invalid_citations, ["nope"])
        self.assertEqual(result.uncited_source_ids, ["shipping"])

    def test_no_citations(self):
        result = check_citation_coverage("No citations here.", ["policy"])
        self.assertEqual(result.coverage, 0.0)
        self.assertEqual(result.validity, 0.0)


class DatasetTests(unittest.TestCase):
    def test_synthetic_dataset_flags_planted_flaws(self):
        report = evaluate_rag_dataset(synthetic_rag_cases())
        self.assertEqual(report["n_cases"], 4)
        self.assertEqual(report["cases_with_unsupported_numbers"], 1)
        self.assertEqual(report["cases_with_invalid_citations"], 1)
        self.assertGreater(report["retrieval"]["mrr"], 0.5)

    def test_rag_case_defaults_source_ids(self):
        case = RagCase("c", "q", "a [x].", ["x"], ["x"], ["a"])
        self.assertEqual(case.source_ids, ["x"])


if __name__ == "__main__":
    unittest.main()
