from __future__ import annotations

import json
import unittest

from _agent_fixtures import DOC_A, DOC_B, DOC_C, make_store

from src.agent.evaluate import (
    AGENT_METRICS,
    RETRIEVAL_METRICS,
    normalize_evidence,
    parse_golden,
    retrieval_baseline,
    score_agent_item,
    summarize,
)

ITEMS = [
    {"id": "q1", "category": "table", "question": "상병수당 사업예산", "expected_tools": ["search_rfp", "get_table"], "gold_doc_ids": [DOC_A]},
    {"id": "q2", "category": "compare", "question": "ECM과 상병수당 사업 예산 비교", "expected_tools": ["search_rfp", "get_table"], "gold_doc_ids": [DOC_A, DOC_B]},
    {"id": "q3", "category": "not_found", "question": "드론 관제 사업", "expected_tools": ["search_rfp"], "gold_doc_ids": []},
]


class ScoreAgentItemTest(unittest.TestCase):
    def test_partial_tool_and_citation(self):
        run = {
            "tools_used": ["search_rfp", "search_rfp"],
            "retrieved_doc_ids": [DOC_A, DOC_C],
            "cited_doc_ids": [DOC_A, DOC_C],
            "stopped": "answer",
        }
        row = score_agent_item(ITEMS[1], run)
        self.assertEqual(row["tool_recall"], 0.5)
        self.assertEqual(row["doc_retrieval_recall"], 0.5)
        self.assertEqual(row["citation_recall"], 0.5)
        self.assertEqual(row["citation_precision"], 0.5)
        self.assertFalse(row["stopped_by_limit"])

    def test_not_found_question_has_no_recall(self):
        row = score_agent_item(ITEMS[2], {"tools_used": ["search_rfp"], "cited_doc_ids": []})
        self.assertIsNone(row["citation_recall"])
        self.assertIsNone(row["citation_precision"])
        self.assertEqual(row["tool_recall"], 1.0)

    def test_citing_when_answer_should_be_not_found(self):
        row = score_agent_item(ITEMS[2], {"tools_used": ["search_rfp"], "cited_doc_ids": [DOC_A]})
        self.assertEqual(row["citation_precision"], 0.0)


class RetrievalBaselineTest(unittest.TestCase):
    def test_hit_at_k(self):
        rows = retrieval_baseline(make_store(), ITEMS, k=2)
        self.assertEqual(len(rows), 2)  # 정답 문서 없는 문항은 제외
        self.assertTrue(rows[0]["hit_at_k"])
        self.assertEqual(rows[0]["mrr"], 1.0)
        self.assertEqual(rows[1]["doc_recall_at_k"], 1.0)
        summary = summarize(rows, RETRIEVAL_METRICS)
        self.assertEqual(summary["overall"]["n"], 2)
        self.assertEqual(set(summary["by_category"]), {"table", "compare"})
        self.assertIsNone(summary["overall"]["ev_mrr"])  # 근거 문구가 없으면 근거 지표는 비움

    def test_evidence_hit(self):
        item = {**ITEMS[0], "gold_evidence": ["4,203,148,000원", "없는 문구"]}
        row = retrieval_baseline(make_store(), [item], k=2)[0]
        self.assertEqual(row["ev_hit_at_1"], 0.5)  # 예산 표가 1위, 두 번째 문구는 못 찾음
        self.assertEqual(row["ev_mrr"], 1.0)
        self.assertEqual(row["ev_in_doc_hit_at_k"], 0.5)
        self.assertEqual(row["evidence_ranks"][1], None)

    def test_evidence_in_wrong_doc_does_not_count(self):
        item = {**ITEMS[0], "gold_doc_ids": [DOC_B], "gold_evidence": ["4,203,148,000원"]}
        row = retrieval_baseline(make_store(), [item], k=2)[0]
        self.assertEqual(row["ev_hit_at_10"], 0.0)

    def test_normalize_evidence_ignores_table_separators(self):
        self.assertEqual(normalize_evidence("전략 / 및 / 방법론 | (10)"), normalize_evidence("전략 및 방법론 (10)"))


class SummarizeTest(unittest.TestCase):
    def test_none_values_are_skipped(self):
        rows = [
            {"category": "a", "tool_recall": 1.0, "citation_recall": None},
            {"category": "a", "tool_recall": 0.0, "citation_recall": 0.5},
        ]
        summary = summarize(rows, ["tool_recall", "citation_recall"])
        self.assertEqual(summary["overall"]["tool_recall"], 0.5)
        self.assertEqual(summary["overall"]["citation_recall"], 0.5)

    def test_agent_metrics_list_matches_score_fields(self):
        row = score_agent_item(ITEMS[0], {"tools_used": [], "cited_doc_ids": []})
        self.assertTrue(set(AGENT_METRICS) <= set(row))


class ParseGoldenTest(unittest.TestCase):
    def test_valid_lines(self):
        lines = [json.dumps(i, ensure_ascii=False) for i in ITEMS] + [""]
        self.assertEqual(len(parse_golden(lines)), 3)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            parse_golden([json.dumps(ITEMS[0]), json.dumps(ITEMS[0])])

    def test_missing_fields_rejected(self):
        with self.assertRaises(ValueError):
            parse_golden([json.dumps({"id": "x", "question": "q"})])


if __name__ == "__main__":
    unittest.main()
