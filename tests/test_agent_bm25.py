from __future__ import annotations

import unittest

from src.agent.bm25 import BM25, simple_tokenize


class SimpleTokenizeTest(unittest.TestCase):
    def test_words_and_hangul_bigrams(self):
        tokens = simple_tokenize("정보시스템을 구축, SFR-001")
        self.assertIn("정보시스템을", tokens)
        self.assertIn("시스", tokens)  # 2글자 조각
        self.assertIn("sfr-001", tokens)  # 요구사항 번호의 하이픈 보존
        self.assertNotIn(",", tokens)

    def test_short_or_latin_words_have_no_bigrams(self):
        self.assertEqual(simple_tokenize("AI 구축"), ["ai", "구축"])


class BM25Test(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            ["예산", "사업", "금액"],
            ["일정", "사업", "기간"],
            ["평가", "배점", "사업"],
        ]
        self.bm25 = BM25(self.corpus)

    def test_ranks_matching_document_first(self):
        top = self.bm25.top_k(["배점"], k=3)
        self.assertEqual(top[0][0], 2)
        self.assertEqual(len(top), 1)  # 점수 0인 문서는 빠진다

    def test_common_term_has_non_negative_idf(self):
        self.assertGreaterEqual(self.bm25.idf["사업"], 0)

    def test_candidates_restrict_scope(self):
        self.assertEqual(self.bm25.top_k(["예산"], k=3, candidates=[1, 2]), [])

    def test_unknown_or_empty_query(self):
        self.assertEqual(self.bm25.top_k(["없는말"], k=3), [])
        self.assertEqual(self.bm25.top_k([], k=3), [])

    def test_empty_corpus_rejected(self):
        with self.assertRaises(ValueError):
            BM25([])


if __name__ == "__main__":
    unittest.main()


class DocAwareSearchTest(unittest.TestCase):
    """문서 이름 인식 검색: 사업명·기관명 단어는 문서 고르기에만 쓰고 문서 안 순위는 핵심어로."""

    def test_name_terms_do_not_drown_the_key_term(self):
        from _agent_fixtures import DOC_A, make_store

        store = make_store()
        store.name_min_idf = 0.0  # 청크 12개짜리 가짜 코퍼스에서는 IDF 기준값이 의미 없음
        query = "상병수당 사업 예산"
        aware = store.search(query, top_k=3)
        self.assertEqual(aware[0].chunk.chunk_id, "ch-a6")  # 예산 표
        self.assertEqual(aware[0].doc.doc_id, DOC_A)

        # 핵심어('예산')가 없는 같은 문서 청크는 본문에 '상병수당'이 있든 없든 같은 점수
        aware_scores = {hit.chunk.chunk_id: hit.score for hit in store.search(query, top_k=20)}
        self.assertAlmostEqual(aware_scores["ch-a2"], aware_scores["ch-a10"])

        store.doc_aware = False
        plain_scores = {hit.chunk.chunk_id: hit.score for hit in store.search(query, top_k=20)}
        self.assertGreater(plain_scores["ch-a2"], plain_scores["ch-a10"])  # 평범한 BM25는 기관·사업명 반복에 흔들림

    def test_query_with_only_name_terms_returns_that_document(self):
        from _agent_fixtures import DOC_B, make_store

        store = make_store()
        store.name_min_idf = 0.0
        hits = store.search("한국은행 ECM", top_k=2)
        self.assertTrue(hits)
        self.assertTrue(all(hit.doc.doc_id == DOC_B for hit in hits))
