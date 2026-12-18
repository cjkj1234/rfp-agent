from __future__ import annotations

import unittest

from _agent_fixtures import DOC_A, DOC_B, DOC_C, make_store

from src.agent.store import heading_level, strip_numbering
from src.agent.tools import TOOL_SPECS, RfpTools


class HeadingTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(heading_level("Ⅲ. 제안요청 내용"), 1)
        self.assertEqual(heading_level("제2장 사업 범위"), 1)
        self.assertEqual(heading_level("1. 사업 개요"), 2)
        self.assertEqual(heading_level("가. 추진 배경"), 3)
        self.assertEqual(heading_level("(1) 수행 범위"), 4)
        self.assertEqual(heading_level("가) 세부 내용"), 5)

    def test_not_headings(self):
        self.assertIsNone(heading_level("1.5배 이상 향상"))
        self.assertIsNone(heading_level("1. " + "긴 문장" * 30))
        self.assertIsNone(heading_level("상병수당 시스템을 구축한다."))
        self.assertIsNone(heading_level("1. 개요\n본문이 이어짐"))

    def test_table_of_contents_lines_are_not_headings(self):
        self.assertIsNone(heading_level("3. 사업 범위 3"))
        self.assertIsNone(heading_level("3. 요구사항 13"))
        self.assertIsNone(heading_level("1. 개요 ········ 1"))
        self.assertIsNone(heading_level("Ⅱ. 사업 추진 방안 - 12 -"))
        self.assertEqual(heading_level("5. 성과지표"), 2)

    def test_only_ganada_syllables_count_as_numbering(self):
        self.assertIsNone(heading_level("류)를 기준으로 자료 구성"))
        self.assertIsNone(heading_level("등. 기타 사항"))
        self.assertEqual(heading_level("하. 기타"), 3)

    def test_latin_roman_numerals(self):
        self.assertEqual(heading_level("IV. 제안 요청 내용"), 1)
        self.assertEqual(heading_level("II) 사업 현황"), 1)
        self.assertIsNone(heading_level("IT 인프라 현황"))

    def test_strip_numbering(self):
        self.assertEqual(strip_numbering("Ⅰ. 사업 개요"), "사업 개요")
        self.assertEqual(strip_numbering("가) 세부"), "세부")
        self.assertEqual(strip_numbering("IV. 제안 요청"), "제안 요청")
        self.assertEqual(strip_numbering("가격 평가"), "가격 평가")  # 번호가 아닌 '가'는 남긴다


class ToolSpecTest(unittest.TestCase):
    def test_strict_specs_require_every_property(self):
        # strict 모드에서는 모든 속성이 required여야 하고, 선택 인자는 null을 허용해야 한다.
        for spec in TOOL_SPECS:
            params = spec["parameters"]
            self.assertTrue(spec["strict"])
            self.assertEqual(set(params["required"]), set(params["properties"]), spec["name"])
            self.assertFalse(params["additionalProperties"])

    def test_specs_match_handlers(self):
        tools = RfpTools(make_store())
        self.assertEqual([s["name"] for s in TOOL_SPECS], tools.names)


class SearchRfpTest(unittest.TestCase):
    def setUp(self):
        self.tools = RfpTools(make_store())

    def test_corpus_wide_search_finds_right_document(self):
        result = self.tools.search_rfp("에이전트 경기 기록 조회")
        self.assertEqual(result["results"][0]["doc_id"], DOC_C)

    def test_title_and_org_are_searchable(self):
        result = self.tools.search_rfp("한국은행 문서중앙화")
        self.assertEqual(result["results"][0]["doc_id"], DOC_B)

    def test_hit_section_is_subheading_path(self):
        result = self.tools.search_rfp("협상적격자", doc_id=DOC_A)
        self.assertEqual(result["results"][0]["section"], "Ⅳ. 제안서 평가 > 1. 평가 기준")

    def test_doc_scope(self):
        result = self.tools.search_rfp("사업예산", doc_id=DOC_B)
        self.assertTrue(result["results"])
        self.assertTrue(all(r["doc_id"] == DOC_B for r in result["results"]))

    def test_top_k_is_capped(self):
        result = self.tools.search_rfp("사업", top_k=100)
        self.assertLessEqual(result["count"], 10)

    def test_empty_query(self):
        self.assertIn("error", self.tools.search_rfp("  "))


class GetSectionTest(unittest.TestCase):
    def setUp(self):
        self.tools = RfpTools(make_store())

    def test_null_section_returns_outline(self):
        result = self.tools.get_section(DOC_A, None)
        self.assertEqual(result["sections"][0], "Ⅰ. 사업 개요")
        self.assertIn("Ⅰ. 사업 개요 > 1. 추진 배경", result["sections"])

    def test_chapter_includes_subsections_until_next_chapter(self):
        result = self.tools.get_section(DOC_A, "사업 개요")
        self.assertEqual(result["section"], "Ⅰ. 사업 개요")
        self.assertIn("재구축", result["text"])
        self.assertIn("4,203,148,000원", result["text"])  # 하위 절의 표도 포함
        self.assertNotIn("협상적격자", result["text"])  # 다음 장은 제외

    def test_subsection_stops_at_sibling(self):
        result = self.tools.get_section(DOC_A, "추진 배경")
        self.assertIn("재구축", result["text"])
        self.assertNotIn("지급 기능", result["text"])

    def test_subheading_found_by_name(self):
        result = self.tools.get_section(DOC_A, "평가 기준")
        self.assertEqual(result["section"], "Ⅳ. 제안서 평가 > 1. 평가 기준")
        self.assertIn("협상적격자", result["text"])
        self.assertIn("| 기술평가 | 90 |", result["text"])

    def test_falls_back_to_preprocessing_section_path(self):
        result = self.tools.get_section(DOC_B, "본문")
        self.assertIn("ECM", result["text"])

    def test_resolve_document_by_org_name(self):
        result = self.tools.get_section("국민건강보험공단", "추진 배경")
        self.assertEqual(result["doc_id"], DOC_A)

    def test_unknown_section_lists_outline(self):
        result = self.tools.get_section(DOC_A, "보안 요구사항")
        self.assertIn("error", result)
        self.assertIn("sections", result)

    def test_unknown_document_gives_candidates(self):
        result = self.tools.get_section("상병수당 ECM", "개요")
        self.assertIn("error", result)
        self.assertIsInstance(result["candidates"], list)

    def test_long_section_is_truncated(self):
        tools = RfpTools(make_store(), section_chars=20)
        result = tools.get_section(DOC_A, "사업 개요")
        self.assertTrue(result["truncated"])


class GetTableTest(unittest.TestCase):
    def setUp(self):
        self.tools = RfpTools(make_store())

    def test_by_query(self):
        result = self.tools.get_table(DOC_A, None, "기술평가 배점")
        self.assertEqual(result["table_id"], "tA2")
        self.assertEqual(result["section"], "Ⅳ. 제안서 평가 > 1. 평가 기준")
        self.assertIn("| 기술평가 | 90 |", result["markdown"])

    def test_by_id(self):
        result = self.tools.get_table(DOC_A, "tA1", None)
        self.assertIn("10개월", result["markdown"])

    def test_list_when_no_id_or_query(self):
        result = self.tools.get_table(DOC_A, None, None)
        self.assertEqual([t["table_id"] for t in result["tables"]], ["tA1", "tA2"])

    def test_unknown_table_id(self):
        result = self.tools.get_table(DOC_A, "nope", None)
        self.assertIn("error", result)

    def test_document_without_tables(self):
        self.assertIn("error", self.tools.get_table(DOC_C, None, "예산"))


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.tools = RfpTools(make_store())

    def test_json_arguments(self):
        result = self.tools.dispatch("search_rfp", '{"query": "ECM", "doc_id": null, "top_k": 3}')
        self.assertEqual(result["results"][0]["doc_id"], DOC_B)

    def test_unknown_tool(self):
        self.assertIn("error", self.tools.dispatch("delete_all", "{}"))

    def test_bad_json(self):
        self.assertIn("error", self.tools.dispatch("search_rfp", "{query:"))

    def test_bad_arguments(self):
        self.assertIn("error", self.tools.dispatch("get_table", '{"wrong": 1}'))


if __name__ == "__main__":
    unittest.main()


class ListRfpsTest(unittest.TestCase):
    def setUp(self):
        from _agent_fixtures import make_store

        self.tools = RfpTools(make_store())

    def test_full_list(self):
        result = self.tools.list_rfps(None)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["total_in_corpus"], 3)
        self.assertTrue(all({"doc_id", "title", "demand_org"} <= set(r) for r in result["rfps"]))

    def test_keyword_filters_title_and_org_ignoring_spaces(self):
        result = self.tools.list_rfps("한국 은행")
        self.assertEqual([r["demand_org"] for r in result["rfps"]], ["한국은행"])
        self.assertEqual(self.tools.list_rfps("AI 에이전트")["count"], 1)
        self.assertEqual(self.tools.list_rfps("없는단어")["count"], 0)

    def test_dispatch(self):
        result = self.tools.dispatch("list_rfps", '{"keyword": null}')
        self.assertEqual(result["count"], 3)
