"""에이전트 테스트용 가짜 코퍼스.

실제 전처리 산출물과 같은 모양을 흉내 낸다.
- section_path에는 큰 제목(Ⅰ., 제1장)만 들어가고, 없으면 "본문"이다.
- "1. 추진 배경" 같은 하위 제목은 짧은 문단 블록으로 따로 나온다.
- 청크는 source_block_ids로 원래 블록을 가리킨다.
"""

from __future__ import annotations

from src.agent.bm25 import simple_tokenize
from src.agent.store import RfpStore

DOC_A = "R26BK01907324"  # 건강보험 상병수당
DOC_B = "R26BK01723903"  # 한국은행 ECM
DOC_C = "R26BK01738166"  # 농구협회 AI 에이전트
SRC = {DOC_A: "aaaa000000000001", DOC_B: "bbbb000000000002", DOC_C: "cccc000000000003"}

DOCUMENTS = [
    {"source_id": SRC[DOC_A], "document_id": DOC_A, "title": "상병수당 본사업 시행을 위한 정보시스템 재구축 사업", "demand_org": "국민건강보험공단"},
    {"source_id": SRC[DOC_B], "document_id": DOC_B, "title": "통합 업무정보관리 시스템(ECM) 구축 사업", "demand_org": "한국은행"},
    {"source_id": SRC[DOC_C], "document_id": DOC_C, "title": "대한민국농구협회 통합정보시스템 AI 에이전트 구축", "demand_org": "사단법인 대한민국농구협회"},
]

BUDGET_A = "| 구분 | 금액 |\n| --- | --- |\n| 사업예산 | 4,203,148,000원 |\n| 사업기간 | 계약일로부터 10개월 |"
SCORE_A = "| 평가항목 | 배점 |\n| --- | --- |\n| 기술평가 | 90 |\n| 가격평가 | 10 |"
BUDGET_B = "| 구분 | 금액 |\n| --- | --- |\n| 사업예산 | 1,200,000,000원 |"

# (doc, block_id, section_path, content_type, text, table_id)
_ROWS = [
    (DOC_A, "a0", "Ⅰ. 사업 개요", "text", "Ⅰ. 사업 개요", None),
    (DOC_A, "a1", "Ⅰ. 사업 개요", "text", "1. 추진 배경", None),
    (DOC_A, "a2", "Ⅰ. 사업 개요", "text", "상병수당 본사업 시행에 따라 정보시스템을 재구축한다.", None),
    (DOC_A, "a3", "Ⅰ. 사업 개요", "text", "2. 사업 범위", None),
    (DOC_A, "a4", "Ⅰ. 사업 개요", "text", "상병수당 신청, 심사, 지급 기능을 개발한다.", None),
    (DOC_A, "a5", "Ⅰ. 사업 개요", "text", "3. 사업 예산", None),
    (DOC_A, "a6", "Ⅰ. 사업 개요", "table", BUDGET_A, "tA1"),
    (DOC_A, "a7", "Ⅳ. 제안서 평가", "text", "Ⅳ. 제안서 평가", None),
    (DOC_A, "a8", "Ⅳ. 제안서 평가", "text", "1. 평가 기준", None),
    (DOC_A, "a9", "Ⅳ. 제안서 평가", "table", SCORE_A, "tA2"),
    (DOC_A, "a10", "Ⅳ. 제안서 평가", "text", "기술평가 85% 이상인 자를 협상적격자로 한다.", None),
    (DOC_B, "b0", "본문", "text", "1. 사업 개요", None),
    (DOC_B, "b1", "본문", "text", "문서중앙화와 전자결재 연계를 위한 ECM 시스템을 구축한다.", None),
    (DOC_B, "b2", "본문", "table", BUDGET_B, "tB1"),
    (DOC_C, "c0", "본문", "text", "3. 기능 요구사항", None),
    (DOC_C, "c1", "본문", "text", "생성형 AI 에이전트가 경기 기록을 조회하고 답변한다. RAG 기반 검색을 포함한다.", None),
]

BLOCKS = []
for order, (doc, block_id, section, ctype, text, table_id) in enumerate(_ROWS):
    row = {"source_id": SRC[doc], "block_id": block_id, "block_order": order, "section_path": section, "content_type": ctype, "table_id": table_id}
    row["table_markdown" if ctype == "table" else "text"] = text
    BLOCKS.append(row)

_HEADING_BLOCKS = {"a0", "a1", "a3", "a5", "a7", "a8", "b0", "c0"}
CHUNKS = [
    {
        "chunk_id": f"ch-{block_id}",
        "source_id": SRC[doc],
        "source_block_ids": [block_id],
        "section_path": section,
        "content_type": ctype,
        "table_id": table_id,
        "raw_text": text,
    }
    for doc, block_id, section, ctype, text, table_id in _ROWS
    if block_id not in _HEADING_BLOCKS
]


def make_store() -> RfpStore:
    return RfpStore.from_records(DOCUMENTS, BLOCKS, CHUNKS, tokenizer=simple_tokenize)
