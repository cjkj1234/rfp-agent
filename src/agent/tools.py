"""에이전트가 호출하는 도구 3종과 OpenAI 함수 스키마.

- search_rfp: 키워드로 청크 검색 (전체 문서 또는 한 문서 안)
- get_section: 한 문서의 특정 섹션 본문 전체
- get_table: 한 문서의 표 (표 ID 또는 키워드)

도구는 예외를 던지지 않고 {"error": ...}를 돌려준다. 모델이 오류를 보고 인자를
고쳐 다시 부를 수 있게 하기 위해서다.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from src.agent.store import Block, RfpStore, _norm

MAX_TOP_K = 10
MAX_OUTLINE_ITEMS = 80
DEFAULT_SECTION_CHARS = 6000
DEFAULT_TABLE_CHARS = 4000

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_rfp",
        "description": (
            "나라장터 제안요청서(RFP) 코퍼스에서 키워드로 관련 구절을 찾는다. "
            "어느 문서에 있는지 모를 때는 doc_id를 null로 두고 전체에서 찾는다. "
            "결과의 doc_id와 section을 get_section, get_table에 넘겨 원문을 더 읽을 수 있다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "검색어. 사업명, 기관명, 요구사항 키워드 등"},
                "doc_id": {
                    "type": ["string", "null"],
                    "description": "특정 문서 안에서만 찾을 때 입찰공고번호(예: R26BK01907324). 전체 검색은 null",
                },
                "top_k": {
                    "type": ["integer", "null"],
                    "description": f"결과 개수 (기본 5, 최대 {MAX_TOP_K})",
                },
            },
            "required": ["query", "doc_id", "top_k"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_section",
        "description": (
            "한 문서에서 섹션 이름(일부만 써도 됨)으로 해당 섹션 본문 전체를 가져온다. "
            "section을 null로 두면 그 문서의 섹션 목차를 돌려준다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "입찰공고번호 또는 공고명·기관명"},
                "section": {
                    "type": ["string", "null"],
                    "description": "섹션 이름 또는 일부 (예: '사업 개요', '평가 기준'). 목차만 볼 때는 null",
                },
            },
            "required": ["doc_id", "section"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_table",
        "description": (
            "한 문서의 표를 Markdown으로 가져온다. table_id를 알면 그 표를, 모르면 query로 "
            "가장 관련 있는 표를 찾는다(결과의 other_candidates에 다음 후보 표가 있으니, "
            "원하는 표가 아니면 그 table_id로 다시 부른다). 둘 다 null이면 표 목록을 돌려준다. "
            "예산, 일정, 평가 배점, 인력 요건처럼 표로 정리된 정보에 쓴다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "입찰공고번호 또는 공고명·기관명"},
                "table_id": {"type": ["string", "null"], "description": "search_rfp 결과에 나온 표 ID"},
                "query": {"type": ["string", "null"], "description": "찾을 표의 내용 키워드 (예: '기술평가 배점')"},
            },
            "required": ["doc_id", "table_id", "query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "list_rfps",
        "description": (
            "코퍼스에 있는 제안요청서 전체 목록(입찰공고번호, 공고명, 수요기관, 공고일)을 돌려준다. "
            "'모두 찾아줘', '몇 건이야', '어떤 사업들이 있어'처럼 코퍼스 전체를 훑어야 하는 질문에 먼저 쓴다. "
            "keyword를 주면 공고명·기관명에 그 단어가 모두 들어간 것만 남긴다(공백 무시). "
            "본문 내용(예산, 기간 등)은 들어 있지 않으므로 필요하면 문서별로 search_rfp를 더 부른다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": ["string", "null"],
                    "description": "공고명·기관명 필터 (예: 'ISP', '대학교'). 전체 목록은 null",
                },
            },
            "required": ["keyword"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def _clip(text: str, limit: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit] + "\n…(이하 생략)", True)


class RfpTools:
    def __init__(
        self,
        store: RfpStore,
        section_chars: int = DEFAULT_SECTION_CHARS,
        table_chars: int = DEFAULT_TABLE_CHARS,
    ):
        self.store = store
        self.section_chars = section_chars
        self.table_chars = table_chars
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "search_rfp": self.search_rfp,
            "get_section": self.get_section,
            "get_table": self.get_table,
            "list_rfps": self.list_rfps,
        }

    @property
    def names(self) -> list[str]:
        return list(self._handlers)

    def dispatch(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            return {"error": f"알 수 없는 도구입니다: {name}", "available": self.names}
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        except json.JSONDecodeError as error:
            return {"error": f"인자가 JSON이 아닙니다: {error}"}
        try:
            return handler(**args)
        except TypeError as error:
            return {"error": f"인자가 맞지 않습니다: {error}"}

    # ------------------------------------------------------------------ 공통
    def _doc_or_error(self, ref: str | None) -> tuple[Any, dict[str, Any] | None]:
        doc = self.store.resolve_doc(ref)
        if doc is not None:
            return doc, None
        candidates = [d.brief() for d in self.store.doc_candidates(ref or "")]
        return None, {
            "error": f"문서를 하나로 특정하지 못했습니다: {ref!r}. 입찰공고번호(doc_id)로 다시 호출하세요.",
            "candidates": candidates,
        }

    # ------------------------------------------------------------------ 도구
    def search_rfp(self, query: str, doc_id: str | None = None, top_k: int | None = None) -> dict[str, Any]:
        if not query or not query.strip():
            return {"error": "query가 비었습니다"}
        k = max(1, min(int(top_k or 5), MAX_TOP_K))
        scope = None
        if doc_id:
            doc, error = self._doc_or_error(doc_id)
            if error:
                return error
            scope = doc.doc_id
        hits = self.store.search(query, doc_id=scope, top_k=k)
        return {
            "query": query,
            "doc_id": scope,
            "count": len(hits),
            "results": [hit.to_dict() for hit in hits],
        }

    def _outline(self, doc_id: str) -> list[str]:
        """목차 (장·절 수준). 제목을 못 찾은 문서는 전처리의 section_path 목록."""
        headings = self.store.outline(doc_id, max_level=2)
        if headings:
            return [h.path for h in headings[:MAX_OUTLINE_ITEMS]]
        paths = dict.fromkeys(b.section_path for b in self.store.blocks.get(doc_id, []))
        return list(paths)[:MAX_OUTLINE_ITEMS]

    def get_section(self, doc_id: str, section: str | None = None) -> dict[str, Any]:
        doc, error = self._doc_or_error(doc_id)
        if error:
            return error
        if not section:
            return {**doc.brief(), "sections": self._outline(doc.doc_id)}
        matches = self.store.find_sections(doc.doc_id, section)
        if matches:
            chosen = matches[0].path
            blocks = self.store.section_blocks(doc.doc_id, matches[0])
            others = [h.path for h in matches[1:5]]
        else:
            # 제목 문단으로 못 찾으면 전처리의 장 이름(section_path)으로 한 번 더 찾는다.
            key = _norm(section)
            blocks = [b for b in self.store.blocks.get(doc.doc_id, []) if key and key in _norm(b.section_path)]
            if not blocks:
                return {
                    **doc.brief(),
                    "error": f"'{section}'와 맞는 섹션이 없습니다. 목차에서 골라 다시 부르거나 search_rfp를 쓰세요.",
                    "sections": self._outline(doc.doc_id),
                }
            chosen, others = blocks[0].section_path, []
        text, truncated = _clip(self._render(blocks), self.section_chars)
        return {
            **doc.brief(),
            "section": chosen,
            "other_matches": others,
            "text": text,
            "truncated": truncated,
        }

    @staticmethod
    def _render(blocks: list[Block]) -> str:
        parts = []
        for block in blocks:
            if block.content_type == "image" or block.scope != "body" or not block.text.strip():
                continue
            prefix = f"[표 {block.table_id}]\n" if block.content_type == "table" else ""
            parts.append(prefix + block.text.strip())
        return "\n\n".join(parts)

    def get_table(self, doc_id: str, table_id: str | None = None, query: str | None = None) -> dict[str, Any]:
        doc, error = self._doc_or_error(doc_id)
        if error:
            return error
        tables = self.store.tables(doc.doc_id)
        if not tables:
            return {**doc.brief(), "error": "이 문서에는 추출된 표가 없습니다"}
        if table_id:
            table = next((t for t in tables if t.table_id == table_id), None)
            if table is None:
                return {**doc.brief(), "error": f"표 {table_id}가 없습니다", "tables": self._table_index(tables)}
        elif query:
            hits = self.store.search(query, doc_id=doc.doc_id, top_k=12, content_type="table")
            by_id = {t.table_id: t for t in tables}
            ranked = [by_id[tid] for tid in dict.fromkeys(h.chunk.table_id for h in hits) if tid in by_id]
            table = ranked[0] if ranked else None
            others = ranked[1:4]
            if table is None:
                return {**doc.brief(), "error": f"'{query}'와 관련된 표를 찾지 못했습니다", "tables": self._table_index(tables)}
        else:
            return {**doc.brief(), "tables": self._table_index(tables)}
        markdown, truncated = _clip(table.text, self.table_chars)
        result = {
            **doc.brief(),
            "table_id": table.table_id,
            "section": self.store.block_section(table),
            "markdown": markdown,
            "truncated": truncated,
        }
        if query and not table_id and others:
            # 키워드 검색 1위가 틀릴 수 있으니 다음 후보를 같이 준다 (table_id로 다시 부르면 됨)
            result["other_candidates"] = self._table_index(others)
        return result

    def list_rfps(self, keyword: str | None = None) -> dict[str, Any]:
        """전체 공고 목록 (최근 공고일 순). keyword는 공백으로 나눈 단어가 모두 공고명·기관명에 있어야 한다."""
        docs = sorted(self.store.docs.values(), key=lambda d: (d.notice_date or "", d.doc_id), reverse=True)
        terms = [_norm(t) for t in (keyword or "").split() if _norm(t)]
        if terms:
            docs = [d for d in docs if all(t in _norm(f"{d.title} {d.demand_org}") for t in terms)]
        return {
            "keyword": keyword,
            "count": len(docs),
            "total_in_corpus": len(self.store.docs),
            "rfps": [{**d.brief(), "notice_date": d.notice_date} for d in docs],
        }

    def _table_index(self, tables: list[Block], limit: int = 40) -> list[dict[str, str | None]]:
        """표 목록: ID, 속한 섹션, 첫 줄 미리보기."""
        index = []
        for table in tables[:limit]:
            first_line = next((line for line in table.text.splitlines() if line.strip()), "")
            index.append(
                {"table_id": table.table_id, "section": self.store.block_section(table), "preview": first_line[:120]}
            )
        return index
