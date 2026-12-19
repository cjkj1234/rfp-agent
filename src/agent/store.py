"""전처리·청킹 결과를 읽어 문서·섹션·표 단위로 조회하는 저장소.

입력은 기존 파이프라인 산출물이다 (문서 ID = manifest의 bid_notice_no).
- documents_advanced_v1.jsonl: 문서 1건당 1행 (manifest의 공고 메타데이터 포함)
- blocks_advanced_v1.jsonl: 문단·표 블록 (section_path, table_markdown)
- chunks_advanced_v2.jsonl(.gz): 검색 단위 청크 (raw_text, bm25_tokens)

문서 ID는 나라장터 입찰공고번호(bid_notice_no)를 쓴다.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent.bm25 import BM25, Tokenizer, kiwi_tokenizer, simple_tokenize

DOC_ID_PATTERN = re.compile(r"R\d{2}BK\d{8}")
_SPACES = re.compile(r"\s+")

# 전처리의 section_path는 큰 제목(Ⅰ., 제1장)만 잡는다. 장 하나가 수십 쪽이라
# 에이전트용으로는 짧은 문단 중 번호가 붙은 것을 하위 제목으로 보고 목차를 만든다.
# "가나다" 번호. [가-하]는 한글 음절 대부분을 포함하므로 쓰면 안 된다.
_GANADA = "가나다라마바사아자차카타파하"
_ROMAN = r"(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+|(?:X|IX|IV|V?I{1,3}|V)(?=\s*[.)]))"
HEADING_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (1, re.compile(rf"^(?:{_ROMAN}|제\s*\d+\s*장)\s*[.)]?\s*\S")),
    (2, re.compile(r"^\d{1,2}\.\s*[^\d\s]")),  # 1. 사업 개요 (1.5 같은 숫자는 제외)
    (3, re.compile(rf"^[{_GANADA}]\.\s*\S")),  # 가. 추진 배경
    (4, re.compile(r"^(?:\d{1,2}\)|\(\d{1,2}\))\s*\S")),  # 1) 또는 (1)
    (5, re.compile(rf"^(?:[{_GANADA}]\)|\([{_GANADA}]\))\s*\S")),  # 가) 또는 (가)
)
MAX_HEADING_CHARS = 60
# 목차 줄: "3. 사업 범위 3", "1. 개요 ····· 1", "제2장 사업개요 - 5 -" (끝에 쪽 번호나 점선)
_TOC_LINE = re.compile(r"(?:\s\d{1,3}|[·.․‥…∙・･_\-]{3,}\s*\d{0,3}|-\s*\d{1,3}\s*-)\s*$")
_NUMBERING = re.compile(
    rf"^(?:{_ROMAN}|제\s*\d+\s*장|\d{{1,2}}(?=\s*[.)])|[{_GANADA}](?=\s*[.)])|\(\d{{1,2}}\)|\([{_GANADA}]\))\s*[.)]?\s*"
)


def _norm(text: str) -> str:
    """공백을 없애고 소문자로. 섹션 이름·기관명 부분 일치용."""
    return _SPACES.sub("", text or "").casefold()


def strip_numbering(heading: str) -> str:
    """'Ⅰ. 사업 개요' -> '사업 개요'."""
    return _NUMBERING.sub("", heading.strip(), count=1)


def _clean_chapter(section_path: str) -> str:
    """'Ⅰ | | 사업 개관' -> 'Ⅰ 사업 개관'. 표 상자에서 온 구분자를 걷어낸다."""
    return " ".join(part for part in re.split(r"\s*\|\s*", section_path) if part).strip()[:MAX_HEADING_CHARS * 2]


def heading_level(text: str) -> int | None:
    """짧은 한 줄 문단이 번호로 시작하면 제목 수준(1~5), 아니면 None."""
    stripped = (text or "").strip()
    if not stripped or len(stripped) > MAX_HEADING_CHARS or "\n" in stripped:
        return None
    if _TOC_LINE.search(stripped):
        return None
    for level, rule in HEADING_RULES:
        if rule.match(stripped):
            return level
    return None


@dataclass(frozen=True)
class Heading:
    index: int  # 문서 블록 목록에서의 위치
    level: int
    text: str
    path: str  # 상위 제목을 ' > '로 이은 경로


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    source_id: str
    title: str
    demand_org: str
    notice_org: str = ""
    notice_date: str = ""
    close_date: str = ""
    source_url: str = ""

    def brief(self) -> dict[str, str]:
        return {"doc_id": self.doc_id, "title": self.title, "demand_org": self.demand_org}


@dataclass(frozen=True)
class Block:
    block_id: str
    doc_id: str
    order: int
    section_path: str
    content_type: str  # text | table | image
    text: str
    table_id: str | None = None
    scope: str = "body"  # body | furniture(머리말·꼬리말·각주)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section_path: str
    content_type: str
    text: str
    table_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    tokens: tuple[str, ...] | None = None  # 청킹 단계의 Kiwi 토큰
    block_ids: tuple[str, ...] = ()


@dataclass
class SearchHit:
    chunk: Chunk
    doc: DocMeta
    score: float
    section: str = ""

    def to_dict(self, snippet_chars: int = 400) -> dict[str, Any]:
        text = self.chunk.text.strip()
        return {
            "doc_id": self.doc.doc_id,
            "title": self.doc.title,
            "demand_org": self.doc.demand_org,
            "section": self.section or self.chunk.section_path,
            "content_type": self.chunk.content_type,
            "table_id": self.chunk.table_id,
            "chunk_id": self.chunk.chunk_id,
            "score": round(self.score, 3),
            "snippet": text if len(text) <= snippet_chars else text[:snippet_chars] + "…",
        }


@dataclass
class RfpStore:
    docs: dict[str, DocMeta]
    blocks: dict[str, list[Block]]  # doc_id -> 순서대로
    chunks: list[Chunk]
    tokenizer: Tokenizer = simple_tokenize
    use_chunk_tokens: bool = False
    doc_aware: bool = True  # 문서 이름 인식 검색 (_doc_aware_top_k 참고). False면 평범한 BM25
    # 이 IDF 미만의 흔한 단어(구축, 정보, 시스템, 사업)는 이름 단어로 보지 않는다.
    # IDF 2는 전체 청크의 약 13% 이상에 나오는 단어. 골든셋에서 0/2/3을 비교해 골랐다 (README).
    name_min_idf: float = 2.0
    _bm25: BM25 | None = field(default=None, init=False, repr=False)
    _name_terms: dict[str, frozenset[str]] = field(default_factory=dict, init=False, repr=False)
    _chunks_by_doc: dict[str, list[int]] = field(default_factory=dict, init=False, repr=False)
    _outline: dict[str, list[Heading]] = field(default_factory=dict, init=False, repr=False)
    _block_path: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        for doc_id, doc_blocks in self.blocks.items():
            self._outline[doc_id] = self._build_outline(doc_blocks)
        corpus: list[list[str]] = []
        meta_cache: dict[tuple[str, str], list[str]] = {}
        for i, chunk in enumerate(self.chunks):
            self._chunks_by_doc.setdefault(chunk.doc_id, []).append(i)
            doc = self.docs.get(chunk.doc_id)
            key = (chunk.doc_id, chunk.section_path)
            if key not in meta_cache:
                # 공고명·기관명·섹션 이름도 검색되게 토큰에 더한다 ("건강보험공단 일정" 같은 질의).
                header = f"{doc.title} {doc.demand_org} " if doc else ""
                meta_cache[key] = self.tokenizer(header + chunk.section_path)
            body = (
                list(chunk.tokens)
                if self.use_chunk_tokens and chunk.tokens is not None
                else self.tokenizer(chunk.text)
            )
            corpus.append(meta_cache[key] + body)
        self._bm25 = BM25(corpus) if corpus else None
        self._name_terms = {
            doc_id: frozenset(self.tokenizer(f"{doc.title} {doc.demand_org}")) for doc_id, doc in self.docs.items()
        }

    def _build_outline(self, doc_blocks: list[Block]) -> list[Heading]:
        """제목 문단으로 목차를 만들고, 블록마다 속한 제목 경로를 기록한다.

        장 제목은 1칸짜리 표 상자("Ⅰ | 사업개요")로 들어가는 경우가 많다. 그래서 전처리가
        잡은 장 경계(section_path가 바뀌는 지점)도 1수준 제목으로 쓴다.
        """
        outline: list[Heading] = []
        stack: list[Heading] = []
        previous_section = None

        def push(index: int, level: int, text: str) -> None:
            while stack and stack[-1].level >= level:
                stack.pop()
            path = " > ".join([h.text for h in stack] + [text])
            heading = Heading(index, level, text, path)
            stack.append(heading)
            outline.append(heading)

        for index, block in enumerate(doc_blocks):
            if block.scope != "body":
                self._block_path[block.block_id] = stack[-1].path if stack else block.section_path
                continue
            is_text = block.content_type == "text"
            level = heading_level(block.text) if is_text else None
            section = block.section_path
            if section != previous_section and section not in {"", "본문"} and level != 1:
                push(index, 1, _clean_chapter(section))
            previous_section = section
            if level is not None:
                push(index, level, " ".join(block.text.split()))
            self._block_path[block.block_id] = stack[-1].path if stack else block.section_path
        return outline

    # ------------------------------------------------------------------ 생성
    @classmethod
    def from_records(
        cls,
        documents: Iterable[dict[str, Any]],
        blocks: Iterable[dict[str, Any]],
        chunks: Iterable[dict[str, Any]],
        tokenizer: Tokenizer | None = None,
    ) -> RfpStore:
        """JSONL 행(dict)에서 만든다. tokenizer를 주지 않으면 Kiwi를 시도한다."""
        docs: dict[str, DocMeta] = {}
        source_to_doc: dict[str, str] = {}
        for row in documents:
            # 입찰공고번호를 문서 ID로 쓴다. 파이프라인의 document_id는 source_id와 같은 해시다.
            doc_id = str(row.get("bid_notice_no") or row.get("document_id") or row["source_id"])
            source_to_doc[str(row["source_id"])] = doc_id
            docs[doc_id] = DocMeta(
                doc_id=doc_id,
                source_id=str(row["source_id"]),
                title=str(row.get("title") or row.get("source_filename") or doc_id),
                demand_org=str(row.get("demand_org") or ""),
                notice_org=str(row.get("notice_org") or ""),
                notice_date=str(row.get("notice_date") or ""),
                close_date=str(row.get("close_date") or ""),
                source_url=str(row.get("source_url") or ""),
            )

        def doc_of(row: dict[str, Any]) -> str:
            source_id = str(row.get("source_id") or "")
            return source_to_doc.get(source_id) or str(row.get("document_id") or source_id)

        by_doc: dict[str, list[Block]] = {}
        for i, row in enumerate(blocks):
            content_type = str(row.get("content_type") or "text")
            text = row.get("table_markdown") if content_type == "table" else row.get("text")
            if content_type != "table" and not str(text or "").strip():
                continue  # 빈 블록(그림 자리, 빈 문단 등)은 조회에 쓸 일이 없다
            block = Block(
                block_id=str(row.get("block_id") or f"b{i}"),
                doc_id=doc_of(row),
                order=int(row.get("block_order", i)),
                section_path=str(row.get("section_path") or "본문"),
                content_type=content_type,
                text=str(text or ""),
                table_id=row.get("table_id"),
                scope=str(row.get("scope") or "body"),
            )
            by_doc.setdefault(block.doc_id, []).append(block)
        for doc_blocks in by_doc.values():
            doc_blocks.sort(key=lambda b: b.order)

        chunk_list = [
            Chunk(
                chunk_id=str(row.get("chunk_id") or f"c{i}"),
                doc_id=doc_of(row),
                section_path=str(row.get("section_path") or "본문"),
                content_type=str(row.get("content_type") or "text"),
                text=str(row.get("raw_text") or row.get("embedding_text") or ""),
                table_id=row.get("table_id"),
                page_start=row.get("page_start"),
                page_end=row.get("page_end"),
                tokens=tuple(row["bm25_tokens"]) if row.get("bm25_tokens") else None,
                block_ids=tuple(row.get("source_block_ids") or ()),
            )
            for i, row in enumerate(chunks)
        ]

        use_chunk_tokens = False
        if tokenizer is None:
            kiwi = kiwi_tokenizer()
            # 청크의 토큰은 Kiwi로 만들었으므로 질의도 Kiwi일 때만 그대로 쓴다.
            tokenizer, use_chunk_tokens = (kiwi, True) if kiwi else (simple_tokenize, False)
        return cls(docs, by_doc, chunk_list, tokenizer=tokenizer, use_chunk_tokens=use_chunk_tokens)

    @classmethod
    def from_processed(cls, processed_dir: str | Path, tokenizer: Tokenizer | None = None) -> RfpStore:
        root = Path(processed_dir)
        return cls.from_records(
            _read_jsonl(_jsonl_path(root, "documents_advanced_v1")),
            _read_jsonl(_jsonl_path(root, "blocks_advanced_v1")),
            _read_jsonl(_jsonl_path(root, "chunks_advanced_v2")),
            tokenizer=tokenizer,
        )

    # ------------------------------------------------------------------ 조회
    def resolve_doc(self, ref: str | None) -> DocMeta | None:
        """공고번호, 또는 공고명·기관명 일부로 문서를 찾는다. 후보가 여럿이면 None."""
        if not ref:
            return None
        match = DOC_ID_PATTERN.search(ref)
        if match and match.group(0) in self.docs:
            return self.docs[match.group(0)]
        key = _norm(ref)
        found = [d for d in self.docs.values() if key and (key in _norm(d.title) or key in _norm(d.demand_org))]
        return found[0] if len(found) == 1 else None

    def doc_candidates(self, ref: str, limit: int = 5) -> list[DocMeta]:
        key = _norm(ref)
        scored = []
        for doc in self.docs.values():
            target = _norm(doc.title + doc.demand_org)
            overlap = sum(1 for i in range(len(key) - 1) if key[i : i + 2] in target)
            if overlap:
                scored.append((overlap, doc))
        scored.sort(key=lambda item: -item[0])
        return [doc for _, doc in scored[:limit]]

    def search(
        self,
        query: str,
        doc_id: str | None = None,
        top_k: int = 5,
        content_type: str | None = None,
    ) -> list[SearchHit]:
        if self._bm25 is None:
            return []
        candidates: Iterable[int] | None = None
        if doc_id is not None:
            candidates = self._chunks_by_doc.get(doc_id, [])
        if content_type is not None:
            base = range(len(self.chunks)) if candidates is None else candidates
            candidates = [i for i in base if self.chunks[i].content_type == content_type]
        if self.doc_aware:
            hits = self._doc_aware_top_k(self.tokenizer(query), top_k, candidates)
        else:
            hits = self._bm25.top_k(self.tokenizer(query), top_k, candidates)
        return [
            SearchHit(self.chunks[i], self.docs[self.chunks[i].doc_id], score, self.chunk_section(self.chunks[i]))
            for i, score in hits
        ]

    def _doc_aware_top_k(
        self, query: list[str], k: int, candidates: Iterable[int] | None
    ) -> list[tuple[int, float]]:
        """문서 이름 인식 BM25.

        "한국은행 ECM 사업의 사업기간"처럼 질문에 사업명·기관명이 들어 있으면, 그 단어들은
        해당 문서의 거의 모든 청크에 나와서 문서 안 순위를 흔든다 (기관명을 여러 번 쓴 청크가 이김).
        그래서 문서 d의 청크를 매길 때는
          점수 = BM25(질문 - d의 이름 단어, 청크) + sum(idf(질문과 겹치는 d의 이름 단어))
        로 계산한다. 이름 단어는 문서 단위 상수 가산점이 되어 문서 고르기에만 쓰이고,
        문서 안 순위는 나머지 핵심어(사업기간, 배점 등)로 정해진다. 단어 하나가 tf=1로 맞을 때
        BM25 점수가 대략 idf이므로 가산점도 같은 척도다.

        "사업", "시스템"처럼 제목에도 본문에도 흔한 단어는 이름으로 보지 않는다(name_min_idf).
        Kiwi가 "사업기간"을 "사업"+"기간"으로 나누기 때문에, 이걸 빼면 핵심어가 반쯤 사라진다.
        """
        assert self._bm25 is not None
        idf = self._bm25.idf
        terms = [term for term in dict.fromkeys(query) if term in idf]
        if not terms or k <= 0:
            return []
        plans: dict[str, tuple[list[str], float]] = {}
        scored: list[tuple[int, float]] = []
        for i in range(len(self.chunks)) if candidates is None else candidates:
            doc_id = self.chunks[i].doc_id
            plan = plans.get(doc_id)
            if plan is None:
                names = self._name_terms.get(doc_id, frozenset())
                named = [t for t in terms if t in names and idf[t] >= self.name_min_idf]
                content = [t for t in terms if t not in named]
                plan = (content, named, sum(idf[t] for t in named))
                plans[doc_id] = plan
            content, _named, bonus = plan
            score = (self._bm25.score(content, i) if content else 0.0) + bonus
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def chunk_section(self, chunk: Chunk) -> str:
        """청크 첫 블록이 속한 하위 제목 경로. 모르면 전처리의 section_path."""
        for block_id in chunk.block_ids:
            if block_id in self._block_path:
                return self._block_path[block_id]
        return chunk.section_path

    def block_section(self, block: Block) -> str:
        return self._block_path.get(block.block_id, block.section_path)

    def outline(self, doc_id: str, max_level: int = 5) -> list[Heading]:
        return [h for h in self._outline.get(doc_id, []) if h.level <= max_level]

    def find_sections(self, doc_id: str, section_query: str) -> list[Heading]:
        """제목 부분 일치. 번호를 뺀 제목이 정확히 같은 것 > 상위 수준 > 앞쪽 순."""
        key = _norm(strip_numbering(section_query))
        if not key:
            return []
        matches = [h for h in self._outline.get(doc_id, []) if key in _norm(h.text)]
        return sorted(matches, key=lambda h: (_norm(strip_numbering(h.text)) != key, h.level, h.index))

    def section_blocks(self, doc_id: str, heading: Heading) -> list[Block]:
        """제목부터 같은 수준 이상의 다음 제목 직전까지의 블록 (하위 섹션 포함)."""
        doc_blocks = self.blocks.get(doc_id, [])
        end = len(doc_blocks)
        for other in self._outline.get(doc_id, []):
            if other.index > heading.index and other.level <= heading.level:
                end = other.index
                break
        return doc_blocks[heading.index : end]

    def tables(self, doc_id: str) -> list[Block]:
        return [b for b in self.blocks.get(doc_id, []) if b.content_type == "table" and b.text.strip()]


def _jsonl_path(root: Path, stem: str) -> Path:
    """<stem>.jsonl.gz가 있으면 그것, 없으면 <stem>.jsonl (배포용으로 압축한 파일도 읽는다)."""
    for path in (root / f"{stem}.jsonl.gz", root / f"{stem}.jsonl"):
        if path.exists():
            return path
    raise FileNotFoundError(f"전처리 파일이 없습니다: {root}/{stem}.jsonl(.gz)")


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)
