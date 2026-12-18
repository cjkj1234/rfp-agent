"""평가: 골든셋으로 검색 기준선과 에이전트를 잰다.

골든셋 한 줄(JSONL) 형식:
{"id": "q001", "category": "table", "question": "...",
 "expected_tools": ["search_rfp", "get_table"], "gold_doc_ids": ["R26BK01907324"],
 "gold_sections": ["사업 예산"], "gold_evidence": ["4,203,148,000원"], "reference_answer": "..."}

gold_evidence는 정답 문서 원문에 그대로 있는 짧은 근거 문구다. 공백과 표 구분자(| /)를 지우고 비교한다.

지표
- 검색 기준선 (API 키 불필요): 질문 그대로 search_rfp 했을 때
  - 문서 단위: 정답 문서가 상위 k에 있는 비율 (hit_at_k, doc_recall_at_k, mrr)
  - 근거 단위: 근거 문구가 든 정답 문서 청크가 상위 k 청크에 있는 비율 (ev_hit_at_1/3/5/10, ev_mrr)
  - 문서 안 검색: 정답 문서로 범위를 좁혔을 때 근거가 상위 k에 있는 비율 (ev_in_doc_hit_at_k).
    에이전트가 문서를 찾은 뒤 doc_id를 주고 다시 검색하는 두 번째 단계를 흉낸다.
- 에이전트
  - tool_recall: 기대 도구 중 실제로 부른 비율
  - doc_retrieval_recall: 정답 문서가 도구 결과에 한 번이라도 나온 비율
  - citation_recall / citation_precision: 답의 출처 ID와 정답 문서 비교
  - 단계 수, 토큰, 시간
- 답 내용의 정확도는 2주차에 LLM 판정으로 더한다.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Any

from src.agent.store import RfpStore

REQUIRED_FIELDS = ("id", "question", "category", "gold_doc_ids", "expected_tools")


def parse_golden(lines: Iterable[str], source: str = "golden") -> list[dict[str, Any]]:
    items = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        for key in REQUIRED_FIELDS:
            if key not in item:
                raise ValueError(f"{source}:{line_number} {key} 필드가 없습니다")
        items.append(item)
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("골든셋 id가 중복됐습니다")
    return items


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as file:
        return parse_golden(file, source=str(path))


def _ratio(hit: Iterable[str], gold: Iterable[str]) -> float | None:
    gold_set = set(gold)
    if not gold_set:
        return None  # "문서에 없음" 유형은 재현율을 따지지 않는다
    return len(gold_set & set(hit)) / len(gold_set)


def score_agent_item(item: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """run은 AgentResult.to_dict() 결과."""
    gold_docs = item.get("gold_doc_ids") or []
    cited = run.get("cited_doc_ids") or []
    expected = item.get("expected_tools") or []
    used = run.get("tools_used") or []
    precision = None
    if cited:
        precision = len(set(cited) & set(gold_docs)) / len(set(cited)) if gold_docs else 0.0
    return {
        "id": item["id"],
        "category": item["category"],
        "tool_recall": _ratio(used, expected),
        "tool_calls": len(used),
        "doc_retrieval_recall": _ratio(run.get("retrieved_doc_ids") or [], gold_docs),
        "citation_recall": _ratio(cited, gold_docs),
        "citation_precision": precision,
        "stopped_by_limit": run.get("stopped") == "max_steps",
        "input_tokens": run.get("input_tokens", 0),
        "output_tokens": run.get("output_tokens", 0),
        "seconds": run.get("seconds", 0.0),
    }


EVIDENCE_KS = (1, 3, 5, 10)
EVIDENCE_DEPTH = 50  # ev_mrr을 계산할 때 보는 최대 순위
_EVIDENCE_NOISE = re.compile(r"[\s/|·•]+")


def normalize_evidence(text: str) -> str:
    """근거 문구 비교용: 공백과 표 구분자를 지운다 (표 칸이 ' / '로 이어진 문제를 피함)."""
    return _EVIDENCE_NOISE.sub("", text)


def _evidence_ranks(hits: list[Any], gold: set[str], evidence: list[str]) -> list[int | None]:
    """근거 문구마다, 그 문구가 든 정답 문서 청크가 처음 나오는 순위 (없으면 None)."""
    texts = [(hit.doc.doc_id, normalize_evidence(hit.chunk.text)) for hit in hits]
    ranks: list[int | None] = []
    for phrase in evidence:
        needle = normalize_evidence(phrase)
        ranks.append(next((r for r, (doc_id, text) in enumerate(texts, 1) if doc_id in gold and needle in text), None))
    return ranks


def retrieval_baseline(store: RfpStore, items: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    """질문 문장을 그대로 BM25에 넣었을 때 정답 문서와 근거 청크가 상위에 드는지."""
    rows = []
    for item in items:
        gold = set(item.get("gold_doc_ids") or [])
        if not gold:
            continue
        hits = store.search(item["question"], top_k=max(k * 3, EVIDENCE_DEPTH))
        ranked = list(dict.fromkeys(hit.doc.doc_id for hit in hits))[:k]
        first = next((rank for rank, doc_id in enumerate(ranked, start=1) if doc_id in gold), None)
        row: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "hit_at_k": first is not None,
            "doc_recall_at_k": len(gold & set(ranked)) / len(gold),
            "mrr": 1 / first if first else 0.0,
            "ranked_doc_ids": ranked,
        }
        evidence = item.get("gold_evidence") or []
        if evidence:
            ranks = _evidence_ranks(hits, gold, evidence)
            for cutoff in EVIDENCE_KS:
                row[f"ev_hit_at_{cutoff}"] = sum(1 for r in ranks if r and r <= cutoff) / len(ranks)
            found = [r for r in ranks if r]
            row["ev_mrr"] = 1 / min(found) if found else 0.0
            row["evidence_ranks"] = ranks
            in_doc: list[Any] = []
            for doc_id in sorted(gold):
                in_doc.extend(store.search(item["question"], doc_id=doc_id, top_k=k))
            in_doc_ranks = _evidence_ranks(in_doc, gold, evidence)
            row["ev_in_doc_hit_at_k"] = sum(1 for r in in_doc_ranks if r) / len(in_doc_ranks)
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], metrics: list[str]) -> dict[str, Any]:
    """전체와 유형별 평균. None(해당 없음)은 평균에서 뺀다."""

    def averages(subset: list[dict[str, Any]]) -> dict[str, float | None]:
        out: dict[str, float | None] = {"n": len(subset)}
        for metric in metrics:
            values = [float(r[metric]) for r in subset if r.get(metric) is not None]
            out[metric] = round(mean(values), 4) if values else None
        return out

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    return {
        "overall": averages(rows),
        "by_category": {name: averages(subset) for name, subset in sorted(by_category.items())},
    }


AGENT_METRICS = [
    "tool_recall",
    "tool_calls",
    "doc_retrieval_recall",
    "citation_recall",
    "citation_precision",
    "stopped_by_limit",
    "input_tokens",
    "output_tokens",
    "seconds",
]
RETRIEVAL_METRICS = [
    "hit_at_k",
    "doc_recall_at_k",
    "mrr",
    *(f"ev_hit_at_{cutoff}" for cutoff in EVIDENCE_KS),
    "ev_mrr",
    "ev_in_doc_hit_at_k",
]
