"""실데이터로 도구 3종을 한 번씩 호출해 보는 스모크 테스트 (API 키 불필요).

    python scripts/smoke_tools.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.store import RfpStore
from src.agent.tools import RfpTools


def show(title: str, result: dict) -> None:
    print(f"\n### {title}")
    text = json.dumps(result, ensure_ascii=False, indent=1)
    print(text if len(text) <= 1800 else text[:1800] + "\n…")


def main() -> None:
    tic = time.perf_counter()
    store = RfpStore.from_processed(ROOT / "data" / "processed")
    print(f"로드: 문서 {len(store.docs)}, 청크 {len(store.chunks)}, Kiwi 토큰 사용={store.use_chunk_tokens}, {time.perf_counter() - tic:.1f}초")
    tools = RfpTools(store)

    show("search_rfp 전체", tools.search_rfp("LLM 기반 장애 대응 챗봇", top_k=3))
    show("search_rfp 문서 안", tools.search_rfp("하자보수 기간", doc_id="R26BK01907324", top_k=2))
    show("get_section 목차", tools.get_section("국민건강보험공단", None))
    show("get_section 절", tools.get_section("R26BK01914519", "사업 개요"))
    show("get_table 키워드", tools.get_table("R26BK01907324", None, "전략 및 방법론 사업 이해도 배점"))


if __name__ == "__main__":
    main()
