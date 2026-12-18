"""골든셋 평가 실행.

    python scripts/evaluate.py --mode retrieval          # 검색 기준선 (API 키 불필요)
    python scripts/evaluate.py --mode agent --limit 5    # 에이전트 (OPENAI_API_KEY 필요)

결과는 runs/<시각>_<mode>/ 아래 results.jsonl, summary.json으로 남긴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.evaluate import (
    AGENT_METRICS,
    RETRIEVAL_METRICS,
    load_golden,
    retrieval_baseline,
    score_agent_item,
    summarize,
)
from src.agent.store import RfpStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["retrieval", "agent", "rag"], default="retrieval")
    parser.add_argument("--golden", type=Path, default=ROOT / "data" / "eval" / "golden.jsonl")
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--k", type=int, default=5, help="검색 기준선의 상위 k")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 N문항만 (비용 확인용)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--plain-bm25", action="store_true", help="문서 이름 인식 없이 평범한 BM25로 (비교용)")
    args = parser.parse_args()

    items = load_golden(args.golden)[: args.limit]
    store = RfpStore.from_processed(args.processed)
    store.doc_aware = not args.plain_bm25
    suffix = "_plain" if args.plain_bm25 else ""
    out_dir = ROOT / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.mode}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "retrieval":
        rows = retrieval_baseline(store, items, k=args.k)
        summary = summarize(rows, RETRIEVAL_METRICS)
    else:
        from dotenv import load_dotenv

        from src.agent.agent import make_client, run_agent, run_rag
        from src.agent.tools import RfpTools

        load_dotenv(ROOT / ".env")
        client = make_client()
        tools = RfpTools(store)
        rows = []
        for n, item in enumerate(items, start=1):
            if args.mode == "rag":  # 비교 기준선: 한 번 검색(상위 k) + 도구 없이 답
                run = run_rag(item["question"], tools, client, model=args.model, top_k=args.k).to_dict()
            else:
                run = run_agent(item["question"], tools, client, model=args.model).to_dict()
            row = {**score_agent_item(item, run), "run": run}
            rows.append(row)
            print(f"[{n}/{len(items)}] {item['id']} tools={run['tools_used']} cited={run['cited_doc_ids']}")
        summary = summarize(rows, AGENT_METRICS)

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary["config"] = {
        "mode": args.mode,
        "golden": str(args.golden),
        "n_items": len(items),
        "k": args.k,
        "search": "plain_bm25" if args.plain_bm25 else "doc_aware_bm25",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
