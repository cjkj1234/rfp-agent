"""골든셋 작성용: 전처리 블록에서 정규식으로 원문을 찾아 공고번호·섹션과 함께 보여준다.

    python scripts/grep_rfp.py "사업\\s*기간" --doc R26BK01907324 --limit 5
    python scripts/grep_rfp.py "기술.{0,10}평가.{0,20}\\d+\\s*%" --limit 2 --per-doc 1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.store import RfpStore, _read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pattern")
    parser.add_argument("--doc", action="append", default=[], help="입찰공고번호 (여러 번 가능)")
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--per-doc", type=int, default=3)
    parser.add_argument("--context", type=int, default=120, help="일치 앞뒤로 보여줄 글자 수")
    parser.add_argument("--tables", action="store_true", help="표 블록만")
    parser.add_argument("--outline", action="store_true", help="패턴 대신 문서 목차 출력")
    args = parser.parse_args()

    documents = list(_read_jsonl(args.processed / "documents_advanced_v1.jsonl"))
    blocks = _read_jsonl(args.processed / "blocks_advanced_v1.jsonl")
    store = RfpStore.from_records(documents, blocks, [], tokenizer=lambda text: [])
    doc_ids = args.doc or sorted(store.docs)

    if args.outline:
        for doc_id in doc_ids:
            doc = store.docs[doc_id]
            print(f"## {doc_id} {doc.title} ({doc.demand_org})")
            for heading in store.outline(doc_id, max_level=4):
                print("  " * (heading.level - 1) + heading.text)
        return

    pattern = re.compile(args.pattern)
    shown = 0
    for doc_id in doc_ids:
        per_doc = 0
        for block in store.blocks.get(doc_id, []):
            if args.tables and block.content_type != "table":
                continue
            for match in pattern.finditer(block.text):
                start = max(0, match.start() - args.context)
                end = min(len(block.text), match.end() + args.context)
                snippet = " ".join(block.text[start:end].split())
                print(json.dumps({"doc": doc_id, "org": store.docs[doc_id].demand_org,
                                  "section": store.block_section(block), "type": block.content_type,
                                  "table_id": block.table_id, "text": snippet}, ensure_ascii=False))
                shown += 1
                per_doc += 1
                break
            if per_doc >= args.per_doc or shown >= args.limit:
                break
        if shown >= args.limit:
            break


if __name__ == "__main__":
    main()
