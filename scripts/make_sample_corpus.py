"""테스트용 가짜 코퍼스(문서 3건)를 전처리 산출물 형식으로 쓴다.

실제 RFP 없이 API·MCP 서버·Docker 이미지를 띄워 볼 때 쓴다 (CI의 Docker 스모크 테스트).

    python scripts/make_sample_corpus.py /tmp/sample
    RFP_PROCESSED_DIR=/tmp/sample uvicorn src.api:app
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from _agent_fixtures import BLOCKS, CHUNKS, DOCUMENTS


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "sample")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "documents_advanced_v1.jsonl", DOCUMENTS)
    write_jsonl(out / "blocks_advanced_v1.jsonl", BLOCKS)
    write_jsonl(out / "chunks_advanced_v2.jsonl", CHUNKS)
    print(f"{out}: 문서 {len(DOCUMENTS)}, 블록 {len(BLOCKS)}, 청크 {len(CHUNKS)}")


if __name__ == "__main__":
    main()
