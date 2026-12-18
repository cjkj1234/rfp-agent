"""data/raw의 원본과 data/metadata.json으로 전처리용 documents_v2 manifest를 만든다.

표준 라이브러리만 쓴다. 기존 파이프라인(prepare_advanced.build_sources_from_manifest)의
규칙을 그대로 따른다: source_id == document_id == source_sha256[:16],
source_relative_path는 raw 기준 상대경로. 에이전트가 문서 ID로 쓰는 입찰공고번호는
bid_notice_no 필드다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".hwp", ".hwpx", ".pdf"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_records(raw_dir: Path, metadata: list[dict]) -> list[dict]:
    by_file = {row["file"]: row for row in metadata}
    records: list[dict] = []
    seen_sha: dict[str, str] = {}
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        meta = by_file.get(path.name)
        if meta is None:
            raise ValueError(f"metadata.json에 없는 원본입니다: {path.name}")
        sha = sha256_file(path)
        if sha in seen_sha:
            raise ValueError(f"같은 내용의 원본이 두 개입니다: {seen_sha[sha]}, {path.name}")
        seen_sha[sha] = path.name
        records.append(
            {
                "schema_version": "documents_v2",
                "source_id": sha[:16],
                # 팀 파이프라인은 document_id == source_id를 검사한다. 공고번호는 bid_notice_no에 둔다.
                "document_id": sha[:16],
                "source_sha256": sha,
                "source_relative_path": unicodedata.normalize("NFC", path.name),
                "source_filename": path.name,
                "file_type": path.suffix[1:].lower(),
                "source_file_size_bytes": path.stat().st_size,
                "filename_aliases": [],
                "all_source_filenames": [path.name],
                "canonical_selection_reason": "g2b_single_rfp_per_notice",
                # 검색 결과와 답변에서 출처를 보여줄 때 쓰는 공고 메타데이터
                "bid_notice_no": meta["doc_id"],
                "title": meta["title"],
                "notice_org": meta["notice_org"],
                "demand_org": meta["demand_org"],
                "notice_date": meta["notice_date"],
                "close_date": meta["close_date"],
                "contract_method": meta["contract_method"],
                "original_filename": meta["original_filename"],
                "source_url": meta["source_url"],
                "quality_flags": [],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "metadata.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "manifest" / "documents_v2.jsonl"
    )
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    records = build_records(args.raw_dir, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    types: dict[str, int] = {}
    for record in records:
        types[record["file_type"]] = types.get(record["file_type"], 0) + 1
    print(f"{len(records)}건 -> {args.output} {types}")


if __name__ == "__main__":
    main()
