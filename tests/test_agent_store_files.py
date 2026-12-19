"""from_processed가 .jsonl과 배포용 .jsonl.gz를 모두 읽는지 확인한다."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from _agent_fixtures import BLOCKS, CHUNKS, DOCUMENTS

from src.agent.bm25 import simple_tokenize
from src.agent.store import RfpStore

FILES = {"documents_advanced_v1": DOCUMENTS, "blocks_advanced_v1": BLOCKS, "chunks_advanced_v2": CHUNKS}


def _write(root: Path, stem: str, rows: list[dict], gz: bool) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if gz:
        with gzip.open(root / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as file:
            file.write(text)
    else:
        (root / f"{stem}.jsonl").write_text(text, encoding="utf-8")


class FromProcessedTest(unittest.TestCase):
    def _load(self, gz_stems: set[str]) -> RfpStore:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stem, rows in FILES.items():
                _write(root, stem, rows, gz=stem in gz_stems)
            return RfpStore.from_processed(root, tokenizer=simple_tokenize)

    def test_plain_and_gzip_give_same_store(self):
        plain = self._load(set())
        packed = self._load(set(FILES))
        mixed = self._load({"chunks_advanced_v2"})
        for store in (plain, packed, mixed):
            self.assertEqual(len(store.docs), len(DOCUMENTS))
            self.assertEqual(len(store.chunks), len(CHUNKS))
            self.assertEqual(sum(map(len, store.blocks.values())), len(BLOCKS))

    def test_missing_file_names_the_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "documents_advanced_v1", DOCUMENTS, gz=False)
            _write(root, "chunks_advanced_v2", CHUNKS, gz=True)
            with self.assertRaises(FileNotFoundError) as caught:
                RfpStore.from_processed(root, tokenizer=simple_tokenize)
            self.assertIn("blocks_advanced_v1", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
