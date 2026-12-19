"""데모 배포용 코퍼스 내려받기 (app/corpus.py). 네트워크 없이 urlopen을 가짜로 바꿔 확인한다."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import corpus


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DownloadFromGithubTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "corpus"
        self.requests = []

    def _fake_urlopen(self, request, timeout):
        self.requests.append(request)
        name = request.full_url.rsplit("/", 1)[-1]
        return _Response(f"data:{name}".encode())

    def test_downloads_three_files_with_token_and_raw_accept(self):
        with mock.patch.object(corpus.urllib.request, "urlopen", self._fake_urlopen):
            out = corpus.download_from_github("owner/rfp-agent-corpus", "tok", self.dest)
        self.assertTrue(corpus.has_corpus(out))
        urls = [r.full_url for r in self.requests]
        self.assertEqual(
            urls,
            [f"https://api.github.com/repos/owner/rfp-agent-corpus/contents/{s}.jsonl.gz" for s in corpus.CORPUS_STEMS],
        )
        first = self.requests[0]
        self.assertEqual(first.get_header("Authorization"), "Bearer tok")
        self.assertEqual(first.get_header("Accept"), "application/vnd.github.raw+json")
        self.assertEqual((out / "blocks_advanced_v1.jsonl.gz").read_bytes(), b"data:blocks_advanced_v1.jsonl.gz")
        self.assertFalse(list(out.glob("*.part")))

    def test_skips_files_already_downloaded(self):
        self.dest.mkdir(parents=True)
        (self.dest / "documents_advanced_v1.jsonl.gz").write_bytes(b"old")
        with mock.patch.object(corpus.urllib.request, "urlopen", self._fake_urlopen):
            corpus.download_from_github("owner/repo", None, self.dest)
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(self.requests[0].get_header("Authorization"))
        self.assertEqual((self.dest / "documents_advanced_v1.jsonl.gz").read_bytes(), b"old")

    def test_failed_download_leaves_no_final_file(self):
        def broken(request, timeout):
            raise OSError("network down")

        with mock.patch.object(corpus.urllib.request, "urlopen", broken), self.assertRaises(OSError):
            corpus.download_from_github("owner/repo", "tok", self.dest)
        self.assertFalse(corpus.has_corpus(self.dest))
        self.assertFalse((self.dest / "documents_advanced_v1.jsonl.gz").exists())


class HasCorpusTest(unittest.TestCase):
    def test_needs_all_three_stems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "documents_advanced_v1.jsonl").write_text("", encoding="utf-8")
            (root / "chunks_advanced_v2.jsonl.gz").write_bytes(b"")
            self.assertFalse(corpus.has_corpus(root))
            (root / "blocks_advanced_v1.jsonl.gz").write_bytes(b"")
            self.assertTrue(corpus.has_corpus(root))


if __name__ == "__main__":
    unittest.main()
