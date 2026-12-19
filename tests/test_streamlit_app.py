"""Streamlit 데모를 가짜 코퍼스와 가짜 OpenAI 클라이언트로 띄워 본다 (streamlit 필요, API 키 불필요)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
except ImportError:  # 선택 의존성 [demo]가 없으면 건너뜀
    HAS_STREAMLIT = False

from _agent_fixtures import BLOCKS, CHUNKS, DOC_A, DOCUMENTS

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def _write_corpus(out: Path) -> None:
    for name, rows in (
        ("documents_advanced_v1.jsonl", DOCUMENTS),
        ("blocks_advanced_v1.jsonl", BLOCKS),
        ("chunks_advanced_v2.jsonl", CHUNKS),
    ):
        with (out / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


class _FakeResponses:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls % 2 == 1:
            args = json.dumps({"query": "상병수당 사업예산", "doc_id": None, "top_k": 3}, ensure_ascii=False)
            output = [{"type": "function_call", "call_id": f"c{self.calls}", "name": "search_rfp", "arguments": args}]
        else:
            text = f"사업예산은 4,203,148,000원입니다.\n출처:\n[{DOC_A} | 사업 예산]"
            output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
        return {"output": output, "usage": {"input_tokens": 1000, "output_tokens": 100}}


class _FakeClient:
    def __init__(self):
        self.responses = _FakeResponses()


@unittest.skipUnless(HAS_STREAMLIT, "streamlit이 없습니다 (uv sync --extra demo)")
class StreamlitAppTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        _write_corpus(Path(tmp.name))
        env = mock.patch.dict(
            os.environ,
            {"RFP_PROCESSED_DIR": tmp.name, "OPENAI_MODEL": "gpt-6-luna", "DEMO_SESSION_LIMIT": "1"},
        )
        env.start()
        self.addCleanup(env.stop)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        client = mock.patch("src.agent.agent.make_client", _FakeClient)
        client.start()
        self.addCleanup(client.stop)

    def _app(self) -> AppTest:
        at = AppTest.from_file(str(APP), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_page_renders_with_corpus_list(self):
        at = self._app()
        self.assertEqual(at.title[0].value, "RFP 분석 에이전트")
        sidebar_text = " ".join(m.value for m in at.sidebar.markdown)
        self.assertIn("한국은행", sidebar_text)

    def test_question_shows_answer_steps_and_limit(self):
        at = self._app()
        at.chat_input[0].set_value("상병수당 사업 예산은?").run()
        self.assertFalse(at.exception, at.exception)
        page = " ".join(m.value for m in at.markdown)
        self.assertIn("4,203,148,000원", page)
        self.assertIn("search_rfp", page)  # 도구 호출 과정 표시
        sidebar_caption = " ".join(c.value for c in at.sidebar.caption)
        self.assertIn("남은 질문 0개", sidebar_caption)  # 같은 실행에서 바로 줄어듦
        at.chat_input[0].set_value("한 번 더").run()  # 접속당 1문항 제한
        self.assertTrue(any("다 썼어요" in w.value for w in at.warning))


class AnswerHtmlTest(unittest.TestCase):
    def test_bold_before_korean_and_html_escaped(self):
        sys.path.insert(0, str(ROOT / "app"))
        from render import answer_html

        out = answer_html("**「석유정보 플랫폼」**이 있고 <script>x</script>")
        self.assertIn("<strong>「석유정보 플랫폼」</strong>이", out)
        self.assertIn("&lt;script&gt;", out)
        self.assertNotIn("<script>", out)

if __name__ == "__main__":
    unittest.main()
