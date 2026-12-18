"""FastAPI 엔드포인트를 가짜 OpenAI 클라이언트로 검증한다 (fastapi 필요, API 키 불필요)."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:  # 선택 의존성 [api]가 없으면 건너뜀
    HAS_FASTAPI = False

from _agent_fixtures import DOC_A, make_store

from src.agent.tools import RfpTools


class _FakeResponses:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            args = json.dumps({"query": "상병수당 사업예산", "doc_id": None, "top_k": 3}, ensure_ascii=False)
            output = [{"type": "function_call", "call_id": "c1", "name": "search_rfp", "arguments": args}]
        else:
            text = f"사업예산은 4,203,148,000원입니다.\n출처:\n[{DOC_A} | 사업 예산]"
            output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
        return {"output": output, "usage": {"input_tokens": 1000, "output_tokens": 100}}


class _FakeClient:
    def __init__(self):
        self.responses = _FakeResponses()


@unittest.skipUnless(HAS_FASTAPI, "fastapi가 없습니다 (uv sync --extra api)")
class ApiTest(unittest.TestCase):
    def make(self, **env):
        from src.api import create_app

        env = {"OPENAI_MODEL": "gpt-6-luna", "API_TOKEN": "", **env}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        return TestClient(create_app(RfpTools(make_store()), client_factory=_FakeClient))

    def test_health_and_rfps(self):
        client = self.make()
        health = client.get("/health").json()
        self.assertEqual((health["status"], health["docs"]), ("ok", 3))
        listing = client.get("/rfps", params={"keyword": "한국은행"}).json()
        self.assertEqual(listing["count"], 1)
        self.assertIn("source_url", listing["rfps"][0])

    def test_search_clips_text(self):
        client = self.make()
        with mock.patch("src.api.EXCERPT_CHARS", 10):
            body = client.post("/search", json={"query": "상병수당 사업예산", "top_k": 2}).json()
        self.assertEqual(body["results"][0]["doc_id"], DOC_A)
        self.assertLessEqual(len(body["results"][0]["snippet"]), 11)
        self.assertEqual(client.post("/search", json={"query": "x", "doc_id": "없는문서"}).status_code, 404)
        self.assertEqual(client.post("/search", json={"query": ""}).status_code, 422)

    def test_ask_returns_answer_steps_sources_and_cost(self):
        body = self.make().post("/ask", json={"question": "상병수당 사업 예산은?"}).json()
        self.assertIn("4,203,148,000원", body["answer"])
        self.assertEqual([s["tool"] for s in body["steps"]], ["search_rfp"])
        self.assertEqual(body["sources"][0]["doc_id"], DOC_A)
        self.assertEqual(body["usage"]["input_tokens"], 2000)
        self.assertAlmostEqual(body["usage"]["cost_usd"], (2000 * 0.10 + 200 * 0.50) / 1e6)

    def test_guards(self):
        client = self.make(ASK_DAILY_LIMIT="1", MAX_QUESTION_CHARS="10")
        self.assertEqual(client.post("/ask", json={"question": "가" * 11}).status_code, 422)
        self.assertEqual(client.post("/ask", json={"question": "예산은?"}).status_code, 200)
        self.assertEqual(client.post("/ask", json={"question": "예산은?"}).status_code, 429)

    def test_token(self):
        client = self.make(API_TOKEN="secret")
        self.assertEqual(client.post("/search", json={"query": "예산"}).status_code, 401)
        ok = client.post("/search", json={"query": "예산"}, headers={"X-API-Key": "secret"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(client.get("/health").status_code, 200)  # 상태 확인은 토큰 없이


if __name__ == "__main__":
    unittest.main()
