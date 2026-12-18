"""MCP 서버를 프로세스 안에서 띄워 실제 MCP 클라이언트로 도구를 불러 본다 (mcp 패키지 필요)."""

from __future__ import annotations

import asyncio
import json
import unittest

try:
    from mcp import Client

    HAS_MCP = True
except ImportError:  # 선택 의존성 [mcp]가 없으면 건너뜀
    HAS_MCP = False

from _agent_fixtures import DOC_A, make_store

from src.agent.tools import TOOL_SPECS, RfpTools


def _payload(result) -> dict:
    """도구 결과에서 dict를 꺼낸다 (structured content가 있으면 그것, 없으면 첫 텍스트 JSON)."""
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if structured:
        return structured.get("result", structured) if isinstance(structured, dict) else structured
    for block in result.content:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise AssertionError("도구 결과가 비었습니다")


@unittest.skipUnless(HAS_MCP, "mcp 패키지가 없습니다 (uv sync --extra mcp)")
class McpServerTest(unittest.TestCase):
    def setUp(self):
        from src.mcp_server import build_server

        self.server = build_server(RfpTools(make_store()))

    def _run(self, coro):
        return asyncio.run(coro)

    def test_lists_same_tools_as_agent(self):
        async def go():
            async with Client(self.server) as client:
                return await client.list_tools()

        result = self._run(go())
        self.assertEqual(sorted(t.name for t in result.tools), sorted(s["name"] for s in TOOL_SPECS))
        descriptions = {t.name: t.description for t in result.tools}
        self.assertIn("get_section", descriptions["search_rfp"])  # TOOL_SPECS 설명을 그대로 씀

    def test_call_search_and_list(self):
        async def go():
            async with Client(self.server) as client:
                search = await client.call_tool("search_rfp", {"query": "상병수당 사업예산", "top_k": 2})
                listing = await client.call_tool("list_rfps", {"keyword": "한국은행"})
                section = await client.call_tool("get_section", {"doc_id": "없는 문서"})
                return search, listing, section

        search, listing, section = self._run(go())
        self.assertEqual(_payload(search)["results"][0]["doc_id"], DOC_A)
        self.assertEqual(_payload(listing)["count"], 1)
        self.assertIn("error", _payload(section))  # 예외가 아니라 오류 dict로 돌려줌


if __name__ == "__main__":
    unittest.main()
