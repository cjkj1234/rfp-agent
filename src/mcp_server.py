"""rfp-agent 도구 4종을 MCP 서버로 노출한다.

에이전트 루프(src/agent/agent.py)는 OpenAI 함수 호출로 도구를 부르지만, 같은 도구를 MCP로도 열어 두면
Claude Desktop, Cursor 같은 MCP 호스트가 이 코퍼스를 그대로 검색할 수 있다. 도구 설명은 TOOL_SPECS를
그대로 써서 두 경로의 설명이 어긋나지 않게 한다.

    python -m src.mcp_server                       # stdio (MCP 호스트가 실행)
    python -m src.mcp_server --http --port 8765    # Streamable HTTP (http://127.0.0.1:8765/mcp)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from src.agent.store import RfpStore
from src.agent.tools import TOOL_SPECS, RfpTools

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTIONS = {spec["name"]: spec["description"] for spec in TOOL_SPECS}

INSTRUCTIONS = (
    "나라장터에 공고된 IT 사업 제안요청서(RFP) 41건을 검색하는 서버다. 문서 ID는 입찰공고번호(R26BK…)다. "
    "어느 문서인지 모르면 search_rfp, 코퍼스 전체 목록은 list_rfps, 표는 get_table, 섹션 본문은 get_section을 쓴다. "
    "답할 때는 결과의 doc_id와 section을 출처로 적는다."
)


def build_server(tools: RfpTools | None = None, processed_dir: Path | None = None) -> MCPServer:
    """tools를 주면 그걸 쓰고(테스트), 없으면 전처리 산출물에서 코퍼스를 읽는다."""
    if tools is None:
        data_dir = processed_dir or Path(os.environ.get("RFP_PROCESSED_DIR", ROOT / "data" / "processed"))
        tools = RfpTools(RfpStore.from_processed(data_dir))
    mcp = MCPServer("rfp-agent", instructions=INSTRUCTIONS)

    @mcp.tool(description=DESCRIPTIONS["search_rfp"])
    def search_rfp(query: str, doc_id: str | None = None, top_k: int | None = None) -> dict[str, Any]:
        return tools.search_rfp(query, doc_id=doc_id, top_k=top_k)

    @mcp.tool(description=DESCRIPTIONS["get_section"])
    def get_section(doc_id: str, section: str | None = None) -> dict[str, Any]:
        return tools.get_section(doc_id, section)

    @mcp.tool(description=DESCRIPTIONS["get_table"])
    def get_table(doc_id: str, table_id: str | None = None, query: str | None = None) -> dict[str, Any]:
        return tools.get_table(doc_id, table_id, query)

    @mcp.tool(description=DESCRIPTIONS["list_rfps"])
    def list_rfps(keyword: str | None = None) -> dict[str, Any]:
        return tools.list_rfps(keyword)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="rfp-agent MCP 서버")
    parser.add_argument("--http", action="store_true", help="stdio 대신 Streamable HTTP로 실행")
    parser.add_argument("--host", default="127.0.0.1", help="Docker 안에서는 0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--processed", type=Path, default=None)
    args = parser.parse_args()
    server = build_server(processed_dir=args.processed)
    if args.http:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
