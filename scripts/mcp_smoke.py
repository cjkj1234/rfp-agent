"""MCP 서버를 stdio 하위 프로세스로 띄우고, 실제 MCP 호스트처럼 도구 목록을 받고 도구를 불러 본다.

    python scripts/mcp_smoke.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    server = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"], env=env, cwd=str(ROOT))
    async with Client(server) as client:
        tools = await client.list_tools()
        print("도구:", [tool.name for tool in tools.tools])
        for name, args in [
            ("list_rfps", {"keyword": "ISP"}),
            ("search_rfp", {"query": "LLM 기반 장애 대응 챗봇", "top_k": 2}),
        ]:
            result = await client.call_tool(name, args)
            text = next(block.text for block in result.content if getattr(block, "type", None) == "text")
            data = json.loads(text)
            print(f"\n## {name}({json.dumps(args, ensure_ascii=False)})")
            if name == "list_rfps":
                print(data["count"], "건:", [r["demand_org"] for r in data["rfps"]])
            else:
                for hit in data["results"]:
                    print("-", hit["doc_id"], hit["demand_org"], "|", hit["section"])


if __name__ == "__main__":
    asyncio.run(main())
