"""질문 하나를 에이전트에 물어보고 답과 도구 호출 과정을 출력한다.

    python scripts/ask.py "국민건강보험공단 상병수당 사업의 예산과 사업기간은?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.agent.agent import make_client, run_agent
from src.agent.store import RfpStore
from src.agent.tools import RfpTools


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    tools = RfpTools(RfpStore.from_processed(args.processed))
    result = run_agent(args.question, tools, make_client(), model=args.model, max_steps=args.max_steps)

    for n, call in enumerate(result.tool_calls, start=1):
        status = "ok" if call.ok else f"error: {call.result.get('error')}"
        print(f"  {n}. {call.name}({json.dumps(call.arguments, ensure_ascii=False)}) -> {status}")
    print()
    print(result.answer)
    print()
    print(
        f"[모델 호출 {result.model_calls}회, 토큰 {result.input_tokens}+{result.output_tokens}, "
        f"{result.seconds:.1f}초, 종료={result.stopped}]"
    )


if __name__ == "__main__":
    main()
