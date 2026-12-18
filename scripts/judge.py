"""evaluate.py --mode agent 결과(results.jsonl)를 LLM으로 사후 채점한다.

    python scripts/judge.py runs/20261218_172656_agent                 # 판정 모델 기본값 gpt-6.2-sol
    python scripts/judge.py runs/<dir> --judge-model gpt-6.1-terra

결과: <dir>/judged.jsonl (문항별 판정·이유), <dir>/judge_summary.json (전체·유형별 정확도)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.evaluate import load_golden, summarize
from src.agent.judge import judge_with_votes

JUDGE_METRICS = ["answer_score", "answer_correct", "judge_unanimous"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--golden", type=Path, default=ROOT / "data" / "eval" / "golden.jsonl")
    parser.add_argument("--judge-model", default="gpt-6.2-sol")
    parser.add_argument("--votes", type=int, default=3, help="문항당 채점 횟수 (중앙값 사용)")
    args = parser.parse_args()

    from dotenv import load_dotenv

    from src.agent.agent import make_client

    load_dotenv(ROOT / ".env")
    client = make_client()
    golden = {item["id"]: item for item in load_golden(args.golden)}
    rows = [json.loads(line) for line in (args.run_dir / "results.jsonl").open(encoding="utf-8") if line.strip()]

    judged = []
    for n, row in enumerate(rows, start=1):
        item = golden[row["id"]]
        result = judge_with_votes(client, args.judge_model, item, row["run"]["answer"], votes=args.votes)
        judged.append(
            {
                "id": row["id"],
                "category": row["category"],
                "answer_score": result["score"],
                "answer_correct": result["verdict"] == "correct",
                "judge_unanimous": result["unanimous"],
                **result,
                "question": item["question"],
                "reference_answer": item.get("reference_answer", ""),
                "answer": row["run"]["answer"],
            }
        )
        print(f"[{n}/{len(rows)}] {row['id']} {result['verdict']} {result['votes']}: {result['reason']}")

    with (args.run_dir / "judged.jsonl").open("w", encoding="utf-8") as file:
        for row in judged:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(judged, JUDGE_METRICS)
    summary["config"] = {
        "judge_model": args.judge_model,
        "votes": args.votes,
        "run_dir": str(args.run_dir),
        "n_items": len(judged),
    }
    summary["judge_tokens"] = {
        "input": sum(r.get("judge_input_tokens", 0) for r in judged),
        "output": sum(r.get("judge_output_tokens", 0) for r in judged),
    }
    (args.run_dir / "judge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
