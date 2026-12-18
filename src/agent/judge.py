"""LLM 판정: 에이전트 답이 원문 기준 정답과 맞는지 채점한다.

- 에이전트를 다시 돌리지 않고, evaluate.py가 남긴 results.jsonl의 답을 사후에 채점한다.
- 판정 모델은 에이전트와 다른(더 큰) 모델을 쓴다. 같은 모델이 자기 답을 채점하는 편향을 줄이려는 것.
- 출력은 Structured Outputs(JSON 스키마)로 받아 파싱 실패가 없게 한다.
- 같은 답에도 판정이 바뀔 수 있어(실제로 q026이 한 번은 correct, 한 번은 partial) 여러 번 채점해 중앙값을 쓴다.

판정 기준
- correct: 정답의 핵심 사실(숫자, 기간, 항목, 허용 여부)이 모두 맞고 틀린 사실이 없음
- partial: 핵심 사실 일부만 맞거나, 맞는 내용에 틀린 사실이 섞임
- incorrect: 핵심 사실이 틀렸거나 빠졌음
- not_found 유형은 "문서에 없다/찾지 못했다"고 답해야 correct. 그럴듯한 값을 지어내면 incorrect.
"""

from __future__ import annotations

import json
from typing import Any

VERDICTS = ("correct", "partial", "incorrect")
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_INSTRUCTIONS = """너는 공공 제안요청서(RFP) 질의응답 평가자다.
질문, 원문 기준 정답(reference), 평가 대상 답변(answer)을 보고 답변을 채점한다.

규칙
- reference가 기준이다. 표현이 달라도 같은 사실이면 맞다 (예: '4,203,148,000원' = '약 42억 원').
- 핵심 사실(숫자, 기간, 항목명, 허용 여부, 기관)이 모두 맞고 틀린 사실이 없으면 correct.
- 핵심 사실 일부만 맞거나, 맞는 내용에 reference와 모순되는 사실이 섞이면 partial.
- 핵심 사실이 틀렸거나 빠졌으면 incorrect.
- reference에 없는 추가 정보는 reference와 모순되지 않으면 감점하지 않는다.
- category가 not_found이면, 답변이 '문서(코퍼스)에서 찾을 수 없다/명시돼 있지 않다'고 해야 correct.
  값을 지어내 단정하면 incorrect. 없다고 하면서 관련 내용을 덧붙이는 것은 괜찮다.
- reason은 한국어 한 문장으로 쓴다."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "name": "judgement",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
        "additionalProperties": False,
    },
}


def build_judge_input(item: dict[str, Any], answer: str) -> str:
    return json.dumps(
        {
            "category": item.get("category"),
            "question": item.get("question"),
            "reference": item.get("reference_answer", ""),
            "answer": answer or "(빈 답변)",
        },
        ensure_ascii=False,
        indent=1,
    )


def parse_judgement(text: str) -> dict[str, Any]:
    """판정 JSON을 읽는다. 형식이 깨지면 incorrect로 두고 이유에 남긴다."""
    try:
        data = json.loads(text)
        verdict = data.get("verdict")
        if verdict not in VERDICTS:
            raise ValueError(f"알 수 없는 판정: {verdict}")
        return {"verdict": verdict, "score": SCORES[verdict], "reason": str(data.get("reason", ""))}
    except (ValueError, TypeError, AttributeError) as error:
        return {"verdict": "incorrect", "score": 0.0, "reason": f"판정 파싱 실패: {error}"}


def majority(results: list[dict[str, Any]]) -> dict[str, Any]:
    """여러 번의 판정을 하나로. 점수의 중앙값에 해당하는 판정을 고른다 (3표면 다수결과 같음)."""
    if not results:
        raise ValueError("판정이 없습니다")
    ordered = sorted(results, key=lambda r: r["score"])
    chosen = dict(ordered[(len(ordered) - 1) // 2])  # 짝수면 낮은 쪽 중앙값 (보수적으로)
    chosen["votes"] = [r["verdict"] for r in results]
    chosen["unanimous"] = len(set(chosen["votes"])) == 1
    chosen["judge_input_tokens"] = sum(r.get("judge_input_tokens", 0) for r in results)
    chosen["judge_output_tokens"] = sum(r.get("judge_output_tokens", 0) for r in results)
    return chosen


def judge_with_votes(client: Any, model: str, item: dict[str, Any], answer: str, votes: int = 3) -> dict[str, Any]:
    return majority([judge_answer(client, model, item, answer) for _ in range(max(1, votes))])


def judge_answer(client: Any, model: str, item: dict[str, Any], answer: str) -> dict[str, Any]:
    response = client.responses.create(
        model=model,
        instructions=JUDGE_INSTRUCTIONS,
        input=build_judge_input(item, answer),
        text={"format": JUDGE_SCHEMA},
    )
    text = getattr(response, "output_text", None)
    if text is None and isinstance(response, dict):
        text = response.get("output_text", "")
    result = parse_judgement(text or "")
    usage = getattr(response, "usage", None) or (response.get("usage") if isinstance(response, dict) else None)
    if usage is not None:
        get = usage.get if isinstance(usage, dict) else lambda key, default=0: getattr(usage, key, default)
        result["judge_input_tokens"] = int(get("input_tokens", 0) or 0)
        result["judge_output_tokens"] = int(get("output_tokens", 0) or 0)
    return result
