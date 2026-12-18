"""OpenAI Responses API 함수 호출 루프.

프레임워크 없이 직접 구현한다. 한 턴의 흐름:
1. 모델에 질문 + 도구 스키마를 보낸다.
2. 응답에 function_call이 있으면 도구를 실행하고 결과(function_call_output)를 붙여 다시 보낸다.
3. function_call 없이 답만 오면 끝. max_steps를 넘으면 도구를 끄고(tool_choice="none") 답을 받는다.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from src.agent.store import DOC_ID_PATTERN
from src.agent.tools import TOOL_SPECS, RfpTools

SYSTEM_PROMPT = """너는 공공 입찰 제안요청서(RFP)를 분석해 주는 도우미다.
코퍼스는 나라장터에 공고된 IT 사업 제안요청서들이고, 문서 ID는 입찰공고번호(R26BK로 시작)다.

규칙:
- 답은 반드시 도구로 읽은 원문에 근거한다. 원문에서 찾지 못한 내용은 추측하지 말고 "문서에서 찾지 못했다"고 말한다.
- 어느 문서인지 모르면 search_rfp로 먼저 찾는다. '모두', '몇 건'처럼 코퍼스 전체를 훑는 질문은 list_rfps로 전체 공고 목록부터 본다. 예산·일정·배점·인력처럼 표에 있을 법한 정보는 get_table, 특정 장의 내용 전체가 필요하면 get_section을 쓴다.
- 질문에 나온 사업(사업명·주제)이 찾은 문서와 실제로 같은 사업인지 공고명과 내용으로 확인한다. 기관은 맞아도 그 사업이 코퍼스에 없으면 "그런 사업은 코퍼스에 없다"고 먼저 말하고, 비슷한 다른 사업은 별개 사업이라고 밝힌 뒤 참고로만 알려준다. 다른 사업의 값을 질문한 사업의 값으로 답하지 않는다.
- 여러 사업을 비교하는 질문은 사업마다 따로 근거를 찾고, 사업별 값을 먼저 정리한 다음 그 값에서 비교 결론(어느 쪽이 더 크거나 긴지, 같은지)을 내고, 같은 점과 다른 점을 구분해서 쓴다. 단위가 다르면(개월과 일처럼) 환산해서 비교하고, 결론이 정리한 값과 맞는지 확인한다.
- 금액·날짜·숫자는 원문 그대로 옮긴다.
- 답 끝에 근거를 "출처:" 아래에 한 줄씩 [입찰공고번호 | 섹션] 형식으로 적는다.
- 한국어로 간결하게 답한다."""

DEFAULT_MODEL = "gpt-6-luna"  # gpt-5-mini는 2026-12-11 종료. 골든셋에서 luna가 terra보다 싸고 정확도도 같거나 높았음

RAG_PROMPT = """너는 공공 입찰 제안요청서(RFP)를 분석해 주는 도우미다.
아래 '검색 결과'에 있는 원문만 근거로 답한다. 문서 ID는 입찰공고번호(R26BK로 시작)다.

규칙:
- 검색 결과에서 찾지 못한 내용은 추측하지 말고 "문서에서 찾지 못했다"고 말한다.
- 금액·날짜·숫자는 원문 그대로 옮긴다.
- 답 끝에 근거를 "출처:" 아래에 한 줄씩 [입찰공고번호 | 섹션] 형식으로 적는다.
- 한국어로 간결하게 답한다."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    seconds: float

    @property
    def ok(self) -> bool:
        return "error" not in self.result


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model_calls: int = 0
    stopped: str = "answer"  # answer | max_steps
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def tools_used(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    @property
    def cited_doc_ids(self) -> list[str]:
        return list(dict.fromkeys(DOC_ID_PATTERN.findall(self.answer)))

    @property
    def retrieved_doc_ids(self) -> list[str]:
        """도구 결과에 한 번이라도 나온 문서 ID (검색 재현율 계산용)."""
        found: dict[str, None] = {}
        for call in self.tool_calls:
            for doc_id in DOC_ID_PATTERN.findall(json.dumps(call.result, ensure_ascii=False)):
                found[doc_id] = None
        return list(found)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "stopped": self.stopped,
            "model_calls": self.model_calls,
            "tools_used": self.tools_used,
            "cited_doc_ids": self.cited_doc_ids,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "seconds": round(self.seconds, 2),
            "tool_calls": [
                {"name": c.name, "arguments": c.arguments, "ok": c.ok, "seconds": round(c.seconds, 3)}
                for c in self.tool_calls
            ],
        }


def _get(item: Any, key: str, default: Any = None) -> Any:
    """SDK 객체와 dict를 모두 받는다 (테스트에서는 dict를 쓴다)."""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _output_text(response: Any) -> str:
    text = _get(response, "output_text")
    if text:
        return str(text)
    parts = []
    for item in _get(response, "output", []) or []:
        if _get(item, "type") == "message":
            for content in _get(item, "content", []) or []:
                if _get(content, "type") == "output_text":
                    parts.append(str(_get(content, "text", "")))
    return "".join(parts)


def make_client() -> Any:
    """환경변수 OPENAI_API_KEY로 클라이언트를 만든다 (.env는 호출하는 쪽에서 읽는다)."""
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 없습니다. .env.example을 복사해 .env에 키를 넣으세요.")
    return OpenAI()


def run_agent(
    question: str,
    tools: RfpTools,
    client: Any,
    model: str | None = None,
    max_steps: int | None = None,
    instructions: str = SYSTEM_PROMPT,
) -> AgentResult:
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    max_steps = max_steps or int(os.environ.get("AGENT_MAX_STEPS", "8"))
    started = time.perf_counter()
    result = AgentResult(question=question, answer="")
    history: list[Any] = [{"role": "user", "content": question}]

    for step in range(max_steps + 1):
        force_answer = step == max_steps
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=history,
            tools=TOOL_SPECS,
            tool_choice="none" if force_answer else "auto",
        )
        result.model_calls += 1
        usage = _get(response, "usage")
        if usage is not None:
            result.input_tokens += int(_get(usage, "input_tokens", 0) or 0)
            result.output_tokens += int(_get(usage, "output_tokens", 0) or 0)

        output = list(_get(response, "output", []) or [])
        calls = [item for item in output if _get(item, "type") == "function_call"]
        if not calls:
            result.answer = _output_text(response).strip()
            result.stopped = "max_steps" if force_answer else "answer"
            break

        # 추론 항목과 function_call을 그대로 돌려줘야 다음 호출이 이어진다.
        history.extend(output)
        for call in calls:
            name = str(_get(call, "name"))
            raw_args = _get(call, "arguments") or "{}"
            tic = time.perf_counter()
            tool_result = tools.dispatch(name, raw_args)
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
            result.tool_calls.append(ToolCall(name, parsed_args, tool_result, time.perf_counter() - tic))
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": _get(call, "call_id"),
                    "output": json.dumps(tool_result, ensure_ascii=False),
                }
            )

    result.seconds = time.perf_counter() - started
    return result


def run_rag(
    question: str,
    tools: RfpTools,
    client: Any,
    model: str | None = None,
    top_k: int = 5,
    instructions: str = RAG_PROMPT,
) -> AgentResult:
    """비교 기준선: 질문으로 한 번 검색해 상위 k개 청크 전문을 넣고 도구 없이 답한다 (입찰메이트 방식).

    검색은 에이전트와 같은 문서 이름 인식 BM25를 쓴다. 차이는 '여러 번, 골라서 읽느냐' 하나다.
    """
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    started = time.perf_counter()
    result = AgentResult(question=question, answer="")
    tic = time.perf_counter()
    hits = tools.store.search(question, top_k=top_k)
    blocks = []
    for n, hit in enumerate(hits, start=1):
        header = f"[{n}] {hit.doc.doc_id} | {hit.doc.demand_org} | {hit.doc.title} | {hit.section}"
        blocks.append(f"{header}\n{hit.chunk.text}")
    search_result = {"results": [{"doc_id": h.doc.doc_id, "section": h.section, "chunk_id": h.chunk.chunk_id} for h in hits]}
    result.tool_calls.append(
        ToolCall("search_rfp", {"query": question, "top_k": top_k}, search_result, time.perf_counter() - tic)
    )
    context = "\n\n".join(blocks) if blocks else "(검색 결과 없음)"
    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=[{"role": "user", "content": f"질문: {question}\n\n검색 결과:\n{context}"}],
    )
    result.model_calls = 1
    usage = _get(response, "usage")
    if usage is not None:
        result.input_tokens = int(_get(usage, "input_tokens", 0) or 0)
        result.output_tokens = int(_get(usage, "output_tokens", 0) or 0)
    result.answer = _output_text(response).strip()
    result.seconds = time.perf_counter() - started
    return result
