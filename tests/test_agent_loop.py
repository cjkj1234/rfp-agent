"""가짜 OpenAI 클라이언트로 함수 호출 루프를 검증한다 (API 키 불필요)."""

from __future__ import annotations

import json
import unittest

from _agent_fixtures import DOC_A, make_store

from src.agent.agent import run_agent, run_rag
from src.agent.tools import RfpTools


def _call(call_id: str, name: str, **arguments):
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


def _message(text: str):
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


class FakeResponses:
    """미리 정한 응답을 순서대로 돌려주고, 받은 요청을 기록한다."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append({**kwargs, "input": list(kwargs["input"])})
        if kwargs.get("tool_choice") == "none":
            output = [_message("도구 없이 정리한 답입니다.")]
        else:
            output = self.script.pop(0)
        return {"output": output, "usage": {"input_tokens": 100, "output_tokens": 20}}


class FakeClient:
    def __init__(self, script):
        self.responses = FakeResponses(script)


class RagBaselineTest(unittest.TestCase):
    def test_single_search_then_answer_without_tools(self):
        client = FakeClient([[_message(f"사업예산은 4,203,148,000원입니다.\n출처:\n[{DOC_A} | 사업 예산]")]])
        result = run_rag("상병수당 사업 예산", RfpTools(make_store()), client, model="m", top_k=3)
        request = client.responses.requests[0]
        self.assertNotIn("tools", request)  # 도구 없이 한 번만 호출
        self.assertEqual(result.model_calls, 1)
        self.assertIn("4,203,148,000원", request["input"][0]["content"])  # 청크 전문이 들어감
        self.assertEqual(result.tools_used, ["search_rfp"])
        self.assertIn(DOC_A, result.retrieved_doc_ids)
        self.assertEqual(result.cited_doc_ids, [DOC_A])
        self.assertEqual(result.input_tokens, 100)


class AgentLoopTest(unittest.TestCase):
    def setUp(self):
        self.tools = RfpTools(make_store())

    def test_multi_step_tool_use(self):
        client = FakeClient(
            [
                [{"type": "reasoning", "id": "rs_1"}, _call("c1", "search_rfp", query="상병수당 예산", doc_id=None, top_k=3)],
                [_call("c2", "get_table", doc_id=DOC_A, table_id=None, query="사업예산")],
                [_message(f"사업예산은 4,203,148,000원입니다.\n출처:\n[{DOC_A} | Ⅰ. 사업 개요 > 3. 사업 예산]")],
            ]
        )
        result = run_agent("상병수당 사업 예산은?", self.tools, client, model="fake", max_steps=5)

        self.assertEqual(result.tools_used, ["search_rfp", "get_table"])
        self.assertEqual(result.cited_doc_ids, [DOC_A])
        self.assertIn(DOC_A, result.retrieved_doc_ids)
        self.assertEqual(result.stopped, "answer")
        self.assertEqual(result.model_calls, 3)
        self.assertEqual((result.input_tokens, result.output_tokens), (300, 60))
        self.assertTrue(all(call.ok for call in result.tool_calls))

        # 두 번째 요청에는 추론 항목, function_call, 그 결과가 순서대로 들어가야 한다.
        second_input = client.responses.requests[1]["input"]
        self.assertEqual([_type(x) for x in second_input], ["user", "reasoning", "function_call", "function_call_output"])
        self.assertEqual(second_input[-1]["call_id"], "c1")
        table_output = json.loads(client.responses.requests[2]["input"][-1]["output"])
        self.assertEqual(table_output["table_id"], "tA1")

    def test_parallel_calls_in_one_turn(self):
        client = FakeClient(
            [
                [
                    _call("p1", "get_section", doc_id=DOC_A, section="추진 배경"),
                    _call("p2", "get_section", doc_id=DOC_A, section="사업 범위"),
                ],
                [_message("정리했습니다.")],
            ]
        )
        result = run_agent("배경과 범위는?", self.tools, client, model="fake")
        outputs = [x for x in client.responses.requests[1]["input"] if _type(x) == "function_call_output"]
        self.assertEqual([o["call_id"] for o in outputs], ["p1", "p2"])
        self.assertEqual(len(result.tool_calls), 2)

    def test_tool_error_is_returned_to_model(self):
        client = FakeClient([[_call("e1", "get_section", doc_id="없는 기관", section="개요")], [_message("찾지 못했습니다.")]])
        result = run_agent("없는 기관 개요", self.tools, client, model="fake")
        self.assertFalse(result.tool_calls[0].ok)
        sent = json.loads(client.responses.requests[1]["input"][-1]["output"])
        self.assertIn("error", sent)

    def test_max_steps_forces_final_answer(self):
        loop_forever = [[_call(f"s{i}", "search_rfp", query="사업", doc_id=None, top_k=1)] for i in range(10)]
        client = FakeClient(loop_forever)
        result = run_agent("끝없이 찾기", self.tools, client, model="fake", max_steps=2)
        self.assertEqual(result.stopped, "max_steps")
        self.assertEqual(len(result.tool_calls), 2)
        self.assertEqual(client.responses.requests[-1]["tool_choice"], "none")
        self.assertTrue(result.answer)


def _type(item):
    return item.get("type") or item.get("role")


if __name__ == "__main__":
    unittest.main()
