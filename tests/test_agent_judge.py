from __future__ import annotations

import json
import unittest

from src.agent.judge import (
    JUDGE_SCHEMA,
    build_judge_input,
    judge_answer,
    judge_with_votes,
    majority,
    parse_judgement,
)


class FakeResponses:
    def __init__(self, text: str):
        self.text = text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return {"output_text": self.text, "usage": {"input_tokens": 120, "output_tokens": 15}}


class FakeClient:
    def __init__(self, text: str):
        self.responses = FakeResponses(text)


ITEM = {"id": "q1", "category": "single_fact", "question": "사업기간은?", "reference_answer": "계약일로부터 240일 이내"}


class ParseJudgementTest(unittest.TestCase):
    def test_valid(self):
        result = parse_judgement('{"verdict": "partial", "reason": "일부만 맞음"}')
        self.assertEqual(result["verdict"], "partial")
        self.assertEqual(result["score"], 0.5)

    def test_broken_json_is_incorrect(self):
        result = parse_judgement("not json")
        self.assertEqual(result["verdict"], "incorrect")
        self.assertIn("파싱 실패", result["reason"])

    def test_unknown_verdict_is_incorrect(self):
        self.assertEqual(parse_judgement('{"verdict": "maybe", "reason": ""}')["score"], 0.0)


class JudgeAnswerTest(unittest.TestCase):
    def test_calls_structured_output_and_counts_tokens(self):
        client = FakeClient('{"verdict": "correct", "reason": "기간이 일치함"}')
        result = judge_answer(client, "judge-model", ITEM, "계약일로부터 240일 이내입니다.")
        self.assertEqual(result["verdict"], "correct")
        self.assertEqual(result["judge_input_tokens"], 120)
        call = client.responses.calls[0]
        self.assertEqual(call["model"], "judge-model")
        self.assertEqual(call["text"]["format"], JUDGE_SCHEMA)
        payload = json.loads(call["input"])
        self.assertEqual(payload["reference"], ITEM["reference_answer"])

    def test_empty_answer_is_marked(self):
        self.assertIn("빈 답변", build_judge_input(ITEM, ""))

    def test_schema_is_strict(self):
        schema = JUDGE_SCHEMA["schema"]
        self.assertTrue(JUDGE_SCHEMA["strict"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertFalse(schema["additionalProperties"])


class MajorityTest(unittest.TestCase):
    def _r(self, verdict, score):
        return {"verdict": verdict, "score": score, "reason": verdict, "judge_input_tokens": 10}

    def test_median_of_three(self):
        result = majority([self._r("correct", 1.0), self._r("partial", 0.5), self._r("correct", 1.0)])
        self.assertEqual(result["verdict"], "correct")
        self.assertFalse(result["unanimous"])
        self.assertEqual(result["votes"], ["correct", "partial", "correct"])
        self.assertEqual(result["judge_input_tokens"], 30)

    def test_even_votes_take_lower_median(self):
        result = majority([self._r("correct", 1.0), self._r("incorrect", 0.0)])
        self.assertEqual(result["verdict"], "incorrect")

    def test_votes_call_model_n_times(self):
        client = FakeClient('{"verdict": "correct", "reason": "일치"}')
        result = judge_with_votes(client, "m", ITEM, "240일", votes=3)
        self.assertEqual(len(client.responses.calls), 3)
        self.assertTrue(result["unanimous"])


if __name__ == "__main__":
    unittest.main()
