"""rfp-agent HTTP API (FastAPI).

    uvicorn src.api:app --port 8000

엔드포인트
- GET  /health          코퍼스 문서·청크 수, 기본 모델
- GET  /rfps?keyword=   공고 목록 (list_rfps)
- POST /search          BM25 검색. 본문은 EXCERPT_CHARS자까지만 돌려준다
- POST /ask             에이전트 실행. 답, 도구 호출 과정, 출처 문서, 토큰·비용

원본 RFP는 공개하지 않는다는 원칙(DATA.md)에 따라, 응답에는 원문 전체가 아니라 출처를 밝힌 짧은 발췌만 담는다.
도구가 읽은 전체 원문은 모델에게만 전달된다.

공개 배포를 생각한 안전장치 (환경 변수)
- API_TOKEN       값이 있으면 /search, /ask 요청에 `X-API-Key` 헤더가 같아야 한다
- ASK_DAILY_LIMIT 하루 /ask 호출 상한 (기본 200). 넘으면 429
- MAX_QUESTION_CHARS 질문 길이 상한 (기본 500)
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.agent.agent import DEFAULT_MODEL, make_client, run_agent
from src.agent.pricing import cost_usd
from src.agent.store import RfpStore
from src.agent.tools import MAX_TOP_K, RfpTools

ROOT = Path(__file__).resolve().parents[1]
EXCERPT_CHARS = int(os.environ.get("EXCERPT_CHARS", "300"))


def clip(text: str | None, limit: int | None = None) -> str:
    limit = limit or EXCERPT_CHARS
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


class DailyLimiter:
    """프로세스 안에서 하루 호출 수를 센다 (단일 인스턴스 데모용)."""

    def __init__(self, limit: int):
        self.limit = limit
        self.day = date.today()
        self.count = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            today = date.today()
            if today != self.day:
                self.day, self.count = today, 0
            if self.count >= self.limit:
                return False
            self.count += 1
            return True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    doc_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


def _data_dir(processed_dir: Path | None) -> Path:
    return processed_dir or Path(os.environ.get("RFP_PROCESSED_DIR", ROOT / "data" / "processed"))


def get_tools(request: Request) -> RfpTools:
    state = request.app.state
    if state.tools is None:  # lifespan 없이 쓰는 경우
        state.tools = RfpTools(RfpStore.from_processed(_data_dir(state.processed_dir)))
    return state.tools


def check_token(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    token = request.app.state.api_token
    if token and x_api_key != token:
        raise HTTPException(status_code=401, detail="X-API-Key가 맞지 않습니다")


ToolsDep = Annotated[RfpTools, Depends(get_tools)]


def create_app(
    tools: RfpTools | None = None,
    client_factory: Callable[[], Any] = make_client,
    processed_dir: Path | None = None,
) -> FastAPI:
    """tools·client_factory를 넘기면 그걸 쓴다 (테스트에서 가짜 클라이언트 주입)."""
    clients: dict[str, Any] = {}
    limiter = DailyLimiter(int(os.environ.get("ASK_DAILY_LIMIT", "200")))
    max_question = int(os.environ.get("MAX_QUESTION_CHARS", "500"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.tools is None:
            app.state.tools = RfpTools(RfpStore.from_processed(_data_dir(processed_dir)))
        yield

    app = FastAPI(title="rfp-agent", version="0.2.0", lifespan=lifespan)
    app.state.tools = tools
    app.state.processed_dir = processed_dir
    app.state.api_token = os.environ.get("API_TOKEN") or None

    def doc_info(store: RfpStore, doc_id: str) -> dict[str, str]:
        doc = store.docs.get(doc_id)
        if doc is None:
            return {"doc_id": doc_id}
        return {**doc.brief(), "notice_date": doc.notice_date, "source_url": doc.source_url}

    @app.get("/health")
    def health(tools: ToolsDep) -> dict[str, Any]:
        store = tools.store
        return {
            "status": "ok",
            "docs": len(store.docs),
            "chunks": len(store.chunks),
            # kiwi가 아니면 청킹 때와 다른 토크나이저라 검색 품질이 평가 때와 다르다
            "tokenizer": "kiwi" if store.use_chunk_tokens else "simple",
            "model": os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
            "ask_remaining_today": max(0, limiter.limit - limiter.count),
        }

    @app.get("/rfps")
    def rfps(tools: ToolsDep, keyword: Annotated[str | None, Query(max_length=50)] = None):
        result = tools.list_rfps(keyword)
        result["rfps"] = [doc_info(tools.store, r["doc_id"]) for r in result["rfps"]]
        return result

    @app.post("/search", dependencies=[Depends(check_token)])
    def search(body: SearchRequest, tools: ToolsDep) -> dict[str, Any]:
        result = tools.search_rfp(body.query, doc_id=body.doc_id, top_k=body.top_k)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        for hit in result.get("results", []):
            hit["snippet"] = clip(hit.get("snippet"))
        return result

    @app.post("/ask", dependencies=[Depends(check_token)])
    def ask(body: AskRequest, tools: ToolsDep) -> dict[str, Any]:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="질문이 비었습니다")
        if len(question) > max_question:
            raise HTTPException(status_code=422, detail=f"질문은 {max_question}자 이하로 써 주세요")
        if not limiter.take():
            raise HTTPException(status_code=429, detail="오늘 질문 한도를 다 썼습니다. 내일 다시 시도해 주세요")
        if "openai" not in clients:
            clients["openai"] = client_factory()
        model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        result = run_agent(question, tools, clients["openai"], model=model)
        return {
            "question": question,
            "answer": result.answer,
            "stopped": result.stopped,
            "sources": [doc_info(tools.store, d) for d in result.cited_doc_ids],
            "steps": [
                {"tool": c.name, "arguments": c.arguments, "ok": c.ok, "seconds": round(c.seconds, 3)}
                for c in result.tool_calls
            ],
            "usage": {
                "model": model,
                "model_calls": result.model_calls,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": cost_usd(model, result.input_tokens, result.output_tokens),
                "seconds": round(result.seconds, 2),
            },
        }

    return app


def _default_app() -> FastAPI:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return create_app()


app = _default_app()
