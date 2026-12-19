"""rfp-agent 데모 (Streamlit).

    streamlit run app/streamlit_app.py

- 나라장터 공개 제안요청서 41건을 도구 호출 에이전트가 읽고 답한다.
- 화면에는 답, 도구 호출 과정, 출처 문서(나라장터 링크)만 보인다. 원문 전체는 보여 주지 않는다 (DATA.md).
- 설정 (환경 변수 또는 Streamlit secrets): OPENAI_API_KEY, OPENAI_MODEL, RFP_PROCESSED_DIR,
  DEMO_DAILY_LIMIT(하루 전체 질문 수, 기본 100), DEMO_SESSION_LIMIT(접속 한 번당, 기본 10)
- 배포(Streamlit Cloud)에서는 전처리 결과가 저장소에 없으므로 처음 한 번 내려받는다. 둘 중 하나를 준다.
  - CORPUS_GITHUB_REPO(비공개 GitHub 저장소, 예: owner/rfp-agent-corpus)와 CORPUS_GITHUB_TOKEN(Contents 읽기 전용)
  - HF_DATA_REPO(비공개 Hugging Face 데이터셋)와 HF_TOKEN
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from datetime import date
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
load_dotenv(ROOT / ".env")  # 로컬 실행용. 배포에서는 Streamlit secrets

from corpus import download_from_github, download_from_hf, has_corpus
from render import answer_html

from src.agent.agent import DEFAULT_MODEL, make_client, run_agent
from src.agent.pricing import cost_usd
from src.agent.store import RfpStore
from src.agent.tools import RfpTools

EXAMPLES = [
    "코퍼스에 정보화전략계획(ISP) 수립 사업은 몇 건이고 각각 어느 기관 사업이야?",
    "국민건강보험공단 상병수당 사업의 예산과 사업기간은?",
    "질병관리청 의료자원정보시스템 ISP와 양육비정보시스템 재구축 ISP의 사업기간을 비교해줘.",
    "한국석유공사 블록체인 유가 정보 시스템 구축 사업의 예산은 얼마야?",
]
TOOL_LABELS = {
    "search_rfp": "검색",
    "get_section": "섹션 읽기",
    "get_table": "표 읽기",
    "list_rfps": "공고 목록",
}


def setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except FileNotFoundError:  # secrets.toml이 없을 때
        pass
    return os.environ.get(name, default)


def ensure_corpus(data_dir: Path) -> Path:
    """로컬에 전처리 결과가 없으면 비공개 저장소(GitHub 또는 Hugging Face)에서 받는다."""
    if has_corpus(data_dir):
        return data_dir
    if repo := setting("CORPUS_GITHUB_REPO"):
        local = download_from_github(repo, setting("CORPUS_GITHUB_TOKEN"), Path(tempfile.gettempdir()) / "rfp-agent-corpus")
    elif repo := setting("HF_DATA_REPO"):
        local = download_from_hf(repo, setting("HF_TOKEN"))
    else:
        raise FileNotFoundError(
            f"전처리 결과가 없습니다: {data_dir} (RFP_PROCESSED_DIR, CORPUS_GITHUB_REPO, HF_DATA_REPO 중 하나를 설정하세요)"
        )
    if not has_corpus(local):
        raise FileNotFoundError(f"{repo}에 전처리 파일이 없습니다")
    return local


@st.cache_resource(show_spinner="코퍼스를 불러오는 중이에요 (처음 한 번, 몇 초)")
def load_tools() -> RfpTools:
    data_dir = ensure_corpus(Path(setting("RFP_PROCESSED_DIR") or ROOT / "data" / "processed"))
    return RfpTools(RfpStore.from_processed(data_dir))


@st.cache_resource
def load_client():
    key = setting("OPENAI_API_KEY")
    if key:
        os.environ["OPENAI_API_KEY"] = key
    return make_client()


class DailyCounter:
    def __init__(self):
        self.day, self.count, self.lock = date.today(), 0, threading.Lock()

    def take(self, limit: int) -> bool:
        with self.lock:
            if self.day != date.today():
                self.day, self.count = date.today(), 0
            if self.count >= limit:
                return False
            self.count += 1
            return True


@st.cache_resource
def daily_counter() -> DailyCounter:
    return DailyCounter()


class LiveTools:
    """RfpTools를 감싸 도구가 불릴 때마다 화면에 알린다 (에이전트 루프는 그대로)."""

    def __init__(self, tools: RfpTools, on_call):
        self._tools, self._on_call = tools, on_call

    def dispatch(self, name, arguments):
        result = self._tools.dispatch(name, arguments)
        self._on_call(name, arguments, result)
        return result

    def __getattr__(self, attr):
        return getattr(self._tools, attr)


def show_answer(text: str) -> None:
    st.markdown(answer_html(text), unsafe_allow_html=True)


def describe(name: str, arguments, result: dict) -> str:
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    except json.JSONDecodeError:
        args = {}
    args = {k: v for k, v in args.items() if v not in (None, "")}
    status = f" (오류: {result.get('error')})" if "error" in result else ""
    return f"**{TOOL_LABELS.get(name, name)}** `{name}` {json.dumps(args, ensure_ascii=False)}{status}"


def render_sources(tools: RfpTools, doc_ids: list[str]) -> None:
    for doc_id in doc_ids:
        doc = tools.store.docs.get(doc_id)
        if doc is None:
            continue
        link = f"[나라장터 공고]({doc.source_url})" if doc.source_url else ""
        st.markdown(f"- `{doc.doc_id}` {doc.demand_org} | {doc.title} ({doc.notice_date}) {link}")


def main() -> None:
    st.set_page_config(page_title="RFP 분석 에이전트", page_icon=None, layout="wide")
    tools = load_tools()
    model = setting("OPENAI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
    daily_limit = int(setting("DEMO_DAILY_LIMIT", "100") or 100)
    session_limit = int(setting("DEMO_SESSION_LIMIT", "10") or 10)

    with st.sidebar:
        st.header("코퍼스")
        st.caption(
            f"나라장터에 공고된 IT 사업 제안요청서 {len(tools.store.docs)}건 (2026-07 ~ 12). "
            "원문은 각 공고의 나라장터 페이지에서 볼 수 있어요."
        )
        keyword = st.text_input("공고명·기관명으로 찾기", placeholder="예: ISP, 대학교")
        listing = tools.list_rfps(keyword or None)
        st.caption(f"{listing['count']}건")
        for row in listing["rfps"]:
            doc = tools.store.docs[row["doc_id"]]
            st.markdown(f"- {doc.demand_org}: [{doc.title}]({doc.source_url})")
        st.divider()
        remaining_slot = st.empty()  # 질문을 받은 뒤 같은 실행 안에서 다시 그린다

    def show_remaining() -> None:
        left = max(session_limit - st.session_state.get("asked", 0), 0)
        remaining_slot.caption(f"모델 `{model}` · 이번 접속에서 남은 질문 {left}개")

    show_remaining()

    st.title("RFP 분석 에이전트")
    st.write(
        "질문에 맞춰 도구(검색, 섹션 읽기, 표 읽기, 공고 목록)를 골라 여러 번 부르고, 출처를 붙여 답해요. "
        "같은 질문을 한 번 검색하는 RAG에 물었을 때보다 정확도가 높았어요 "
        "(기본 40문항: RAG 0.55 → 에이전트 0.975, 개선에 쓰지 않은 어려운 15문항: 0.47 → 0.93)."
    )

    st.caption("예시 질문")
    cols = st.columns(len(EXAMPLES))
    picked = None
    for col, example in zip(cols, EXAMPLES, strict=True):
        if col.button(example, use_container_width=True):
            picked = example

    history = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            show_answer(turn["answer"])
            st.caption(turn["meta"])

    question = st.chat_input("제안요청서에 대해 물어보세요") or picked
    if not question:
        return
    question = question.strip()[:500]
    with st.chat_message("user"):
        st.write(question)

    if st.session_state.get("asked", 0) >= session_limit:
        st.warning("이번 접속에서 쓸 수 있는 질문을 다 썼어요. 새로고침하면 다시 쓸 수 있어요.")
        return
    if not daily_counter().take(daily_limit):
        st.warning("오늘 데모 질문 한도를 다 썼어요. 내일 다시 시도해 주세요.")
        return
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    show_remaining()

    with st.chat_message("assistant"):
        with st.status("도구를 고르는 중이에요", expanded=True) as status:

            def on_call(name, arguments, tool_result) -> None:
                st.markdown(describe(name, arguments, tool_result))
                status.update(label=f"{TOOL_LABELS.get(name, name)} 도구를 쓰는 중이에요")

            try:
                result = run_agent(question, LiveTools(tools, on_call), load_client(), model=model)
            except Exception as error:  # noqa: BLE001  (API 오류를 화면에 알림)
                status.update(label="오류가 났어요", state="error")
                st.error(f"모델 호출에 실패했어요: {type(error).__name__}")
                return
            status.update(label=f"도구 {len(result.tool_calls)}번 사용, {result.seconds:.1f}초", state="complete", expanded=False)

        show_answer(result.answer)
        cost = cost_usd(model, result.input_tokens, result.output_tokens)
        meta = (
            f"도구 {len(result.tool_calls)}회 · 모델 호출 {result.model_calls}회 · {result.seconds:.1f}초"
            + (f" · 약 ${cost:.4f}" if cost is not None else "")
        )
        st.caption(meta)
        if result.cited_doc_ids:
            with st.expander("출처 문서"):
                render_sources(tools, result.cited_doc_ids)
    history.append({"question": question, "answer": result.answer, "meta": meta})


main()
