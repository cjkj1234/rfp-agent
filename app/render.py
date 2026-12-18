"""데모 화면에 모델 답을 표시하기 위한 변환 (streamlit 없이 테스트 가능)."""

from __future__ import annotations

import html
import re

BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)


def answer_html(text: str) -> str:
    """모델 답을 화면용 HTML로 바꾼다.

    마크다운은 '**「사업명」**이'처럼 닫는 별표 앞이 문장부호이고 뒤가 한글이면 굵게 처리하지 않는다.
    답의 HTML을 모두 이스케이프한 뒤 굵은 글씨만 <strong>으로 바꿔 안전하게 표시한다.
    """
    escaped = html.escape(text, quote=False)
    return BOLD.sub(lambda m: f"<strong>{m.group(1)}</strong>", escaped)
