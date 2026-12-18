"""의존성 없는 BM25(Okapi) 구현과 토크나이저.

청킹 단계에서 이미 Kiwi 형태소 토큰(``bm25_tokens``)을 만들어 두므로, 질의도 같은
규칙으로 토큰화해야 점수가 맞는다. kiwipiepy가 없는 환경(테스트, CI)에서는 문서와
질의 모두 ``simple_tokenize``로 바꿔 쓴다.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

Tokenizer = Callable[[str], list[str]]

_WORD = re.compile(r"[\w\-]+", re.UNICODE)
_HANGUL = re.compile(r"[가-힣]")


def simple_tokenize(text: str) -> list[str]:
    """단어 + 한글 2글자 조각. 형태소 분석기가 없을 때의 대체 토크나이저다.

    "정보시스템을" 같은 어절도 "정보", "보시", "시스", "스템" 조각으로 겹치게 되어
    조사가 붙은 형태끼리도 어느 정도 맞는다.
    """
    tokens: list[str] = []
    for word in _WORD.findall(text.casefold()):
        word = word.strip("-_")
        if not word:
            continue
        tokens.append(word)
        if len(word) > 2 and _HANGUL.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def kiwi_tokenizer() -> Tokenizer | None:
    """청킹 단계와 같은 Kiwi 토크나이저. 설치돼 있지 않으면 None."""
    try:
        from src.chunking.advanced_chunking import KiwiBm25Tokenizer, _tokenize_bm25

        kiwi = KiwiBm25Tokenizer()
    except Exception as error:  # noqa: BLE001  kiwipiepy 미설치·버전 불일치·의존 모듈 없음
        logging.getLogger(__name__).warning(
            "Kiwi 토크나이저를 쓸 수 없어 단순 토크나이저로 대신합니다 (검색 품질이 평가 때와 다를 수 있음): %s",
            error,
        )
        return None
    return lambda text: _tokenize_bm25(kiwi, text)


class BM25:
    """BM25 Okapi. IDF는 음수가 나오지 않는 Lucene 방식을 쓴다."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        if not corpus:
            raise ValueError("빈 코퍼스로는 BM25를 만들 수 없습니다")
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / len(corpus) or 1.0
        self.tf = [Counter(doc) for doc in corpus]
        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(corpus)
        self.idf = {term: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for term, f in df.items()}

    def __len__(self) -> int:
        return len(self.tf)

    def score(self, query: Iterable[str], index: int) -> float:
        counts = self.tf[index]
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[index] / self.avgdl)
        total = 0.0
        for term in query:
            f = counts.get(term)
            if f:
                total += self.idf[term] * f * (self.k1 + 1) / (f + norm)
        return total

    def top_k(
        self,
        query: Sequence[str],
        k: int,
        candidates: Iterable[int] | None = None,
    ) -> list[tuple[int, float]]:
        """점수가 0보다 큰 상위 k개 (index, score). candidates로 범위를 좁힐 수 있다."""
        query_terms = [term for term in dict.fromkeys(query) if term in self.idf]
        if not query_terms or k <= 0:
            return []
        pool = range(len(self.tf)) if candidates is None else candidates
        scored = [(i, self.score(query_terms, i)) for i in pool]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]
