"""RFP 분석 도구 호출 에이전트.

- bm25: 의존성 없는 BM25 검색과 토크나이저 선택
- store: 전처리·청킹 결과(JSONL)를 읽어 문서·섹션·표 단위로 조회
- tools: 에이전트가 호출하는 도구(search_rfp, get_section, get_table)와 스키마
- agent: OpenAI Responses API 함수 호출 루프
"""
