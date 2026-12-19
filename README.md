# rfp-agent: 공공 제안요청서 분석 에이전트

중급 프로젝트 **입찰메이트**(RFP RAG 챗봇)를 도구 호출 에이전트로 확장하는 개인 프로젝트다.
RAG가 "질문 -> 검색 -> 답변" 한 번으로 끝났다면, 이 에이전트는 질문에 맞춰 도구를 골라 여러 번 부르고
(검색 -> 섹션 읽기 -> 표 읽기 -> 다른 사업과 비교) 출처를 붙여 답한다.

**공개 데모: https://rfp-agent-demo.streamlit.app/** (접속 한 번에 10문항, 하루 100문항. 한동안 접속이 없으면 잠들어 있어 깨우는 데 수십 초 걸릴 수 있다)

## 한눈에 보기
| 시험 | 한 번 검색 RAG (상위 5개) | 에이전트 (`gpt-6-luna`) |
|---|---|---|
| 기본 40문항 (질문에 기관명 있음) | 0.55 | **0.975** |
| 최종 시험 15문항 (기관명 없음·말 바꿈·전체 훑기·없는 사업, 개선에 쓰지 않음) | 0.47 | **0.93** (3회 평균) |

정답률은 더 큰 모델(`gpt-6.2-sol`)이 원문 기준 정답과 비교해 3번 채점한 중앙값이다. 자세한 내용과 한계는 아래.

## 지금 상태 (2주차)
| 항목 | 상태 |
|---|---|
| 데이터: 나라장터 공개 RFP 41건 수집, 메타데이터, 전처리 manifest | 완료 ([DATA.md](DATA.md)) |
| 전처리 (중급 프로젝트에서 본인 담당 코드 재사용) | 완료: 블록 40,182개, 표 5,867개, 63초 |
| 청킹 (KSS 문장 경계 + Kiwi BM25 토큰, 512토큰/겹침 51) | 완료: 청크 8,322개(표 5,866 / 본문 2,456), 검증 게이트 26개 통과, 약 20분 |
| 검색: 의존성 없는 BM25 + 문서 이름 인식 점수 | 완료 (아래 "검색 기준선") |
| 도구 4종: `search_rfp`, `get_section`, `get_table`, `list_rfps` | 완료, 실데이터 스모크 테스트 통과 (`list_rfps`는 2주차에 추가) |
| 에이전트 루프: OpenAI Responses API 함수 호출 직접 구현 | 완료 (가짜 클라이언트 테스트 + 실제 API 평가) |
| 골든셋: 40문항, 문서 26개, 문항마다 원문 근거 문구 | 완료 ([data/eval/golden.jsonl](data/eval/golden.jsonl)) |
| 검색 기준선 평가 | 완료 (아래) |
| 에이전트 평가 (실제 API, 40문항) + LLM 판정 | 완료 (아래 "에이전트 평가") |
| 어려운 문항 30개 (개선용 15 + 최종 시험 15) | 완료 (아래 "어려운 문항과 최종 시험") |
| MCP 서버 (같은 도구 4종) | 완료 (아래 "MCP 서버로 쓰기") |
| HTTP API(FastAPI) + Docker + CI | 완료 (아래 "HTTP API와 Docker"). GitHub Actions에서 테스트 218개, 이미지 빌드, 컨테이너 /health(토크나이저 kiwi)·/rfps·MCP 확인 통과 |
| Streamlit 데모 | 공개 배포: https://rfp-agent-demo.streamlit.app/ (Streamlit Community Cloud, 아래 "배포") |
| 테스트 | 224개 통과 (에이전트 72, MCP 2, API 5, 데모 7 + 이관한 파이프라인). API 키 없이 가짜 클라이언트로 돈다 |

## 에이전트 평가 (2026-12-18)
같은 40문항을 세 방식으로 돌리고, 답 내용을 더 큰 모델(`gpt-6.2-sol`)이 원문 기준 정답과 비교해 채점했다.
채점은 문항마다 3번 하고 중앙값을 쓴다 (`scripts/judge.py`).

| 방식 | 정답률 | 점수(부분 0.5) | 문항당 도구 호출 | 문항당 시간 | 40문항 실행비 |
|---|---|---|---|---|---|
| 한 번 검색 RAG, 상위 5개 (`gpt-6-luna`) | 0.55 | 0.66 | 1 | 2.5초 | $0.02 |
| 한 번 검색 RAG, 상위 10개 (`gpt-6-luna`) | 0.65 | 0.76 | 1 | 2.8초 | $0.03 |
| **에이전트 (`gpt-6-luna`)** | **0.975** | **0.99** | 3.7 | 9.9초 | $0.08 |
| 에이전트 (`gpt-6.1-terra`) | 0.95 | 0.975 | 3.4 | 13.5초 | $0.55 |

유형별 정답률 (RAG 상위 5개 -> 에이전트 luna): 단일 사실 0.75 -> 1.0, 표 0.75 -> 1.0, 섹션 0.50 -> 1.0, 다단계 0.38 -> 1.0, 비교 0.00 -> 0.83, 문서에 없음 1.0 -> 1.0.

읽는 법
- **에이전트가 메운 것은 "검색이 놓친 근거"다.** 한 번 검색 RAG는 대부분 틀린 값을 지어내기보다 "검색 결과에 없어 찾지 못했다"고 답했다. 예를 들어 q023은 정답 문서는 찾았지만 총사업비가 든 청크가 상위 5개에 없었다. 에이전트는 문서를 찾은 뒤 `get_table`/`get_section`으로 다시 읽어 답을 채웠다. 검색 기준선의 근거 hit@5(0.61)와 RAG 정답률(0.55)이 비슷한 것도 같은 이야기다.
- **비교 질문에서 차이가 가장 컨다 (0.00 -> 0.83).** 질문 하나로 두 문서의 근거를 동시에 상위에 올리기 어렵다. 에이전트는 사업마다 따로 검색했다(비교 문항 평균 도구 5.2회).
- **작은 모델로 충분했다.** luna가 terra보다 토큰 단가가 10분의 1이고 더 빨랐으며 정답률도 같거나 높았다. terra의 부분 정답 2개는 섹션 요약에서 항목을 빠뜨린 경우다. 기본 모델을 `gpt-6-luna`로 두었다 (`gpt-5-mini`는 2026-12-11 종료).
- **남은 실수 1건 (luna q034).** 충남대 질의응답이 "10분 내외"인데 두 사업 모두 "최대 40분"이라고 단정했다. 원문의 애매한 표현(내외, 이내)을 정확히 옮기는 문제다.

채점을 믿을 수 있는지 확인한 것
- **채점 결과를 원문과 직접 대조했다.** 부분 정답으로 나온 문항을 확인하다가 정답지 오류 2건을 찾았다. q030은 원문이 "질의응답 20분 이내"인데 정답지에 "20분"으로 적었고, q026은 하자보수 기산점이 문서 두 곳에 다른 표현으로 나오는데 한쪽만 적었다. 둘 다 에이전트 답이 맞았다. 고친 정답지로 다시 채점했다.
- **채점 흔들림.** 같은 답이 한 번은 correct, 한 번은 partial로 나온 일이 있어 3번 채점 중앙값으로 바꿨다. 최종 실행에서 에이전트 두 모델은 3번의 판정이 40문항 모두 일치했다.
- **한계.** 골든셋은 40문항으로 작고, 제가 같은 코퍼스에서 만들었으며, 대부분 질문에 기관명이 들어 있다. 따라서 0.975는 실제 사용자 질문에서의 성능보다 높게 나왔을 가능성이 크다. 채점 모델도 같은 회사 모델이다. 그래서 2주차에 기관명 없는 질문·말을 바꾼 질문·따로 떼어 둔 최종 시험 문항을 만들었다 (바로 아래).

## 어려운 문항과 최종 시험 (2026-12-18)
기본 40문항은 쉽고 같은 문항으로 설정을 골랐기 때문에, 새 문항 30개를 만들어 둘로 나눠다 ([data/eval/README.md](data/eval/README.md)).

- **개선용 15문항** (`hard_dev.jsonl`): 실패를 보고 프롬프트와 도구를 고치는 데 썼다.
- **최종 시험 15문항** (`hard_test.jsonl`): 개선이 끝난 뒤 한 번만 돌렸고, 결과를 보고 에이전트를 고치지 않았다.
- 새 유형: 기관명 없이 다른 말로 설명("응급의료 정보시스템을 새로 만드는 제주 지역 사업"), 코퍼스 전체 훑기("ISP 수립 사업은 몇 건?"), 없는 사업을 있는 것처럼 묻기, 값에서 사업 찾기, 계산·비교. 두 세트 모두 문서 절반 이상이 기본 40문항에 쓰지 않은 문서다.
- 문항 15개면 한 문항이 6.7점이라, 에이전트는 같은 설정을 3번 돌려 평균을 냈다.

개선 과정 (개선용 15문항, 정답률)

| 버전 | 바꾼 것 | 정답률 | 남은 실수 |
|---|---|---|---|
| RAG 상위 5개 | | 0.53 | 전체 훑기 0/2, 없는 사업 0/1, 말 바꿈 0/2 |
| v1 | 기본 40문항 때의 에이전트 그대로 | 0.87 | 없는 "블록체인 사업" 예산을 물었더니 같은 기관의 다른 사업 예산(6억 원)을 답함 |
| v2 | "질문의 사업과 찾은 문서가 같은 사업인지 확인" 규칙 | 0.87 | 없는 사업은 해결. ISP 사업 7건 중 6건만 찾음 (검색 상위 10개에 다 안 들어옴) |
| v3 | `list_rfps` 도구(전체 공고 목록) 추가 | 0.98 (3회 평균) | 비교 질문에서 값만 나열하고 결론을 안 씀 |
| v4 | 비교 결론·단위 환산 규칙 | 0.98 (3회 평균) | 결론 문장이 본문 값과 반대로 쓰인 1건 |
| v5 (최종) | "값을 먼저 정리하고 그 값에서 결론, 결론이 값과 맞는지 확인" | 비교 9문항×3회 27/27 | |

- v4에서 기본 40문항도 다시 돌려 후퇴가 없는지 확인했다 (0.975 그대로). v5는 비교 규칙 문장만 바꿔 비교 문항(개선용 3 + 기본 6)만 3번씩 다시 돌렸다.
- 채점을 원문과 대조하다가 기준 정답 쪽 문제 2건을 고쳤다: 기관명 표기 차이(환경부/기후에너지환경부), 질문이 묻지 않은 세부 조건(지분율)을 요구한 것. 고친 뒤 이전 버전과 RAG도 모두 다시 채점했다.

최종 시험 (15문항, 한 번만)

| 방식 | 정답률 | 점수(부분 0.5) | 문항당 도구 | 문항당 시간 | 15문항 실행비 |
|---|---|---|---|---|---|
| 한 번 검색 RAG, 상위 5개 | 0.47 | 0.57 | 1 | 2.2초 | $0.01 미만 |
| **에이전트 v5** (3회: 1.00 / 0.93 / 0.87) | **0.93** | **0.97** | 4.3 | 9.6초 | $0.04 |

- 유형별 (RAG -> 에이전트): 말 바꿈 0.00 -> 0.83, 없는 사업 0.00 -> 1.00, 전체 훑기 0.00 -> 1.00, 비교 0.33 -> 0.78, 단일 사실 0.60 -> 1.00.
- **기준 정답 정정 1건을 밝혀 둔다.** ht11("사업 전체의 하도급을 허용하지 않는 사업 3개")에서 에이전트가 3번 모두 양육비이행관리원을 들었는데 기준 목록에 없어 부분 정답이 됐다. 원문에 "본 사업은 하도급을 허용하지 않음"이 실제로 있었다. 41건 전체를 정규식으로 다시 훑어, 빠진 문서가 이 1건뿐임을 확인하고 목록에 넣었다(나머지는 50% 초과 금지·재하도급만 금지·승인 시 가능이라 기준대로 제외). **정정 전 수치는 에이전트 0.87 / RAG 0.47**이다. 정정 전 채점 파일도 실행 폴더에 남겨 두었다.
- 남은 실수 4건(3회 합계)은 모두 부분 정답이다: 비교 질문에서 한쪽 값을 빠뜨림(ht08), 예산 차액을 안 씀(ht10), "승인받으면 재하도급도 가능"을 빠뜨림(ht06). 틀린 값을 지어낸 답은 없었다.
- 한계: 15문항은 여전히 작고, 문항을 만든 사람과 에이전트를 고친 사람이 같다(나). 최종 시험 문항은 개선 전에 만들어 두고 보지 않았지만, 두 세트를 같은 기준으로 만들었으므로 실제 사용자 질문보다는 쉬울 수 있다.

## 검색 기준선 (2026-12-18)
골든셋 질문을 그대로 검색에 넣었을 때의 결과다 (API 키 불필요, `python scripts/evaluate.py --mode retrieval`).
정답 문서가 있는 37문항, 근거 문구 36문항(48개) 기준.

| 지표 (k=5) | 평범한 BM25 | 문서 이름 인식 BM25 |
|---|---|---|
| 문서 hit@5 / MRR | 1.00 / 0.99 | 1.00 / 0.99 |
| 근거 hit@1 | 0.18 | **0.32** |
| 근거 hit@5 | 0.46 | **0.61** |
| 근거 hit@10 | 0.71 | 0.71 |
| 근거 MRR | 0.36 | **0.46** |
| 정답 문서 안 검색 hit@5 | 0.54 | **0.65** |

유형별 근거 hit@5 (평범 -> 이름 인식): 단일 사실 0.75 -> 0.75, 표 0.38 -> 0.75, 섹션 0.50 -> 0.67, 다단계 0.38 -> 0.50, 비교 0.25 -> 0.33.

읽는 법
- **문서 찾기는 이미 풀린 문제다.** 질문에 기관명·사업명이 들어 있어 hit@5가 1.0이다. 그래서 더 엄격한 **근거 단위** 지표를 만들었다: 문항마다 원문에 실제로 있는 근거 문구(`gold_evidence`, 예: "계약일로부터 240일 이내")를 달고, 그 문구가 든 정답 문서 청크가 상위 k에 있는지 본다.
- **원인 분석.** 평범한 BM25에서는 질문 속 기관명·사업명 단어("한국은행", "상병수당")가 그 문서의 거의 모든 청크에 나와서, 기관명을 여러 번 쓴 청크나 짧은 청크가 "사업기간", "배점" 같은 핵심어가 든 청크를 누른다.
- **문서 이름 인식 점수** (`RfpStore._doc_aware_top_k`): 문서 d의 청크 점수 = BM25(질문 - d의 이름 단어) + Σ idf(질문과 겹치는 d의 이름 단어). 이름 단어는 문서 고르기에만 쓰고, 문서 안 순위는 나머지 핵심어로 정한다.
  - 처음에는 제목 단어를 전부 뺐더니 표는 좋아졌지만 단일 사실이 나빠졌다(0.75 -> 0.50). Kiwi가 "사업기간"을 "사업"+"기간"으로 나누는데, "사업"이 제목 단어로 빠지면서 핵심어가 반쯤 사라졌기 때문이다. 그래서 IDF 2 미만(전체 청크의 약 13% 이상에 나오는 "구축", "정보", "시스템", "사업")은 이름 단어에서 뢰다.
  - 기준값(0/2/3)과 본문 가중치(0/0.3/0.6) 9개 조합을 같은 골든셋에서 비교했다. 따로 떼어 둔 검증셋이 없으므로 수치는 다소 낙관적일 수 있다. 가중치는 차이가 작아 빼고 가장 단순한 설정을 골랐다.
- **남은 약점.** 비교(0.33)와 다단계(0.50)가 낮다. 질문 하나로 두 문서의 근거를 한 번에 찾기 어렵기 때문이고, 이것이 에이전트(문서별로 나눠 검색·섹션 읽기)가 필요한 이유다. 에이전트 평가에서 이 격차가 줄어드는지 볼 것이다.
- 골든셋을 만들며 스스로 틀린 것도 있었다: "발표 시간이 문서에 없음"으로 넣은 문항이 실제로는 "제안사별 30분 이내"로 적혀 있었다. 근거 문구를 스크립트로 원문과 대조하는 과정에서 발견해, 설명회 일정(문서에 실제로 없음을 확인)을 묻는 문항으로 바꿨다.

## 구조
```
src/
  loader/ preprocessing/ chunking/ embeddings/   # 중급 프로젝트 파이프라인 (본인 담당: 전처리·청킹·벡터 저장)
  agent/
    bm25.py      # BM25 Okapi + 토크나이저 선택 (Kiwi 없으면 대체 토크나이저)
    store.py     # 전처리 산출물 로드, 하위 제목 목차 생성, 문서·섹션·표 조회
    tools.py     # 도구 4종 + strict 함수 스키마
    agent.py     # 함수 호출 루프 (max_steps, 강제 종료, 토큰·시간 기록)
    evaluate.py  # 골든셋 지표
    judge.py     # LLM 판정 (Structured Outputs, 3번 채점 중앙값)
    pricing.py   # 모델별 토큰 단가, 비용 계산
  mcp_server.py  # 같은 도구 4종을 MCP로 (stdio / Streamable HTTP)
  api.py         # FastAPI: /health /rfps /search /ask
app/
  streamlit_app.py  # 데모 (도구 호출 과정 실시간 표시)
  render.py         # 답 표시용 변환 (HTML 이스케이프 후 굵은 글씨)
  corpus.py         # 배포용 코퍼스 내려받기 (비공개 GitHub 저장소 또는 HF 데이터셋)
  requirements.txt  # Streamlit Cloud용 의존성
Dockerfile, requirements-serve.txt, .github/workflows/ci.yml
scripts/
  build_manifest.py   # raw + metadata -> documents_v2.jsonl
  run_advanced_preprocessing.py / run_advanced_chunking.py
  ask.py              # 질문 하나 실행
  evaluate.py         # --mode retrieval | agent | rag
  judge.py            # 에이전트 답 사후 채점
  smoke_tools.py      # 실데이터 도구 스모크 테스트
  grep_rfp.py         # 골든셋 작성용 원문 검색 (정규식, 목차 출력)
  mcp_smoke.py        # MCP 서버를 stdio로 띄워 실데이터 호출
  make_sample_corpus.py  # 테스트용 가짜 코퍼스 (CI·Docker 스모크)
```

## 설계에서 신경 쓴 점
- **도구는 예외 대신 오류를 돌려준다.** 문서를 못 찾으면 후보 목록을, 섹션을 못 찾으면 목차를 함께 준다. 모델이 그걸 보고 인자를 고쳐 다시 부른다.
- **하위 제목 목차.** 전처리의 `section_path`는 큰 제목(Ⅰ., 제1장)만 잡아서 장 하나가 수십 쪽이다. 에이전트 쪽에서 "1.", "가.", "1)" 같은 번호 문단으로 목차를 다시 만들어, `get_section("평가 기준")`처럼 절 단위로 읽고 출처도 절까지 적게 했다.
  - 실제 41건을 돌려 보고 고친 것: 문서 앞 목차 줄("3. 사업 범위 3"처럼 쪽 번호가 붙은 줄) 제외, `[가-하]`가 한글 음절 대부분을 포함해 "류)를 기준으로"까지 제목으로 잡던 버그(가나다…하 14자로 고정), 1칸짜리 표 상자로 들어간 장 제목("Ⅰ | 사업개요")을 전처리의 장 경계로 보완, 머리말·꼬리말·각주 제외.
- **기존 코드의 Windows 호환.** 팀 코드는 리눅스(GCP)에서 만들어져 상대경로가 `reviewed\b.hwp`로 나오는 문제가 있었다. `as_posix()`로 통일해 이관한 테스트가 모두 통과한다.
- **표 찾기는 후보를 같이 준다.** "전략 및 방법론 배점"을 물었더니 키워드가 같은 제안서 목차 표가 1위로 나왔다. `get_table`은 1위 표와 함께 `other_candidates`(다음 후보 3개의 ID·섹션·첫 줄)를 돌려주고, 모델은 그 ID로 다시 부른다.
- **strict 함수 스키마.** 선택 인자도 모두 required로 두고 null을 허용한다 (OpenAI strict 모드 규칙). 테스트로 스키마와 구현이 어긋나지 않는지 확인한다.
- **루프 상한.** `max_steps`를 넘으면 도구를 끄고(`tool_choice="none"`) 지금까지 읽은 내용으로 답하게 한다.

## MCP 서버로 쓰기
같은 도구 4종(`search_rfp`, `get_section`, `get_table`, `list_rfps`)을 MCP 서버로도 열어 두었다 (`src/mcp_server.py`, 공식 `mcp` SDK 2.3).
에이전트는 OpenAI 함수 호출로, Claude Desktop·Cursor 같은 MCP 호스트는 MCP로 같은 도구를 부른다. 도구 설명은 `TOOL_SPECS`를 그대로 써서 두 경로가 어긋나지 않는다.

```json
{
  "mcpServers": {
    "rfp-agent": {
      "command": "uv",
      "args": ["--directory", "/path/to/rfp-agent", "run", "--extra", "mcp", "python", "-m", "src.mcp_server"]
    }
  }
}
```

- stdio가 기본이고, `python -m src.mcp_server --http --port 8765`로 띄우면 Streamable HTTP(`http://127.0.0.1:8765/mcp`)로 열린다.
- 확인: `tests/test_mcp_server.py`(프로세스 안에서 MCP 클라이언트로 도구 목록·호출), `scripts/mcp_smoke.py`(stdio 하위 프로세스로 띄워 실데이터 호출).

## HTTP API와 Docker
`src/api.py` (FastAPI)

| 엔드포인트 | 내용 |
|---|---|
| `GET /health` | 문서·청크 수, 기본 모델, 오늘 남은 질문 수 |
| `GET /rfps?keyword=` | 공고 목록 (나라장터 링크 포함) |
| `POST /search` | BM25 검색. 본문은 300자 발췌만 |
| `POST /ask` | 에이전트 실행. 답, 도구 호출 과정, 출처 문서, 토큰·비용 |

- **원문은 모델에게만.** 도구가 읽은 전체 원문은 모델에만 가고, API 응답에는 출처를 밝힌 짧은 발췌만 담는다 ([DATA.md](DATA.md)).
- **공개 배포용 안전장치.** `API_TOKEN`(있으면 `X-API-Key` 필수), `ASK_DAILY_LIMIT`(하루 질문 상한, 기본 200), `MAX_QUESTION_CHARS`(기본 500).
- 실측: `/ask` 질문 하나에 도구 5회, 22초, $0.0025 (`gpt-6-luna`).

Docker 이미지에는 코드만 들어간다. 전처리 결과는 읽기 전용 볼륨으로 붙이고, 키는 `--env-file`로 넘긴다.
서빙에 필요한 패키지만 `requirements-serve.txt`에 따로 두어 전처리 의존성(HWP 파서 등)은 빠진다.

```bash
docker build -t rfp-agent .
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data/processed:/app/data/processed:ro" rfp-agent
```

실제 RFP 없이 띄워 볼 때는 `python scripts/make_sample_corpus.py /tmp/sample`로 가짜 코퍼스(3건)를 만들어 볼륨으로 붙인다.
CI(`.github/workflows/ci.yml`)는 테스트 뒤 이미지를 빌드하고, 가짜 코퍼스로 컨테이너를 띄워 `/health`, `/rfps`, MCP 서버 생성을 확인한다.

## 데모 (Streamlit)
`app/streamlit_app.py`: 질문을 넣으면 에이전트가 어떤 도구를 어떤 인자로 부르는지 실시간으로 보여 주고, 답과 출처 문서(나라장터 링크), 도구 횟수·시간·비용을 보여 준다.
접속 한 번에 10문항, 하루 100문항으로 제한한다 (`DEMO_SESSION_LIMIT`, `DEMO_DAILY_LIMIT`).

```bash
uv sync --extra demo
streamlit run app/streamlit_app.py
```

### 배포 (Streamlit Community Cloud)
주소: https://rfp-agent-demo.streamlit.app/ (main 브랜치에 push하면 다시 배포된다)
- 진입 파일 `app/streamlit_app.py`, 의존성은 같은 폴더의 `app/requirements.txt`(데모에 필요한 패키지만, 저장소 루트의 `uv.lock`보다 먼저 쓰임). Python 3.12.
- 전처리 결과는 원문이 들어 있어 공개 저장소에 없다. gzip으로 줄여(약 17MB) 비공개 저장소에 두고, 앱이 처음 런당 한 번 내려받는다 (`app/corpus.py`).
- secrets: `OPENAI_API_KEY`, `CORPUS_GITHUB_REPO` + `CORPUS_GITHUB_TOKEN`(그 저장소만 Contents 읽기 전용인 fine-grained 토큰). Hugging Face 비공개 데이터셋을 쓸 때는 `HF_DATA_REPO` + `HF_TOKEN`.
- 메모리: 코퍼스를 올리면 약 800MB (Community Cloud 상한 약 2.7GB 안).

## 실행
이 PC에서는 uv와 Python 3.12를 `취업/.tools/`에만 설치했다 (시스템 PATH는 건드리지 않음). 터미널에서 쓸 때는 `..\.tools\uv\uv.exe`를 `uv` 대신 쓴다.

```bash
uv sync
cp .env.example .env            # OPENAI_API_KEY 입력
python scripts/build_manifest.py
python scripts/run_advanced_preprocessing.py --source-dir data/raw --manifest data/manifest/documents_v2.jsonl --output-dir data/processed
python scripts/run_advanced_chunking.py --documents data/processed/documents_advanced_v1.jsonl --blocks data/processed/blocks_advanced_v1.jsonl --output data/processed/chunks_advanced_v2.jsonl.gz
python scripts/smoke_tools.py      # 실데이터로 도구 3종 확인 (키 불필요)
python scripts/ask.py "국민건강보험공단 상병수당 사업의 사업기간은?"   # 기본 모델 gpt-6-luna
python scripts/evaluate.py --mode agent                  # 에이전트 40문항 (약 7분, luna 기준 $0.1 미만)
python scripts/evaluate.py --mode rag --k 5              # 비교용: 한 번 검색 RAG
python scripts/judge.py runs/<실행 폴더>                 # LLM 판정 (gpt-6.2-sol, 3번 채점)
python scripts/evaluate.py --mode retrieval              # 문서 이름 인식 BM25
python scripts/evaluate.py --mode retrieval --plain-bm25 # 비교용 평범한 BM25
python scripts/evaluate.py --mode agent --golden data/eval/hard_dev.jsonl  # 개선용 어려운 문항
uv sync --extra mcp --extra api --extra demo
python scripts/mcp_smoke.py                              # MCP 서버 확인
uvicorn src.api:app --port 8000                          # HTTP API
streamlit run app/streamlit_app.py                       # 데모
uv run pytest --ignore=tests/test_advanced_indexing.py
```

## 데이터 이용
원본 RFP는 저장소에 올리지 않는다. 수집 방법과 이용 조건은 [DATA.md](DATA.md).
