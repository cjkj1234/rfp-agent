# rfp-agent 서빙 이미지 (FastAPI, MCP 서버)
#
# 이미지에는 코드만 들어간다. 원본 RFP와 전처리 결과(data/processed)는 공개하지 않으므로(DATA.md)
# 실행할 때 읽기 전용 볼륨으로 붙이고, OpenAI 키는 --env-file로 넘긴다.
#
#   docker build -t rfp-agent .
#   docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data/processed:/app/data/processed:ro" rfp-agent
#   # MCP 서버(HTTP)로 띄우기
#   docker run --rm -p 8765:8765 -v "$PWD/data/processed:/app/data/processed:ro" rfp-agent \
#       python -m src.mcp_server --http --host 0.0.0.0 --port 8765

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/app \
    RFP_PROCESSED_DIR=/app/data/processed

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 검색 질의도 청킹 때와 같은 Kiwi 토크나이저를 써야 평가 때와 같은 검색 품질이 나온다.
# 토크나이저가 src/chunking(-> src/preprocessing -> src/loader)에 있어 함께 넣는다. /health의 tokenizer로 확인.
COPY src/agent ./src/agent
COPY src/chunking ./src/chunking
COPY src/preprocessing ./src/preprocessing
COPY src/loader ./src/loader
COPY src/api.py src/mcp_server.py ./src/

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data/processed && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
