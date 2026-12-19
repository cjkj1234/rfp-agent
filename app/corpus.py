"""데모 배포용 코퍼스 내려받기 (Streamlit 없이 테스트할 수 있게 분리).

전처리 결과(원문 포함)는 공개 저장소에 없으므로, 배포 환경에서는 비공개 저장소에서 처음 한 번 받는다.
- GitHub: 저장소 루트의 <stem>.jsonl.gz 3개, Contents 읽기 전용 토큰
- Hugging Face: 비공개 데이터셋, 읽기 토큰
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

CORPUS_STEMS = ("documents_advanced_v1", "blocks_advanced_v1", "chunks_advanced_v2")


def has_corpus(data_dir: Path) -> bool:
    """전처리 파일 3종이 모두 있는지 (.jsonl 또는 .jsonl.gz)."""
    return all(any(data_dir.glob(f"{stem}.jsonl*")) for stem in CORPUS_STEMS)


def download_from_github(repo: str, token: str | None, dest: Path, timeout: float = 120) -> Path:
    """비공개 GitHub 저장소 루트의 <stem>.jsonl.gz 3개를 받는다 (Contents API, 표준 라이브러리만).

    이미 받은 파일은 건너뛰고, 받는 중에 끊기면 .part만 남아 다음에 다시 받는다.
    """
    dest.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for stem in CORPUS_STEMS:
        name = f"{stem}.jsonl.gz"
        target = dest / name
        if target.exists():
            continue
        partial = dest / f"{name}.part"
        request = urllib.request.Request(f"https://api.github.com/repos/{repo}/contents/{name}", headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        partial.replace(target)
    return dest


def download_from_hf(repo: str, token: str | None) -> Path:
    """비공개 Hugging Face 데이터셋에서 받는다 (huggingface-hub 필요)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            token=token,
            allow_patterns=[f"{stem}.jsonl*" for stem in CORPUS_STEMS],
        )
    )
