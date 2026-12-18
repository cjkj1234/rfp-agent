"""모델별 토큰 단가 (USD / 100만 토큰, 2026-12 OpenAI 가격표 기준)."""

from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """단가를 모르는 모델이면 None."""
    price = PRICES.get(model)
    if price is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 6)
