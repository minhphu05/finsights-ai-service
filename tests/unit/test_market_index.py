from datetime import date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.tools.sql import market_index


@pytest.mark.anyio
async def test_index_query_bounds_and_preserves_missing_values(monkeypatch):
    seen = {}

    async def fetch(sql, params):
        seen.update(sql=sql, params=params)
        return [
            {
                "symbol": "HNX30",
                "candle_at": datetime(2026, 12, 18),
                "open_value": None,
                "close_value": Decimal("123.45"),
                "volume": 0,
            }
        ] * 2

    monkeypatch.setattr(market_index, "fetch_market", fetch)
    result = await market_index.get_index_candles(
        market_index.MarketIndexInput(
            symbol=" hnx30 ",
            date_from=date(2026, 12, 1),
            date_to=date(2026, 12, 18),
            limit=1,
        )
    )
    assert seen["params"] == {
        "symbol": "HNX30",
        "limit": 2,
        "date_from": date(2026, 12, 1),
        "date_to_exclusive": date(2026, 12, 19),
    }
    assert ":symbol" in seen["sql"] and "HNX30" not in seen["sql"]
    assert result["truncated"] is True
    assert result["candles"][0]["open_value"] is None
    assert result["candles"][0]["close_value"] == "123.45"


def test_invalid_date_range_and_limit():
    with pytest.raises(ValidationError):
        market_index.MarketIndexInput(
            symbol="HNX30", date_from="2026-12-19", date_to="2026-12-18"
        )
    with pytest.raises(ValidationError):
        market_index.MarketIndexInput(symbol="HNX3y0", limit=101)
