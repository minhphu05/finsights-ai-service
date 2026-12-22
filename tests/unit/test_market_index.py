from datetime import date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.graph.workflow import chart_artifacts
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


@pytest.mark.anyio
async def test_tool_attaches_a_chart_the_model_does_not_see(monkeypatch):
    async def fetch(sql, params):
        return [  # newest first, as the query returns them
            {
                "symbol": "VNINDEX",
                "candle_at": datetime(2026, 12, day),
                "close_value": Decimal(close),
            }
            for day, close in ((18, "1254.5"), (17, "1240"))
        ]

    monkeypatch.setattr(market_index, "fetch_market", fetch)
    call = {
        "name": "get_market_index_candles",
        "args": {"symbol": "VNINDEX"},
        "id": "1",
        "type": "tool_call",
    }
    message = await market_index.market_index_tool.ainvoke(call)

    chart = {
        "type": "line",
        "title": "VNINDEX",
        "x": ["2026-12-17", "2026-12-18"],
        "series": [{"name": "Close", "data": [1240.0, 1254.5]}],
    }
    assert message.artifact == chart
    assert '"series"' not in message.content
    assert chart_artifacts([message, message]) == [chart]


def test_no_chart_for_fewer_than_two_values():
    assert market_index.build_chart({"symbol": "VNINDEX", "candles": []}) is None
