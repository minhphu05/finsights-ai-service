"""Read index candles from the market projection using bounded parameterized SQL."""

import logging
from datetime import timedelta
from typing import Any

from langchain_core.tools import tool
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.market_index import MarketIndexInput
from app.storage.mysql.engine import fetch_market

logger = logging.getLogger(__name__)


def _build_query(args: MarketIndexInput) -> tuple[str, dict[str, Any]]:
    where = ["symbol = :symbol"]
    params: dict[str, Any] = {"symbol": args.symbol, "limit": args.limit + 1}
    if args.date_from:
        where.append("candle_at >= :date_from")
        params["date_from"] = args.date_from
    if args.date_to:
        where.append("candle_at < :date_to_exclusive")
        params["date_to_exclusive"] = args.date_to + timedelta(days=1)
    sql = (
        "SELECT symbol, candle_at, open_value, high_value, low_value, close_value, volume "
        f"FROM market_index_candles WHERE {' AND '.join(where)} "
        "ORDER BY candle_at DESC LIMIT :limit"
    )
    return sql, params


async def get_index_candles(args: MarketIndexInput) -> dict[str, Any]:
    sql, params = _build_query(args)
    rows = await fetch_market(sql, params)
    candles = [
        {
            key: (
                value.isoformat()
                if hasattr(value, "isoformat")
                else str(value)
                if value is not None
                else None
            )
            for key, value in row.items()
        }
        for row in rows[: args.limit]
    ]
    return {
        "symbol": args.symbol,
        "candles": candles,
        "truncated": len(rows) > args.limit,
    }


def build_chart(result: dict[str, Any]) -> dict[str, Any] | None:
    """Line chart of closing values, oldest first, for the UI. Never sent to the model."""
    candles = result["candles"][::-1]
    if sum(c["close_value"] is not None for c in candles) < 2:
        return None
    return {
        "type": "line",
        "title": result["symbol"],
        "x": [c["candle_at"][:10] for c in candles],
        "series": [
            {
                "name": "Close",
                "data": [
                    None if c["close_value"] is None else float(c["close_value"])
                    for c in candles
                ],
            }
        ],
    }


@tool(
    "get_market_index_candles",
    args_schema=MarketIndexInput,
    response_format="content_and_artifact",
)
async def market_index_tool(
    symbol: str, date_from: Any = None, date_to: Any = None, limit: int = 30
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Get daily market index OHLC and volume from the market database, newest first.

    Use for index values and historical movements, not news explanations. Dates are inclusive.
    Empty candles mean no data for this exact symbol and period, not a zero value.
    A truncated result does not cover the entire requested period.
    """
    args = MarketIndexInput(
        symbol=symbol, date_from=date_from, date_to=date_to, limit=limit
    )
    try:
        result = await get_index_candles(args)
    except SQLAlchemyError, RuntimeError:
        logger.exception("market index query failed")
        error = "Market index data is temporarily unavailable."
        return {"error": error, "candles": []}, None
    return result, build_chart(result)
