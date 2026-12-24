import re
from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Symbols stored in finsights_market.market_index_candles.
INDEX_SYMBOLS = (
    "VN-INDEX",
    "VN30-INDEX",
    "VN100",
    "VNX50",
    "HNX-INDEX",
    "HNX30-INDEX",
    "HNX30TRI",
    "HNX-CONSTRUCTION",
    "HNX-FINANCE",
    "HNX-LARGE",
    "HNX-MANUFACTURE",
    "HNX-MID-SMALL",
    "UPCOM-INDEX",
    "UPCOM-LARGE-INDEX",
    "UPCOM-MEDIUM-INDEX",
    "UPCOM-SMALL-INDEX",
)


def _key(symbol: str) -> str:
    """Spelling-insensitive form: VNINDEX, "VN Index" and VN-INDEX share one key."""
    return re.sub(r"[\s_/-]", "", symbol.upper()).removesuffix("INDEX")


_STORED_SYMBOLS = {_key(symbol): symbol for symbol in INDEX_SYMBOLS}


class MarketIndexInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    symbol: str = Field(
        description=f"Market index, not a stock. One of: {', '.join(INDEX_SYMBOLS)}.",
        min_length=1,
        max_length=40,
    )
    date_from: date | None = Field(
        default=None, description="First trading date, inclusive (YYYY-MM-DD)."
    )
    date_to: date | None = Field(
        default=None, description="Last trading date, inclusive (YYYY-MM-DD)."
    )
    limit: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Maximum number of most recent daily records.",
    )

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        value = value.strip().upper()
        if not value:
            raise ValueError("symbol is required")
        # An unlisted symbol is queried as given: the database may have gained an index.
        return _STORED_SYMBOLS.get(_key(value), value)

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be after date_to")
        if self.date_to == date.max:
            raise ValueError("date_to is too large")
        return self
