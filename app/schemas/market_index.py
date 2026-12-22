from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MarketIndexInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    symbol: str = Field(
        description="Exact index symbol, for example VNINDEX or HNX30.",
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
        return value

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be after date_to")
        if self.date_to == date.max:
            raise ValueError("date_to is too large")
        return self
