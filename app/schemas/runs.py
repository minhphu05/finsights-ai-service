"""Request and response contracts for one agent run."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


class ToolCallTrace(BaseModel):
    name: str
    args: dict[str, Any]
    ok: bool


class ChartSeries(BaseModel):
    name: str
    data: list[float | None]


class ChartSpec(BaseModel):
    """What the UI needs to draw one chart; the values come from a tool, not the model."""

    type: Literal["line"]
    title: str
    x: list[str]
    series: list[ChartSeries]


class RunResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallTrace]
    # False when the answer still contains figures/dates no tool result supports.
    verified: bool
    unsupported: list[str]
    charts: list[ChartSpec] = Field(default_factory=list)
