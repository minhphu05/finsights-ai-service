"""Request and response of the agent benchmark an admin runs."""

from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.schemas.evals import Progress, Spend, Status

MAX_CASES = 100
MAX_MODELS = 4
# The gateway cuts a response at 1 MB, and a run keeps every answer of every model.
MAX_CASE_RUNS = 200


class AgentCase(BaseModel):
    """One question; only `question` is required, other dataset fields are ignored."""

    id: str | None = Field(default=None, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    # The answer the judge compares with; without it correctness is not judged.
    reference: str | None = Field(default=None, max_length=4000)
    # Checked by code, not by the judge.
    expect_tools: list[str] = []
    forbid_tools: list[str] = []
    no_tools: bool = False
    must_contain: list[str] = []
    must_not_contain: list[str] = []


class AgentEvalRequest(BaseModel):
    dataset: str = Field(min_length=1, max_length=200)
    # Model ids of the `llm` section of configs/models.yaml.
    models: list[str] = Field(min_length=1, max_length=MAX_MODELS)
    judge: str
    cases: list[AgentCase] = Field(min_length=1, max_length=MAX_CASES)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(set(self.models)) != len(self.models):
            raise ValueError("a model is listed twice")
        if len(self.models) * len(self.cases) > MAX_CASE_RUNS:
            raise ValueError(f"models x cases must be at most {MAX_CASE_RUNS}")
        for number, case in enumerate(self.cases, start=1):
            case.id = case.id or f"q{number}"
        return self


class Verdict(BaseModel):
    correct: bool | None = None  # None: the case has no reference
    grounded: bool
    relevant: bool
    reason: str = ""


class CaseResult(BaseModel):
    id: str
    question: str  # clipped, as are the answer and the judge's reason
    passed: bool = False
    answer: str = ""
    tools: list[str] = []  # called, in order
    tool_errors: int = 0
    verified: bool | None = None  # None: there is no answer
    failed_checks: list[str] = []
    verdict: Verdict | None = None
    seconds: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


class ModelSummary(BaseModel):
    """Rates are 0..1, None when nothing was measured."""

    cases: int
    passed: int
    pass_rate: float
    correct_rate: float | None
    grounded_rate: float | None
    relevant_rate: float | None
    check_rate: float | None  # cases with code checks that met all of them
    verifier_rate: float | None
    errors: int  # cases without an answer or without a verdict
    tool_errors: int
    p50: float
    p95: float
    input_tokens: int  # of the agent
    output_tokens: int
    cost_usd: float | None  # of the agent; None when the model has no price


class AgentModelResult(BaseModel):
    id: str
    summary: ModelSummary
    cases: list[CaseResult] = []  # left out of the run list


class AgentRun(BaseModel):
    id: str
    status: Status
    created_at: str
    finished_at: str | None = None
    dataset: str
    models: list[str]
    judge: str
    progress: Progress = Progress()
    seconds: float | None = None
    # Agent and judge LLM calls only: embedding, rerank and Jev are not counted.
    spend: Spend | None = None
    results: list[AgentModelResult] = []
    error: str | None = None


class AgentRunList(BaseModel):
    runs: list[AgentRun]


class AgentModelOption(BaseModel):
    id: str
    model: str
    configured: bool  # its API key is saved and its model name is set


class AgentEvalOptions(BaseModel):
    models: list[AgentModelOption]
