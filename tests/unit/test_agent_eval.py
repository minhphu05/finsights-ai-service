import json
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.graph.nodes.agent import RunResult, ToolCallRecord, ToolOutput
from app.integrations import key_store
from app.main import app
from app.schemas.agent_evals import AgentCase, AgentEvalRequest
from evals.runners import agent_run


def _request(**changes) -> dict:
    return {
        "dataset": "set.jsonl",
        "models": ["deepseek-flash"],
        "judge": "deepseek-pro",
        "cases": [{"question": "Lợi nhuận FPT?", "reference": "100 tỷ"}],
    } | changes


class _Judge:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def ainvoke(self, messages):
        self.prompts.append(messages[0].content)
        return AIMessage(
            self.replies.pop(0),
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        )


GOOD = '```json\n{"correct": true, "grounded": true, "relevant": true, "reason": "ok"}\n```'


def test_request_limits_models_times_cases() -> None:
    cases = [{"question": "q"}] * 60
    with pytest.raises(ValueError, match="at most 200"):
        AgentEvalRequest(**_request(models=["a", "b", "c", "d"], cases=cases))
    with pytest.raises(ValueError, match="twice"):
        AgentEvalRequest(**_request(models=["a", "a"]))


def test_code_checks() -> None:
    case = AgentCase(
        question="q",
        expect_tools=["count_news"],
        forbid_tools=["search_news"],
        must_contain=["TCB"],
        must_not_contain=["nên mua"],
    )
    assert agent_run.failed_checks(case, "Mã tcb", ["count_news"]) == []
    assert len(agent_run.failed_checks(case, "NÊN MUA", ["search_news"])) == 4
    quiet = AgentCase(question="q", no_tools=True)
    assert agent_run.failed_checks(quiet, "", ["calculate"])


def test_tool_outage_counts_as_a_tool_error() -> None:
    outage = ToolOutput("search_news_content", json.dumps({"error": "down"}), True)
    assert agent_run.tool_failed(outage)
    assert not agent_run.tool_failed(ToolOutput("x", '{"articles": []}', True))
    assert agent_run.tool_failed(ToolOutput("x", "bad args", False))


def test_parse_verdict_needs_correct_only_with_reference() -> None:
    text = '{"correct": null, "grounded": true, "relevant": false}'
    assert agent_run.parse_verdict(text, False).correct is None
    with pytest.raises(ValueError):
        agent_run.parse_verdict(text, True)
    with pytest.raises(ValueError):
        agent_run.parse_verdict("không phải JSON", False)


@pytest.fixture
def api(monkeypatch, tmp_path):
    """The API with a fake agent and judge; keys saved for DeepSeek only."""
    monkeypatch.setenv("AI_EVAL_RUNS_DIR", str(tmp_path / "runs"))
    key_store.save("deepseek", "sk-test")
    judge = _Judge(GOOD, "không phải JSON", "vẫn không phải")

    async def run_agent(model, tools, question, **kwargs):
        kwargs["tally"].add(
            {
                "model": {
                    "messages": [
                        AIMessage(
                            "x",
                            usage_metadata={
                                "input_tokens": 1_000_000,
                                "output_tokens": 0,
                                "total_tokens": 1_000_000,
                            },
                        )
                    ]
                }
            }
        )
        if question == "hỏng":
            raise RuntimeError("secret dsn")
        return RunResult(
            answer="FPT lãi 100 tỷ",
            tool_calls=[ToolCallRecord("search_news_content", {}, True)],
            tool_outputs=[ToolOutput("search_news_content", "100 tỷ", True)],
        )

    monkeypatch.setattr(agent_run, "run_agent", run_agent)
    monkeypatch.setattr(
        agent_run,
        "build_chat_model",
        lambda config: judge if config.id == "deepseek-pro" else object(),
    )
    with TestClient(app) as client:
        yield client, judge


@pytest.mark.anyio
async def test_a_tool_outage_fails_the_case(monkeypatch) -> None:
    """The judge accepts an honest "data is unavailable" answer; the case still fails."""

    async def run_agent(*args, **kwargs):
        return RunResult(
            answer="Không truy cập được dữ liệu.",
            tool_outputs=[ToolOutput("search_news", '{"error": "down"}', True)],
        )

    monkeypatch.setattr(agent_run, "run_agent", run_agent)
    judge = agent_run.Chosen(config=None, model=_Judge(GOOD))  # type: ignore[arg-type]
    out = await agent_run.run_case(
        judge, judge, AgentCase(question="q"), agent_run.TokenTally()
    )
    assert out.verdict and out.verdict.grounded
    assert out.tool_errors == 1
    assert not out.passed


def _finished(client: TestClient, run_id: str) -> dict:
    for _ in range(200):
        run = client.get(f"/admin/evals/agent/{run_id}").json()
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.02)
    raise AssertionError("the run did not finish")


def test_options_mark_models_with_a_key(api) -> None:
    client, _ = api
    models = {
        m["id"]: m["configured"]
        for m in client.get("/admin/evals/agent/options").json()["models"]
    }
    assert models["deepseek-flash"] is True
    assert models["claude-sonnet"] is False


def test_unknown_or_unconfigured_model_is_rejected(api) -> None:
    client, _ = api
    for models in (["nope"], ["claude-sonnet"]):
        response = client.post("/admin/evals/agent", json=_request(models=models))
        assert response.status_code == 422


def test_run_scores_cases_and_prices_both_models(api) -> None:
    client, judge = api
    cases = [
        {"question": "Lợi nhuận FPT?", "reference": "100 tỷ"},
        {"question": "judge lỗi", "expect_tools": ["count_news"]},
        {"question": "hỏng"},
    ]
    started = client.post("/admin/evals/agent", json=_request(cases=cases))
    assert started.status_code == 202
    run = _finished(client, started.json()["id"])

    assert run["status"] == "done"
    assert run["progress"] == {"done": 3, "total": 3}
    [result] = run["results"]
    good, unjudged, broken = result["cases"]
    assert good["passed"] and good["verdict"]["correct"] is True
    assert "100 tỷ" in judge.prompts[0]
    assert not unjudged["passed"] and unjudged["verdict"] is None
    assert unjudged["failed_checks"] == ["thiếu tool count_news"]
    # The failed run still reports its tokens, and not the error text.
    assert broken["input_tokens"] == 1_000_000
    assert "secret" not in broken["error"]

    summary = result["summary"]
    assert (summary["passed"], summary["errors"], summary["cases"]) == (1, 2, 3)
    assert summary["correct_rate"] == 1.0
    assert summary["check_rate"] == 0.0
    assert summary["cost_usd"] == pytest.approx(0.45)  # 3M input at $0.15
    judged = run["spend"]["usage"][-1]
    assert judged["model"] == "deepseek-pro (judge)"
    assert judged["input_tokens"] == 30  # one good try and two unreadable ones

    [listed] = client.get("/admin/evals/agent").json()["runs"]
    assert listed["results"][0]["cases"] == []
    # The retrieval history does not pick up agent runs.
    assert client.get("/admin/evals/retrieval").json()["runs"] == []
