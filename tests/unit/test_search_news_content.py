from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from app.integrations.embeddings.online import EmbeddingError, Embeddings
from app.integrations.jev import client as jev
from app.integrations.rerank import Reranked
from app.schemas.news import NewsContentSearchInput
from app.tools.rag import search_news_content as mod


def chunk(uid: str, n: int) -> tuple[str, str, float]:
    return (uid, f"Tiêu đề: Bài {uid}\n\n{uid} đoạn {n}", 0.5)


def test_tool_schema_exposes_name_and_descriptions() -> None:
    tool = mod.search_news_content_tool
    assert tool.name == "search_news_content"
    assert set(tool.args) == {"query", "date_from", "date_to", "limit"}
    assert all("description" in p for p in tool.args.values())


def test_input_defaults_and_limits() -> None:
    assert NewsContentSearchInput(query="lãi suất").limit == 5
    with pytest.raises(ValueError):
        NewsContentSearchInput(query="lãi suất", limit=11)
    with pytest.raises(ValueError):
        NewsContentSearchInput(
            query="lãi suất", date_from=date(2026, 2, 1), date_to=date(2026, 1, 1)
        )


def test_pick_articles_ranks_by_best_chunk_and_keeps_two_per_article() -> None:
    chunks = [chunk("a", 0), chunk("a", 1), chunk("a", 2), chunk("b", 0)]
    # (index, relevance): b's only chunk beats a's best.
    ranked = [(3, 0.9), (1, 0.8), (0, 0.3), (2, 0.6)]
    picked = mod.pick_articles(chunks, ranked)
    assert [uid for uid, _ in picked] == ["b", "a"]
    assert picked[1][1] == [chunks[1][1], chunks[2][1]]  # best two, best first


def test_pick_articles_keeps_top_k_articles() -> None:
    chunks = [chunk(f"u{i}", 0) for i in range(15)]
    ranked = [(i, 1 - i / 100) for i in range(15)]
    picked = mod.pick_articles(chunks, ranked)
    assert [uid for uid, _ in picked] == [f"u{i}" for i in range(mod.TOP_K)]


@pytest.mark.anyio
async def test_gate_drops_passages_under_threshold_then_empty_articles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = {"a1": 0.05, "a2": 0.1, "b1": 0.09}

    async def judge(query: str, passages: list[str], **_: Any) -> Reranked:
        return Reranked([(i, scores[p]) for i, p in enumerate(passages)], 0)

    monkeypatch.setattr(jev, "rerank_pointwise", judge)
    kept = await mod.gate("q", [("a", ["a1", "a2"]), ("b", ["b1"])])
    # 0.1 itself passes; b has nothing left and goes.
    assert kept == [("a", ["a2"])]


@pytest.mark.anyio
async def test_gate_failure_returns_reranked_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def down(query: str, passages: list[str], **_: Any) -> Reranked:
        raise jev.JevError("Jev API 503")

    monkeypatch.setattr(jev, "rerank_pointwise", down)
    picked = [("a", ["a1"])]
    assert await mod.gate("q", picked) == picked


def test_passage_drops_title_line() -> None:
    assert mod.passage_for_model("Tiêu đề: T\n\nNội dung") == "Nội dung"
    assert mod.passage_for_model("Không tiêu đề") == "Không tiêu đề"


def test_data_as_of_in_vietnam_time_and_none_for_complete_period() -> None:
    latest = datetime(2026, 5, 1, 20, 0, tzinfo=UTC)  # 2 May 03:00 in Vietnam
    assert mod.data_as_of(latest, None) == "2026-05-02T03:00:00+07:00"
    assert mod.data_as_of(latest, date(2026, 5, 2)) is not None
    assert mod.data_as_of(latest, date(2026, 5, 1)) is None
    assert mod.data_as_of(None, None) is None


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fakes for every outside call; `seen` records what each received."""
    seen: dict[str, Any] = {}
    # c (removed from MySQL) ranks first, then a, b, d.
    chunks = [chunk("c", 0), chunk("a", 0), chunk("b", 0), chunk("d", 0)]

    async def fake_embed(texts: list[str], input_type: str, **_: Any) -> Embeddings:
        seen["embed"] = (texts, input_type)
        return Embeddings([[0.1, 0.2]], 3)

    def fake_nearest(vector: list[float], **kwargs: Any) -> tuple[list, datetime]:
        seen["nearest"] = kwargs
        return chunks, datetime(2026, 5, 1, 1, 0, tzinfo=UTC)

    async def fake_rerank(query: str, documents: list[str], **_: Any) -> Reranked:
        seen["rerank"] = documents
        return Reranked([(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6)], 10)

    async def fake_judge(query: str, passages: list[str], **_: Any) -> Reranked:
        return Reranked([(i, 0.5) for i in range(len(passages))], 0)

    async def fake_fetch_all(sql: str, params: dict[str, Any]) -> list[dict]:
        seen["mysql"] = params
        return [
            {
                "article_id": i,
                "article_uid": uid,
                "title": f"Bài {uid}",
                "summary": "tóm tắt",
                "published_at": datetime(2026, 4, 30, 1, 0),
                "publisher": "CafeF",
                "url": f"https://example.com/{uid}",
                "content_rights": "link_only",
            }
            for i, uid in enumerate(params.values())
            if uid != "c"
        ]

    async def fake_matches(ids: list[int]) -> dict:
        return {}

    monkeypatch.setattr(
        mod,
        "get_provider",
        lambda kind: SimpleNamespace(model="voyage-x", database="db-x"),
    )
    monkeypatch.setattr(mod, "embed", fake_embed)
    monkeypatch.setattr(mod, "nearest_chunk_texts", fake_nearest)
    monkeypatch.setattr(mod, "rerank", fake_rerank)
    monkeypatch.setattr(jev, "rerank_pointwise", fake_judge)
    monkeypatch.setattr(mod, "fetch_all", fake_fetch_all)
    monkeypatch.setattr(mod, "_fetch_matches", fake_matches)
    return seen


@pytest.mark.anyio
async def test_pipeline_runs_gate10_and_cuts_to_limit_after_skipping_removed(
    pipeline: dict[str, Any],
) -> None:
    out = await mod.search_news_content(
        NewsContentSearchInput(
            query="Lợi nhuận FPT?",
            date_from=date(2026, 4, 1),
            date_to=date(2026, 4, 30),
            limit=2,
        )
    )
    assert pipeline["embed"] == (["Lợi nhuận FPT?"], "query")
    nearest = pipeline["nearest"]
    assert nearest["limit"] == mod.POOL and nearest["model"] == "voyage-x"
    assert nearest["database"] == "db-x"
    # Vietnam days -> UTC bounds, end exclusive.
    assert nearest["start"] == datetime(2026, 3, 31, 17, 0, tzinfo=UTC)
    assert nearest["end"] == datetime(2026, 4, 30, 17, 0, tzinfo=UTC)
    # The reranker reads whole chunks, title line included.
    assert len(pipeline["rerank"]) == 4
    assert pipeline["rerank"][0].startswith("Tiêu đề: ")

    # c is no longer published: skipped, and the limit still fills with a, b.
    assert [a["url"] for a in out["articles"]] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    first = out["articles"][0]
    assert first["passages"] == ["a đoạn 0"]
    assert "summary" not in first
    assert first["published_at"] == "2026-04-30T08:00:00+07:00"
    # The period ended before the newest vector's day: data is complete.
    assert out["data_as_of"] is None


@pytest.mark.anyio
async def test_no_chunks_skips_rerank(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mod, "nearest_chunk_texts", lambda vector, **_: ([], None))
    out = await mod.search_news_content(NewsContentSearchInput(query="không có gì"))
    assert out == {"articles": [], "data_as_of": None}
    assert "rerank" not in pipeline


@pytest.mark.anyio
async def test_provider_failure_returns_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(args: NewsContentSearchInput) -> dict[str, Any]:
        raise EmbeddingError("Embedding API 401: key sk-secret rejected")

    monkeypatch.setattr(mod, "search_news_content", boom)
    out = await mod.search_news_content_tool.ainvoke({"query": "lãi suất"})
    assert out["articles"] == []
    assert "search_news" in out["error"]
    assert "sk-secret" not in str(out)
