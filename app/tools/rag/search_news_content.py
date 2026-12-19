"""search_news_content: find news by what the article body says (the `gate10` strategy).

The pipeline is the one the retrieval evaluation measured as `gate10` (evals/runners), so its
numbers hold here:

1. embed the question (input_type "query");
2. take the `POOL` stored chunks closest to it in pgvector, within the period;
3. Voyage reranks them: it reads question and chunk together, its score replaces similarity;
4. articles rank by their best chunk, `TOP_K` of them, each with its `PER_ARTICLE` best chunks;
5. Jev asks of each of those chunks whether it answers the question and drops those under
   `GATE`, then every article left with none. It only removes, never adds.

The tool then keeps the first `limit` published articles and adds what the model cites
(title, publisher, link, tickers) from MySQL. If Jev fails, the reranked list is returned as
it is (the `rerank80` strategy): the verifier still rejects any figure without a source.
"""

import asyncio
import heapq
import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
from langchain_core.tools import tool
from sqlalchemy.exc import SQLAlchemyError

from app.integrations.embeddings.online import EmbeddingError, embed
from app.integrations.jev import client as jev
from app.integrations.providers import ProviderConfigError, get_provider
from app.integrations.rerank import rerank
from app.schemas.news import VN_TZ, NewsArticle, NewsContentSearchInput
from app.storage.mysql.engine import fetch_all
from app.storage.postgres.news_search import nearest_chunk_texts
from app.tools.sql.search_news import (
    _fetch_matches,
    article_for_model,
    vn_day_start_utc,
)

logger = logging.getLogger(__name__)

# Fixed with the strategy: GATE was tuned for this pool, depth and Jev version (jev.MODEL).
POOL = 80
TOP_K = 10
PER_ARTICLE = 2
GATE = 0.1

# Every stored chunk opens with this line (app/rag/chunking/news_backfill.py).
_TITLE_PREFIX = "Tiêu đề: "

# (article_uid, its passages best first), best article first.
Picked = list[tuple[str, list[str]]]


def _period(args: NewsContentSearchInput) -> tuple[datetime | None, datetime | None]:
    """The Vietnam days asked for as [start, end) in UTC; an open side stays None."""
    start = (
        vn_day_start_utc(args.date_from).replace(tzinfo=UTC) if args.date_from else None
    )
    end = (
        vn_day_start_utc(args.date_to + timedelta(days=1)).replace(tzinfo=UTC)
        if args.date_to
        else None
    )
    return start, end


def pick_articles(
    chunks: Sequence[tuple[str, str, float]], ranked: Sequence[tuple[int, float]]
) -> Picked:
    """Group reranked chunks by article: `TOP_K` articles by their best chunk, each with
    its `PER_ARTICLE` best chunks. `ranked` holds (index into `chunks`, relevance)."""
    scored: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for index, relevance in ranked:
        scored[chunks[index][0]].append((relevance, index))
    best = heapq.nlargest(TOP_K, ((max(v)[0], uid) for uid, v in scored.items()))
    return [
        (uid, [chunks[i][1] for _, i in heapq.nlargest(PER_ARTICLE, scored[uid])])
        for _, uid in best
    ]


async def gate(query: str, picked: Picked) -> Picked:
    """Drop the passages Jev scores under `GATE`, then the articles left with none."""
    passages = [p for _, found in picked for p in found]
    if not passages:
        return picked
    try:
        verdicts = await jev.rerank_pointwise(query, passages)
    except jev.JevError as exc:
        logger.warning("Jev gate unavailable, returning ungated chunks: %s", exc)
        return picked
    relevance = dict(verdicts.ranked)
    kept: Picked = []
    at = 0
    for uid, found in picked:
        passing = [p for n, p in enumerate(found, start=at) if relevance[n] >= GATE]
        at += len(found)
        if passing:
            kept.append((uid, passing))
    return kept


async def _published(uids: Sequence[str]) -> dict[str, NewsArticle]:
    """The published articles among `uids`, by uid; a removed article is left out."""
    if not uids:
        return {}
    names = [f"u{i}" for i in range(len(uids))]
    rows = await fetch_all(
        "SELECT a.id AS article_id, a.article_uid, a.title, a.summary, a.published_at, "
        "p.name AS publisher, a.canonical_url AS url, a.content_rights "
        "FROM news_articles a JOIN news_publishers p ON p.id = a.publisher_id "
        "WHERE a.article_status = 'published' "
        f"AND a.article_uid IN ({', '.join(':' + n for n in names)})",
        dict(zip(names, uids, strict=True)),
    )
    matches = await _fetch_matches([row["article_id"] for row in rows])
    return {
        row["article_uid"]: NewsArticle(
            article_uid=row["article_uid"],
            title=row["title"],
            summary=row["summary"],
            published_at=row["published_at"],
            publisher=row["publisher"],
            url=row["url"],
            content_rights=row["content_rights"],
            symbols=matches.get(row["article_id"], []),
        )
        for row in rows
    }


def passage_for_model(text: str) -> str:
    """A chunk without its title line: the article's title is given once beside it."""
    if text.startswith(_TITLE_PREFIX):
        rest = text.partition("\n")[2].strip()
        return rest or text
    return text


def data_as_of(latest: datetime | None, date_to: date | None) -> str | None:
    """Newest article with vectors, in Vietnam time; None when the period asked about ended
    before that day (it is complete), as for search_news."""
    if latest is None:
        return None
    if latest.tzinfo is None:
        latest = latest.replace(tzinfo=UTC)
    latest = latest.astimezone(VN_TZ)
    if date_to is not None and date_to < latest.date():
        return None
    return latest.isoformat()


async def search_news_content(args: NewsContentSearchInput) -> dict[str, Any]:
    provider = get_provider("embedding")
    embedded = await embed([args.query], "query", provider=provider)
    start, end = _period(args)
    chunks, latest = await asyncio.to_thread(
        nearest_chunk_texts,
        embedded.vectors[0],
        model=provider.model,
        start=start,
        end=end,
        limit=POOL,
        database=provider.database,
    )
    picked: Picked = []
    if chunks:
        reranked = await rerank(args.query, [text for _, text, _ in chunks])
        picked = await gate(args.query, pick_articles(chunks, reranked.ranked))

    published = await _published([uid for uid, _ in picked])
    articles: list[dict[str, Any]] = []
    for uid, passages in picked:
        article = published.get(uid)
        if article is None:
            continue
        view = article_for_model(article)
        # The passages say more than the summary, and the tool result is most of a turn.
        view.pop("summary", None)
        view["passages"] = [passage_for_model(p) for p in passages]
        articles.append(view)
        if len(articles) == args.limit:
            break
    return {"articles": articles, "data_as_of": data_as_of(latest, args.date_to)}


@tool("search_news_content", args_schema=NewsContentSearchInput)
async def search_news_content_tool(
    query: str,
    date_from: Any = None,
    date_to: Any = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Search Vietnamese financial news by what the article text says, best match first.

    Use for questions whose answer sits in the body of an article: a figure, a statement,
    an event detail (e.g. 'Lợi nhuận quý 3 của FPT là bao nhiêu?'). Returns, per article,
    its title, publisher, link (url), tickers and `passages`: the excerpts of the article
    text that answer the question. Cite the url of the article a passage comes from.
    """
    args = NewsContentSearchInput(
        query=query, date_from=date_from, date_to=date_to, limit=limit
    )
    try:
        return await search_news_content(args)
    except (
        EmbeddingError,
        ProviderConfigError,
        psycopg.Error,
        SQLAlchemyError,
        RuntimeError,
    ):
        # Never leak DSN/host/key details to the model; give it something it can act on.
        logger.exception("search_news_content failed")
        return {
            "error": "Article text search is temporarily unavailable; use search_news.",
            "articles": [],
        }
