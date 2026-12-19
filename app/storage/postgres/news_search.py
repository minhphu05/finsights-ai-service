"""Read-only access to the news chunk table filled by the ingestion job.

The async functions serve the evaluation; `nearest_chunk_texts` serves the agent's
`search_news_content` tool.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime
from typing import LiteralString

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector, register_vector_async
from psycopg import AsyncConnection
from sqlalchemy.engine import make_url

_PERIOD = """
    FROM public.news_article_chunks
    WHERE embedding_model = %(model)s
      AND published_at >= %(start)s AND published_at < %(end)s
"""

HAS_CHUNKS_SQL = f"SELECT EXISTS (SELECT 1 {_PERIOD})"

LOAD_SQL = f"SELECT id, article_uid, text, published_at {_PERIOD} ORDER BY id"

# `+ 0` keeps the HNSW index out on purpose, so every chunk of the period is compared: an
# index scan with a date filter can return fewer rows than asked and distort an evaluation.
NEAREST_SQL = f"""
    SELECT id, 1 - (embedding <=> %(vector)s) AS similarity {_PERIOD}
    ORDER BY (embedding <=> %(vector)s) + 0, id
    LIMIT %(limit)s
"""


# The same exact scan as NEAREST_SQL, so the agent gets the chunks the evaluation measured,
# with the text and article of each; either bound of the period may be left open.
NEAREST_TEXT_SQL = """
    SELECT article_uid, text, 1 - (embedding <=> %(vector)s) AS similarity
    FROM public.news_article_chunks
    WHERE embedding_model = %(model)s
      AND (%(start)s::timestamptz IS NULL OR published_at >= %(start)s::timestamptz)
      AND (%(end)s::timestamptz IS NULL OR published_at < %(end)s::timestamptz)
    ORDER BY (embedding <=> %(vector)s) + 0, id
    LIMIT %(limit)s
"""

# Newest article that has vectors: the embedding job runs after ingestion, so it may lag
# the MySQL news table.
LATEST_SQL = """
    SELECT MAX(published_at) FROM public.news_article_chunks
    WHERE embedding_model = %(model)s
"""


def _conninfo(dsn: str | None, database: str | None = None) -> str:
    """Connection string from POSTGRES_RAG_DSN and POSTGRES_EMBEDDINGS_PASSWORD;
    `database` replaces the one named in the DSN."""
    raw_dsn = dsn or os.getenv("POSTGRES_RAG_DSN", "").strip()
    if not raw_dsn:
        raise RuntimeError("POSTGRES_RAG_DSN is required for vector search")
    url = make_url(raw_dsn)
    password = os.getenv("POSTGRES_EMBEDDINGS_PASSWORD", "")
    if password and not url.password:
        url = url.set(password=password)
    url = url.set(drivername="postgresql")
    if database:
        url = url.set(database=database)
    return url.render_as_string(hide_password=False)


async def connect(
    dsn: str | None = None, *, database: str | None = None
) -> AsyncConnection:
    """A read-only connection from POSTGRES_RAG_DSN and POSTGRES_EMBEDDINGS_PASSWORD.

    psycopg needs a selector event loop, which is not the Windows default.
    """
    connection = await AsyncConnection.connect(
        _conninfo(dsn, database),
        autocommit=True,
        connect_timeout=10,
    )
    await connection.set_read_only(True)
    await register_vector_async(connection)
    return connection


async def _fetch(
    connection: AsyncConnection, query: LiteralString, params: dict
) -> list[tuple]:
    async with connection.cursor() as cursor:
        await cursor.execute(query, params)
        return await cursor.fetchall()


async def has_chunks(
    connection: AsyncConnection, model: str, start: datetime, end: datetime
) -> bool:
    """Whether `model` has any vector for articles published in [start, end)."""
    params = {"model": model, "start": start, "end": end}
    return bool((await _fetch(connection, HAS_CHUNKS_SQL, params))[0][0])


async def load_chunks(
    connection: AsyncConnection, model: str, start: datetime, end: datetime
) -> list[tuple[int, str, str, datetime]]:
    """(id, article_uid, text, published_at) of `model`'s chunks in [start, end)."""
    params = {"model": model, "start": start, "end": end}
    return await _fetch(connection, LOAD_SQL, params)


async def nearest_chunks(
    connection: AsyncConnection,
    vector: Sequence[float],
    *,
    model: str,
    start: datetime,
    end: datetime,
    limit: int,
) -> list[tuple[int, float]]:
    """(id, cosine similarity) of the chunks in [start, end) closest to `vector`."""
    params = {
        "vector": Vector(list(vector)),
        "model": model,
        "start": start,
        "end": end,
        "limit": limit,
    }
    return await _fetch(connection, NEAREST_SQL, params)


def nearest_chunk_texts(
    vector: Sequence[float],
    *,
    model: str,
    start: datetime | None,
    end: datetime | None,
    limit: int,
    dsn: str | None = None,
    database: str | None = None,
) -> tuple[list[tuple[str, str, float]], datetime | None]:
    """((article_uid, text, cosine similarity) of the `limit` chunks in [start, end) closest
    to `vector`, newest chunk publication time of `model`).

    Synchronous on purpose: callers run it in a thread (asyncio.to_thread), so it works on
    any event loop, including the Windows default that async psycopg cannot use.
    """
    params = {
        "vector": Vector(list(vector)),
        "model": model,
        "start": start,
        "end": end,
        "limit": limit,
    }
    with psycopg.connect(
        _conninfo(dsn, database), autocommit=True, connect_timeout=10
    ) as connection:
        # `connection.read_only` does not apply in autocommit mode: set the session GUC.
        connection.execute("SET default_transaction_read_only TO true")
        register_vector(connection)
        rows = connection.execute(NEAREST_TEXT_SQL, params).fetchall()
        latest = connection.execute(LATEST_SQL, {"model": model}).fetchone()
    return [(uid, text, float(sim)) for uid, text, sim in rows], (
        latest[0] if latest else None
    )
