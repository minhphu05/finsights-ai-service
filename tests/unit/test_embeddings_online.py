import json
from typing import Any

import httpx
import pytest

from app.integrations import key_store
from app.integrations.embeddings import online as mod
from app.integrations.providers import get_registry

KEY = "pa-secret-key-for-tests"


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    key_store.save("voyage", KEY)
    monkeypatch.setattr(mod.asyncio, "sleep", _no_sleep)
    # These tests exercise the Voyage dialect, whatever models.yaml picks as default.
    voyage = next(p for p in get_registry().providers if p.id == "voyage-3-large")
    monkeypatch.setattr(mod, "get_provider", lambda kind: voyage)


async def _no_sleep(seconds: float) -> None:
    return None


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _ok(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    # Out of order on purpose: results must follow `index`, not response order.
    data = [
        {"object": "embedding", "embedding": [float(i), 1.0], "index": i}
        for i in reversed(range(len(texts)))
    ]
    return httpx.Response(
        200, json={"data": data, "usage": {"total_tokens": 3 * len(texts)}}
    )


def test_batches_respect_text_and_token_limits() -> None:
    assert [len(b) for b in mod.batches(["a"] * 300)] == [128, 128, 44]
    long = "x" * int(mod.MAX_TOKENS_PER_BATCH * mod.CHARS_PER_TOKEN * 0.6)
    assert [len(b) for b in mod.batches([long, long, long])] == [1, 1, 1]
    assert mod.batches([]) == []


@pytest.mark.anyio
async def test_embeds_in_order_across_batches() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        return _ok(request)

    result = await mod.embed(["t"] * 130, "document", client=_client(handler))

    assert len(result.vectors) == 130 and result.tokens == 390
    assert result.vectors[0] == [0.0, 1.0] and result.vectors[129] == [1.0, 1.0]
    assert [len(b["input"]) for b in seen] == [128, 2]
    assert seen[0]["input_type"] == "document" and seen[0]["model"] == "voyage-3-large"


@pytest.mark.anyio
async def test_rate_limit_is_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return (
            httpx.Response(429, json={"detail": "slow down"})
            if calls < 3
            else _ok(request)
        )

    result = await mod.embed(["q"], "query", client=_client(handler))
    assert calls == 3 and len(result.vectors) == 1


@pytest.mark.anyio
async def test_client_error_is_not_retried_and_hides_the_key() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"detail": "bad input"})

    with pytest.raises(mod.EmbeddingError) as err:
        await mod.embed(["q"], "query", client=_client(handler))
    assert calls == 1
    assert "400" in str(err.value) and KEY not in str(err.value)


@pytest.mark.anyio
async def test_missing_key_fails_before_any_request(monkeypatch) -> None:
    key_store.delete("voyage")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(mod.EmbeddingError, match="no API key saved"):
        await mod.embed(["q"], "query", client=_client(handler))


def _cloudflare(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.integrations.providers import ProviderConfig

    provider = ProviderConfig(
        id="bge-m3",
        kind="embedding",
        dialect="cloudflare",
        model="@cf/baai/bge-m3",
        url="https://cf.test/accounts/{account_id}/ai/run/{model}",
        api_key_ref="key:cf_token",
        account_id_ref="key:cf_account",
    )
    key_store.save("cf_token", KEY)
    key_store.save("cf_account", "acc-1")
    monkeypatch.setattr(mod, "get_provider", lambda kind: provider)


@pytest.mark.anyio
async def test_cloudflare_dialect_uses_its_url_body_and_batch_size(monkeypatch) -> None:
    _cloudflare(monkeypatch)
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        vectors = [[float(i), 1.0] for i in range(len(body["text"]))]
        return httpx.Response(200, json={"success": True, "result": {"data": vectors}})

    result = await mod.embed(["t"] * 70, "document", client=_client(handler))

    assert len(result.vectors) == 70 and result.tokens == 0
    assert [len(b["text"]) for _, b in seen] == [64, 6]
    assert seen[0][0] == "https://cf.test/accounts/acc-1/ai/run/@cf/baai/bge-m3"
    assert "model" not in seen[0][1] and "input_type" not in seen[0][1]


@pytest.mark.anyio
async def test_cloudflare_missing_account_id_fails_before_any_request(
    monkeypatch,
) -> None:
    _cloudflare(monkeypatch)
    key_store.delete("cf_account")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(mod.EmbeddingError, match="cf_account"):
        await mod.embed(["q"], "query", client=_client(handler))


@pytest.mark.anyio
async def test_ollama_dialect_does_not_send_auth_and_accepts_no_usage(
    monkeypatch,
) -> None:
    from app.integrations.providers import ProviderConfig

    provider = ProviderConfig(
        id="qwen3-embedding:0.6b",
        kind="embedding",
        dialect="ollama",
        model="qwen3-embedding:0.6b",
        url="http://ollama.test/v1/embeddings",
        database="finsights_embeddings_qwen",
        dimensions=1024,
    )
    monkeypatch.setattr(mod, "get_provider", lambda kind: provider)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(i), 1.0]}
                    for i, _ in enumerate(body["input"])
                ]
            },
        )

    result = await mod.embed(["a", "b"], "query", client=_client(handler))
    assert seen == [{"model": "qwen3-embedding:0.6b", "input": ["a", "b"]}]
    assert result.vectors == [[0.0, 1.0], [1.0, 1.0]]
    assert result.tokens == 0


def test_an_embedding_model_needs_a_dialect_and_cloudflare_an_account() -> None:
    from app.integrations.providers import ProviderConfig

    base: dict[str, Any] = {
        "id": "m",
        "kind": "embedding",
        "model": "m",
        "url": "u",
        "api_key_ref": "key:k",
    }
    with pytest.raises(ValueError, match="needs a dialect"):
        ProviderConfig(**base)
    with pytest.raises(ValueError, match="account_id_ref"):
        ProviderConfig(**base, dialect="cloudflare")
