"""Embedding providers: Gemini's native API, the factory, and width checking.

Gemini is the deployment target, so its request/response shape is pinned here:
wrong task types or a wrong endpoint are silent quality bugs, not errors.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.llm.client import LLMError
from app.llm.embedding import (
    DOCUMENT_TASK,
    QUERY_TASK,
    GeminiEmbedder,
    LiteLLMEmbedder,
    build_embedder,
)

GEMINI_BASE = "https://generativelanguage.googleapis.com"
MODEL = "gemini-embedding-001"
BATCH_URL = f"{GEMINI_BASE}/v1beta/models/{MODEL}:batchEmbedContents"


def gemini_response(count: int, dim: int) -> dict[str, object]:
    return {"embeddings": [{"values": [0.01 * i] * dim} for i in range(count)]}


@respx.mock
async def test_gemini_documents_use_the_document_task_type() -> None:
    route = respx.post(BATCH_URL).mock(
        return_value=httpx.Response(200, json=gemini_response(2, 3072))
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="gem-key", dimension=3072)

    vectors = await embedder.embed_documents(["alpha", "beta"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 3072
    body = json.loads(route.calls.last.request.content)
    assert [request["taskType"] for request in body["requests"]] == [
        DOCUMENT_TASK,
        DOCUMENT_TASK,
    ]
    assert body["requests"][0]["content"]["parts"][0]["text"] == "alpha"


@respx.mock
async def test_gemini_queries_use_the_query_task_type() -> None:
    """Documents and queries are embedded differently; mixing them hurts recall."""
    route = respx.post(BATCH_URL).mock(
        return_value=httpx.Response(200, json=gemini_response(1, 3072))
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="gem-key", dimension=3072)

    vector = await embedder.embed_query("when is the mentor available?")

    assert len(vector) == 3072
    body = json.loads(route.calls.last.request.content)
    assert body["requests"][0]["taskType"] == QUERY_TASK


@respx.mock
async def test_gemini_sends_the_key_in_a_header_not_the_url() -> None:
    """A key in the query string ends up in access logs."""
    route = respx.post(BATCH_URL).mock(
        return_value=httpx.Response(200, json=gemini_response(1, 3072))
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="secret-key", dimension=3072)

    await embedder.embed(["x"])

    request = route.calls.last.request
    assert request.headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(request.url)


@respx.mock
async def test_gemini_rejects_a_wrong_width() -> None:
    respx.post(BATCH_URL).mock(
        return_value=httpx.Response(200, json=gemini_response(1, 768))
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="k", dimension=3072)
    with pytest.raises(LLMError, match="768"):
        await embedder.embed(["x"])


@respx.mock
async def test_gemini_error_reports_status_only_never_the_prompt() -> None:
    respx.post(BATCH_URL).mock(
        return_value=httpx.Response(400, json={"error": "echo: the student's question"})
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="k", dimension=3072)
    with pytest.raises(LLMError) as exc:
        await embedder.embed(["the student's question"])
    assert "400" in str(exc.value)
    assert "student's question" not in str(exc.value)


@respx.mock
async def test_gemini_accepts_a_proxied_base_url() -> None:
    proxy = "https://gateway.internal"
    route = respx.post(f"{proxy}/v1beta/models/{MODEL}:batchEmbedContents").mock(
        return_value=httpx.Response(200, json=gemini_response(1, 3072))
    )
    embedder = GeminiEmbedder(model=MODEL, api_key="k", dimension=3072, api_base=proxy)
    await embedder.embed(["x"])
    assert route.called


async def test_gemini_batches_requests() -> None:
    embedder = GeminiEmbedder(model=MODEL, api_key="k", dimension=4, batch_size=2)
    assert embedder._batch == 2


def test_factory_picks_gemini_for_the_gemini_provider() -> None:
    embedder = build_embedder(
        provider="gemini", model=MODEL, api_key="k", dimension=3072, api_base=None
    )
    assert isinstance(embedder, GeminiEmbedder)


def test_factory_keeps_litellm_for_openai_compatible_providers() -> None:
    for provider in ("openai", "azure", "ollama", "custom"):
        embedder = build_embedder(
            provider=provider, model="m", api_key="k", dimension=1536, api_base=None
        )
        assert isinstance(embedder, LiteLLMEmbedder), provider


def test_openai_style_embedder_has_no_provider_prefix() -> None:
    """`openai/model` would be an invalid litellm name for a plain OpenAI model."""
    embedder = build_embedder(
        provider="openai",
        model="text-embedding-3-small",
        api_key="k",
        dimension=1536,
        api_base=None,
    )
    assert embedder._model == "text-embedding-3-small"


def test_gemini_model_name_tolerates_a_provider_prefix() -> None:
    embedder = GeminiEmbedder(
        model="gemini/gemini-embedding-001", api_key="k", dimension=3072
    )
    assert embedder._model == "gemini-embedding-001"
