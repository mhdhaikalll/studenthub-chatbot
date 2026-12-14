"""Embeddings behind a small protocol, so tests never call a provider.

Provider and dimension are configuration: `EMBEDDING_PROVIDER`,
`EMBEDDING_MODEL`, `EMBEDDING_DIM` (and optionally `EMBEDDING_API_KEY` /
`EMBEDDING_BASE_URL`, which fall back to the LLM's). Embeddings can therefore
come from a different vendor than chat — Gemini for vectors, anything for chat.

Two backends:

- `LiteLLMEmbedder`: any OpenAI-compatible `/embeddings` endpoint.
- `GeminiEmbedder`: Gemini's native `:batchEmbedContents`.

Both verify the returned width against `EMBEDDING_DIM` and raise on a mismatch,
so a wrong model fails loudly instead of corrupting the index.

Gemini's task type matters: documents and queries are embedded differently, so
`embed_documents()` and `embed_query()` are separate. Anything else assumes one
shape, which measurably hurts recall.
"""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from app.llm.client import LLMError

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"


class EmbeddingClient(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents (used by ingest)."""
        ...


class LiteLLMEmbedder:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        dimension: int,
        provider: str | None = None,
        api_base: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self._model = f"{provider}/{model}" if provider else model
        self._api_key = api_key
        self._dimension = dimension
        self._api_base = api_base
        self._batch = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        # OpenAI-compatible endpoints take no task type; the same call is correct.
        vectors = await self._embed([text])
        return vectors[0]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        from app.settings import import_without_dotenv

        import_without_dotenv()
        from litellm import aembedding

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            batch = texts[start : start + self._batch]
            kwargs: dict[str, Any] = {
                "model": self._model,
                "input": batch,
                "api_key": self._api_key,
            }
            if self._api_base:
                kwargs["api_base"] = self._api_base
            try:
                response = await aembedding(**kwargs)
            except Exception as exc:  # provider errors are never surfaced raw
                raise LLMError(f"embedding failed: {type(exc).__name__}") from exc
            for item in response.data:
                vectors.append(self._checked(item["embedding"]))
        return vectors

    def _checked(self, vector: Any) -> list[float]:
        values = [float(value) for value in vector]
        if len(values) != self._dimension:
            raise LLMError(
                f"embedding dim {len(values)} != EMBEDDING_DIM {self._dimension}"
            )
        return values


class GeminiEmbedder:
    """Gemini's native embeddings API.

    `api_base` is honoured when given, so a proxy or a regional host can be used;
    otherwise the public endpoint is called. The key travels in a header, never in
    the URL, so it cannot leak into an access log.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        dimension: int,
        api_base: str | None = None,
        batch_size: int = 100,
        timeout: float = 30.0,
    ) -> None:
        self._model = model.split("/")[-1]  # accept "gemini/embedding-001" too
        self._api_key = api_key
        self._dimension = dimension
        self._base = (api_base or "https://generativelanguage.googleapis.com").rstrip(
            "/"
        )
        self._batch = batch_size
        self._timeout = timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, DOCUMENT_TASK)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text], QUERY_TASK)
        return vectors[0]

    async def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        url = f"{self._base}/v1beta/models/{self._model}:batchEmbedContents"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for start in range(0, len(texts), self._batch):
                batch = texts[start : start + self._batch]
                body = {
                    "requests": [
                        {
                            "model": f"models/{self._model}",
                            "content": {"parts": [{"text": text}]},
                            "taskType": task_type,
                        }
                        for text in batch
                    ]
                }
                try:
                    response = await client.post(
                        url, json=body, headers={"x-goog-api-key": self._api_key}
                    )
                except httpx.HTTPError as exc:
                    raise LLMError(
                        f"embedding request failed: {type(exc).__name__}"
                    ) from exc
                if response.status_code >= 400:
                    # Status only: the body can echo the prompt text back.
                    raise LLMError(f"embedding rejected: HTTP {response.status_code}")
                for item in response.json().get("embeddings", []):
                    values = [float(value) for value in item.get("values", [])]
                    if len(values) != self._dimension:
                        raise LLMError(
                            f"embedding dim {len(values)} != "
                            f"EMBEDDING_DIM {self._dimension}"
                        )
                    vectors.append(values)
        return vectors


def build_embedder(
    *,
    provider: str,
    model: str,
    api_key: str,
    dimension: int,
    api_base: str | None,
) -> EmbeddingClient:
    """One place that decides which embedding backend to construct."""
    if provider == "gemini":
        return GeminiEmbedder(
            model=model, api_key=api_key, dimension=dimension, api_base=api_base
        )
    return LiteLLMEmbedder(
        model=model,
        api_key=api_key,
        dimension=dimension,
        provider=None if provider == "openai" else provider,
        api_base=api_base,
    )
