"""Per-turn retrieval, in one of two supported modes.

`keyword` (default): no embedding provider at all. The question is planned into
course/tag/keywords, and resources, discussions and mentors are searched with the
platform's own filters. This is a supported deployment, not a degraded one, so it
never sets the degraded flag.

`hybrid`: keyword results are fused with vector search over indexed excerpts. If
the vector store or embedder fails, the turn falls back to keyword results and
*says so*, because the student would otherwise assume a complete search.
"""

from __future__ import annotations

from typing import Any

from app.clients.studenthub import StudentHubClient
from app.llm.embedding import EmbeddingClient
from app.obs.logging import LOGGER
from app.retrieval import keyword as keyword_mod
from app.retrieval import rerank as rerank_mod
from app.retrieval import search as search_mod
from app.retrieval.lexical import LexicalStore
from app.retrieval.vectors import PgVectorStore

MAX_CONTEXT_HITS = 6
SNIPPET_CHARS = 1200


class RetrieveError(Exception):
    """Retrieval failed in a way the caller should surface as degraded."""


class TurnRetrieval:
    def __init__(
        self,
        *,
        client: StudentHubClient,
        embedder: EmbeddingClient | None,
        vectors: PgVectorStore | None,
        rerank_enabled: bool = False,
        mode: str = "keyword",
        lexical: LexicalStore | None = None,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._vectors = vectors
        self._rerank_enabled = rerank_enabled
        self._mode = mode
        self._lexical = lexical

    async def __call__(
        self, token: str, query: str
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return (context hits, degraded).

        `degraded` is True only when this deployment *intended* semantic search and
        could not do it. Keyword mode is never degraded: it is the whole feature.
        """
        if self._mode != "hybrid" or self._embedder is None or self._vectors is None:
            outcome = await keyword_mod.search(
                self._client,
                token,
                query,
                max_hits=MAX_CONTEXT_HITS,
                lexical=self._lexical,
            )
            LOGGER.info(
                "retrieval_keyword",
                mode=self._mode,
                counts=outcome.counts,
                hits=len(outcome.hits),
            )
            # A content index the operator turned on but that failed is a partial
            # search, so it is disclosed. Keyword mode without one is still whole.
            return [
                search_mod.any_hit_raw(hit) for hit in outcome.hits
            ], outcome.lexical_failed

        base = await keyword_mod.search(
            self._client,
            token,
            query,
            max_hits=MAX_CONTEXT_HITS * 3,
            lexical=self._lexical,
        )
        fused = await search_mod.search(
            query_text=query,
            metadata=_async_return(base.hits),
            vector=lambda: self._vector(query),
            rerank=(rerank_mod.lexical if self._rerank_enabled else None),
            top=MAX_CONTEXT_HITS,
        )
        return [
            search_mod.any_hit_raw(hit) for hit in fused.hits
        ], fused.vector_degraded or base.lexical_failed

    async def _vector(self, query: str) -> list[Any]:
        if self._embedder is None or self._vectors is None:
            raise RetrieveError("vector search not configured")
        # A query is embedded with the query task type, not as a document: Gemini
        # and other asymmetric models score the pair differently.
        embed_query = getattr(self._embedder, "embed_query", None)
        if embed_query is not None:
            vector = await embed_query(query)
        else:
            vectors = await self._embedder.embed([query])
            if not vectors:
                return []
            vector = vectors[0]
        if not vector:
            return []
        return await self._vectors.query(vector, top_k=20)


def _async_return(hits: list[search_mod.Hit]) -> Any:
    async def inner() -> list[search_mod.Hit]:
        return hits

    return inner
