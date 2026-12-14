"""`python -m app.ingest.cli run|backfill|verify` (spec 5).

Thin wrapper: build the collaborators from settings, hand them to the pipelines,
print one JSON line per pass so container logs are machine-readable. Hybrid mode
builds the vector index; `LEXICAL_INDEX_ENABLED` builds the full-text content
index, which needs no embedding provider.

`INGEST_TOKEN` must be a real caller's JWT: ingest reads the API through the same
permission model as chat, and the bot never mints identities of its own.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, NoReturn

import httpx

from app.clients.studenthub import StudentHubClient
from app.ingest.lexical import LexicalIngestor
from app.ingest.pipeline import Ingestor, verify
from app.ingest.state import IngestState
from app.llm.embedding import build_embedder
from app.retrieval.lexical import LexicalStore
from app.retrieval.vectors import PgVectorStore
from app.settings import Settings, get_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.ingest.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="index new or changed resources")
    run.add_argument("--interval", type=int, default=0, help="repeat every N seconds")
    backfill = sub.add_parser("backfill", help="re-embed every resource")
    backfill.add_argument("--interval", type=int, default=0)
    sub.add_parser("verify", help="report index state, change nothing")
    return parser


def _settings() -> Settings:
    return get_settings()


async def _execute(args: argparse.Namespace, settings: Settings) -> int:
    dsn = settings.vector_url.get_secret_value()
    hybrid = settings.retrieval_mode == "hybrid"
    lexical_on = settings.lexical_index_enabled

    if args.command == "verify":
        report: dict[str, int] = {}
        if hybrid:
            report.update(await verify(PgVectorStore(dsn), IngestState(dsn)))
        if lexical_on:
            report["lexical_resources"] = await LexicalStore(dsn).count()
        print(json.dumps(report))
        return 0

    if not hybrid and not lexical_on:
        # Nothing to build: no vectors without an embedder, and no content index
        # unless the operator asked for one.
        raise SystemExit(
            "RETRIEVAL_MODE is 'keyword' and LEXICAL_INDEX_ENABLED is false: "
            "nothing to index. Set LEXICAL_INDEX_ENABLED=true (no embedder "
            "needed) or RETRIEVAL_MODE=hybrid."
        )

    token = os.environ.get("INGEST_TOKEN", "")
    if not token:
        raise SystemExit("INGEST_TOKEN must hold a caller's JWT for the API reads")

    force = args.command == "backfill"
    async with httpx.AsyncClient(timeout=settings.upstream_timeout_seconds) as http:
        client = StudentHubClient(
            http, settings.api_base_url, settings.upstream_timeout_seconds
        )
        passes: dict[str, Any] = {}
        if hybrid:
            store = PgVectorStore(dsn)
            await store.assert_dimension(settings.embedding_dim)
            passes["vectors"] = Ingestor(
                client=client,
                token=token,
                store=store,
                state=IngestState(dsn),
                embedder=build_embedder(
                    provider=settings.embedding_provider,
                    model=settings.embedding_model,
                    api_key=settings.effective_embedding_api_key,
                    dimension=settings.embedding_dim,
                    api_base=settings.effective_embedding_base_url,
                ),
            )
        if lexical_on:
            passes["lexical"] = LexicalIngestor(
                client=client,
                token=token,
                store=LexicalStore(dsn),
                llm=_summary_llm(settings),
            )

        failed = 0
        while True:
            line: dict[str, Any] = {}
            for name, ingestor in passes.items():
                result = await ingestor.run(force=force)
                line[name] = result.to_dict()
                failed += result.failed
            print(json.dumps(line), flush=True)
            if not args.interval:
                return 0 if failed == 0 else 1
            await asyncio.sleep(max(args.interval, 5))


def _summary_llm(settings: Settings) -> Any:
    """The chat LLM, only when summaries are on: one call per changed file."""
    if not settings.summary_enabled:
        return None
    from app.llm.litellm_client import LiteLLMClient

    return LiteLLMClient(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        provider=settings.llm_provider,
        api_base=settings.llm_base_url,
    )


def main(argv: list[str] | None = None) -> NoReturn:
    args = _parser().parse_args(argv)
    try:
        code = asyncio.run(_execute(args, _settings()))
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
