# StudentHub Assistant (chatbot-services)

A standalone FastAPI assistant that answers questions about the StudentHub
platform **by reading the real platform API**. It never invents data, never
writes to the platform database, and never downloads files for a student.

Part of **StudentHub**, which is four repositories:

| Repository | Role |
| --- | --- |
| [`studenthub-frontend`](https://github.com/mhdhaikalll/studenthub-frontend) | Vue 3 PWA; its chat panel talks to this service |
| [`studenthub-backend`](https://github.com/mhdhaikalll/studenthub-backend) | NestJS API this service reads, with the student's own token |
| **`studenthub-chatbot`** (this one) | Assistant API, digest companion, optional watcher |
| [`studenthub-infrastructure`](https://github.com/mhdhaikalll/studenthub-infrastructure) | Docker Compose, nginx, backups, monitoring; serves this API at `/assistant` |

`contracts.md` is the frozen external contract (tool names, SSE events, error
codes); `tests/unit/test_contract.py` checks it.

## At a glance

| Process | Command | What it does |
| --- | --- | --- |
| `chat-api` | `uvicorn app.main:app_factory --factory --port 4000` | `POST /chat` (SSE), confirmations, sessions, opt-ins, `/healthz`, `/readyz` |
| `companion` | `python -m app.companion.main` | Study-companion digest for students who opted in (`POST /companion/optin`, read with `GET /companion/digest`). Exactly one replica |
| `watch` | `python -m app.watch.main` | Optional: turns live notifications into cards for opted-in students. Off unless `WATCH_MAX_CONNECTIONS > 0` |
| ingest | `python -m app.ingest.cli run\|backfill\|verify` | Optional index build for semantic or lexical content search |

- **Retrieval:** `RETRIEVAL_MODE=keyword` (the default) needs **no embedding
  provider**: it searches the platform's own metadata, optionally with a
  PostgreSQL full-text index of file excerpts. Semantic search with pgvector is
  available when an embedding provider is configured.
- **LLM:** any provider LiteLLM supports, through one `LLMClient` interface
  (default `gpt-4o-mini`).
- **Stack:** Python 3.12, FastAPI, LiteLLM, Redis, PostgreSQL + pgvector,
  psycopg 3, structlog, Prometheus instrumentation.

## What P1 does

- `POST /chat` streams `text/event-stream`: `retrieving`, `tool_call`, `citation`,
  `delta`, `done` (or `error`, which terminates the stream).
- Thirteen read tools, all `GET` and all executed inline:
  `read_public`: `search_resources`, `get_resource`, `search_discussions`,
  `get_discussion`, `get_discussion_comments`, `find_mentors`;
  `read_private`: `get_resource_text`, `my_profile`, `my_agenda`,
  `my_notifications`, `my_mentoring`, `recommend_mentors`,
  `mentor_availability`.
- Hard limits per turn: 5 LLM hops, 8 tool calls, 12 000 input tokens,
  1 000 output tokens, 30 s wall clock, 20 s per LLM call.
- Budgets: 6 turns/min and 100/day per user (`sha256(sub + pepper)`), one turn at
  a time per user. Redis down ⇒ the turn is refused.
- Sessions: Redis `chat:session:{id}`, 30 min idle TTL, last 20 turns. Reloading
  the page restores history from `GET /chat/session/{id}`.
- A reference SSE client at `/reference` for manual acceptance. It asks for your
  JWT once and keeps it in `sessionStorage` only.

P1 cannot write, cannot download, and cannot reach `/admin/*`: those tools do not
exist in the registry, and `tests/unit/test_tools.py` asserts they never appear.

---

## Trust model, in one paragraph

The bot is a **consumer**. It receives the caller's JWT from the frontend and
forwards it on every upstream call, so the platform's own guards
(`JwtAuthGuard`, `validateClaims`, `ThrottlerGuard`) decide what is allowed. It
never signs a token, never mints a service account, and never retries with a
different identity. A revoked session (`User.tokenVersion` bump after a password
reset) surfaces as `401` → `AUTH_EXPIRED`, and the turn stops.

Consequences you should rely on:

- The bot cannot show another student's data: every call is scoped by the token.
- The bot cannot bypass the point economy: there is no download route in the
  client or in the tool registry, only `/resources/{id}` deep links.
- The bot cannot touch `/admin/*`: those paths are absent from the registry and
  asserted absent in `tests/unit/test_tools.py`.

## History is ephemeral

Conversations live only in Redis: `chat:session:{id}`, 30-minute idle TTL, last
20 turns. Nothing is written to the platform database and nothing is audited.
Losing Redis loses conversations — that is intended, not an incident. `DELETE
/chat/session/{id}` discards a conversation immediately. A session stores
`sha256(sub + pepper)` (`SESSION_PEPPER`, defaulting to `SESSION_KEY`), never the
raw user id.

## Configuration

Every variable lives in `.env` (see `.env.example`). `app/settings.py` is the only
module that reads the environment, and it **fails fast**:

| Condition | Result |
| --- | --- |
| `JWT_SECRET` shorter than 16 characters | refuses to start (mirrors `jwt.config.ts`) |
| Missing `API_BASE_URL`, `REDIS_URL`, `VECTOR_URL`, `SESSION_KEY`, LLM settings | refuses to start |
| `SESSION_KEY` not exactly 32 base64-encoded bytes | refuses to start |
| `EMBEDDING_DIM` not 1536 | refuses to start (must equal `vector(N)` in the migration) |
| Budget above 100 turns/min or 100/day | refuses to start (must stay inside the platform throttle) |

`JWT_SECRET` must be byte-identical to the API's. It is used to **decode** only.

## Run

Local (Python 3.12):

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
cp .env.example .env      # then edit
uvicorn app.main:app_factory --factory --port 4000
```

`--factory` matters: importing `app.main` is side-effect free, so configuration
is validated when the process starts rather than when a test imports the module.

Compose (includes Redis and pgvector):

```bash
cp .env.example .env
docker compose up --build
curl http://localhost:4000/healthz   # {"status":"ok"}
curl http://localhost:4000/readyz    # checks redis, vectors, upstream
```

`/readyz` answers `503` with per-probe detail when Redis, the vector store or
the platform banner is unreachable.

## Verify

```bash
ruff check . && ruff format --check .
mypy --strict app/
pytest -q          # unit + integration + eval + soak
pytest -q tests/eval              # the CI eval gate
pytest -q tests/eval/test_soak.py -s   # 200-turn soak with the p95 report
JWT_SECRET=<secret> python tests/manual/acceptance.py --base-url http://127.0.0.1:4000
```

The eval gate and the soak test are the launch gate: both must pass before a release.

## Deployment notes

- In the full stack, nginx serves this API at `/assistant/` with buffering
  off. It allow-lists only `chat`, `companion`, `watch` and `healthz`; anything
  else under `/assistant/` (metrics, readyz, the reference client) returns 404.
- Terminate SSE without buffering: `proxy_buffering off` (nginx) or the
  equivalent. An intermediary that buffers makes the chat look frozen.
- The bot's own limits (6 turns/min, 100/day per user) sit below the platform's
  100 req/min throttle so chatting cannot lock a student out of the real app.
- Never give this service the platform's `DATABASE_URL`. It needs `VECTOR_URL`
  (its own Postgres) and `REDIS_URL` only.
- Student-data residency: the LLM and embedding provider are an operational
  decision. Everything goes through one `LLMClient` interface, so switching
  `LLM_PROVIDER` / `LLM_MODEL` / `LLM_BASE_URL` to a residency-compliant gateway
  needs no code change.

## What P2 adds (content retrieval)

- **Backend route** `GET /resources/:id/summary` (authenticated): at most 4000
  characters of the text extracted at upload, plus `truncated`. No point charge,
  no file bytes, no `fileKey`/`fileUrl`. The full file stays behind the paid
  download.
- **Vector store**: this service's own PostgreSQL + pgvector
  (`migrations/001_chunks.sql`): `resource_chunk` with `vector(1536)` and an HNSW
  cosine index, plus `ingest_state` for hash-based dedupe.
- **Chunking**: ~700 tokens with ~100 overlap, paragraph then sentence
  boundaries, and a header (`title | course | category | tags`) on every chunk so
  a bare chunk is still findable by course. Chunk ids are
  `sha256(resource_id|index|content_hash)`, so re-indexing is idempotent.
- **Ingest** (`python -m app.ingest.cli run|backfill|verify`):
  `run` indexes new/changed resources only, `backfill` re-embeds everything,
  `verify` reports state and changes nothing. `INGEST_TOKEN` must hold a caller's
  JWT: ingest reads the API with that caller's token, so it sees exactly what that
  caller's token allows, through the same permission model as chat. Empty/scanned documents are recorded with zero chunks so
  they are not retried forever.
- **Fusion**: metadata search (platform API) + vector search, merged with
  reciprocal rank fusion (k=60), deduplicated per resource. A rerank seam exists
  (`app/retrieval/rerank.py`) but is a no-op until P6.
- **Degradation**: if the vector store or embeddings fail, the turn continues on
  metadata-only results and the prompt carries a `<retrieval_note>` telling the
  model to say the search was partial. `/readyz` reports `vectors: error`.
- **Honesty**: `get_resource_text` and the context block both surface
  `truncated`, so the assistant says "based on the first part of the file" instead
  of presenting an excerpt as the whole document.

### Local pgvector

Anything with the extension works; the simplest is the container this repo's
compose file already uses:

```bash
docker run -d --name chatbot-vectors \
  -e POSTGRES_DB=chatbot_vectors -e POSTGRES_USER=chatbot \
  -e POSTGRES_PASSWORD=chatbot -p 5544:5432 pgvector/pgvector:pg16
# migrations/001_chunks.sql applies on first boot; then:
#   VECTOR_URL=postgresql://chatbot:chatbot@localhost:5544/chatbot_vectors
```

A local PostgreSQL without pgvector needs the extension installed for its major
version before `CREATE EXTENSION vector` can run; the Docker image is the least
error-prone route on Windows.

### Re-indexing

```bash
INGEST_TOKEN=<a caller's JWT> python -m app.ingest.cli run
INGEST_TOKEN=<a caller's JWT> python -m app.ingest.cli backfill   # after a model change
python -m app.ingest.cli verify
```

Changing `EMBEDDING_MODEL` (and therefore the vector space) requires
`backfill`; changing only chunk settings is also covered by `backfill`.

## Content search without an embedder (lexical index)

`RETRIEVAL_MODE=keyword` cannot read *inside* files, which is the one thing
embeddings were for ("what did that paper say about transaction isolation?").
`LEXICAL_INDEX_ENABLED=true` closes most of that gap with plain PostgreSQL
full-text search, so no provider, key or model is needed.

- **Index**: `migrations/003_resource_text.sql` (`resource_text`, `tsvector` + GIN)
  in this service's own Postgres. It stores only what `GET /resources/:id/summary`
  already returns (an excerpt of at most 4000 chars) plus an optional summary.
- **Build**: `INGEST_TOKEN=<caller JWT> python -m app.ingest.cli run`
  (`backfill` forces a rebuild, `verify` prints counts). Idempotent by content
  hash; a file deleted on the platform is pruned on the next full pass.
- **Search**: the question is stemmed, stop words dropped, terms OR-ed and ranked
  with `ts_rank_cd` (title > summary > excerpt). Hits are fused with the metadata
  search by RRF, so a file found both ways ranks first. Hits carry the matching
  passage and `truncated: true`; the assistant must say "based on the first part
  of the file".
- **Optional summaries** (`SUMMARY_ENABLED=true`): one LLM call per *changed* file,
  at ingest, never per question. Output must parse into
  `{keyConcepts, examTopics, prerequisites, estimatedStudyMinutes}` with bounded
  lengths or it is discarded; a document or summary that looks like an
  instruction is skipped. A failed summary never blocks indexing and is not
  retried until the file changes (or `backfill`).
- **Failure**: if the operator enabled it and it errors, the turn continues on
  metadata results and says the search was partial; `/readyz` reports
  `lexical: error`.
- **Limit**: lexical search matches *words* (after stemming), not meaning. A
  paraphrase with no shared vocabulary is still missed; only a real embedder
  fixes that (set `RETRIEVAL_MODE` and an embedding provider).


## What P3 adds (personal reads)

Six private tools, all scoped by the caller's token: no tool takes a user id, so
another student's data is not addressable:

| Tool | Upstream | What it returns |
| --- | --- | --- |
| `my_profile` | `GET /users/me` | name, programme, year, interests, points (email and student id dropped) |
| `my_agenda` | `GET /planner/agenda` | tasks + mentoring sessions with the API's own `daysUntilDue` / `isOverdue` |
| `my_notifications` | `GET /notifications` | newest first, unread count, `pageIsPartial` when the page is not the whole list |
| `my_mentoring` | `GET /mentoring/spaces` | the caller's spaces with `myRole` (MENTOR/MENTEE) and `partnerName` |
| `recommend_mentors` | `GET /mentors/recommended` | the platform's personalised ranking, marked `personalized: true` |
| `mentor_availability` | `GET /mentors/{id}/availability` | free windows computed in Asia/Kuala_Lumpur, with `timezone` |

Only the caller's own token can read these, so a prompt-injected "show me
someone else's points" has no tool to call. Writes still stop the turn before
any side effect (`tests/integration/test_p3_personal.py`).

## What P4 adds (the only write path)

Three writes and nothing else: `create_task`, `bookmark_resource`,
`post_comment`. All three are POST-only, approval-gated, and cannot run inline:

1. The model calls a write tool; the loop stops and emits `confirm_required`
   `{toolCallId, name, args, humanSummary}`. Nothing is executed.
2. The pending write is stored in Redis (`chat:pending:{session}:{id}`, 5 min
   TTL) with the caller's `user_hash` and the validated arguments.
3. `POST /chat/confirm {sessionId, toolCallId, approved}` executes exactly one
   call, then records a one-line factual note in the session.

`humanSummary` is generated from the validated arguments, never by the model, so
the sentence the user approves describes exactly the call that runs.

Refusals: another caller's session or pending write → `403`; expired, already
approved/cancelled, or an unknown `toolCallId` → `409`; two writes in one turn →
refused with `VALIDATION`; an invalid proposal (bad date, empty title) is never
shown and never stored.

The claim is atomic (`GETDEL` where available, an equivalent one-shot Lua script
on older Redis), so a double-approve is a `409` by construction. Nothing updates
or deletes platform data: the registry has no `update_*` or `delete_*` tool.

## What P6 adds (optional, off by default)

**Rerank** — `RERANK_ENABLED=false` keeps the fused RRF order. Setting it true
adds a deterministic lexical rerank pass after fusion (`retrieval/rerank.py`);
it never drops a hit and keeps the fused order for ties.

**Watch** — `python -m app.watch.main`, enabled only when
`WATCH_MAX_CONNECTIONS > 0`. It opens one Socket.IO connection per opted-in user
to `/notifications` with that user's token and queues a metadata-only card
(type, bounded title, reference id) that the UI reads from `GET /watch/cards`.

- Opt-in: `POST /watch/optin {ttlSeconds}` stores the token **encrypted**
  (`SESSION_KEY`, AES-GCM); `DELETE /watch/optin` removes it and any queued card.
  Both return `409` when watch is off, rather than accepting an opt-in nothing
  will honour.
- One socket per user, hard cap at `WATCH_MAX_CONNECTIONS`.
- `auth:expired` disconnects and the worker never retries that token; a new opt-in
  is required.
- A card is read once and scoped to its owner.
- The worker never calls the LLM: a notification cannot become a chat turn the
  user did not ask for, and if the process dies the UI still pulls on next message.

```bash
docker compose --profile watch up -d    # needs WATCH_MAX_CONNECTIONS > 0 in .env
```
