# Frozen external contract

Change only with explicit approval. `tests/unit/test_contract.py` asserts every
name below, so a refactor that renames one fails CI.

Sources: `chatbot-instruction.md` §6.3, §6.4, §9.1, §9.2, §9.3.

## SSE events (spec §9.2)

Event names, in the sense of the `event:` field of `text/event-stream`:

| Event | Payload |
| --- | --- |
| `retrieving` | `{query}` |
| `tool_call` | `{name, args}` |
| `delta` | `{text}` |
| `citation` | `{kind, id, title, url}` |
| `confirm_required` | `{toolCallId, name, args, humanSummary}` |
| `error` | `{code, userMessage}` |
| `done` | `{usage: {input_tokens, output_tokens, tool_calls, ms}}` |

`done` is always the last event. Any `error` terminates the stream; no event may
follow it.

## Error codes (spec §6.4)

`AUTH_EXPIRED`, `FORBIDDEN`, `NOT_FOUND`, `VALIDATION`, `THROTTLED`,
`UPSTREAM_UNAVAILABLE`, `BUDGET_EXCEEDED`, `TOOL_TIMEOUT`.

## Tool registry (spec §6.3) — 16 tools

| Tool | Risk | Upstream |
| --- | --- | --- |
| `search_resources` | read_public | `GET /resources` |
| `get_resource` | read_public | `GET /resources/{id}` |
| `get_resource_text` | read_private | `GET /resources/{id}/summary` (P2 backend route) |
| `search_discussions` | read_public | `GET /discussions` |
| `get_discussion` | read_public | `GET /discussions/{id}` |
| `get_discussion_comments` | read_public | `GET /discussions/{id}/comments` |
| `find_mentors` | read_public | `GET /mentors` |
| `recommend_mentors` | read_private | `GET /mentors/recommended` |
| `mentor_availability` | read_private | `GET /mentors/{id}/availability` |
| `my_profile` | read_private | `GET /users/me` |
| `my_agenda` | read_private | `GET /planner/agenda` |
| `my_notifications` | read_private | `GET /notifications` |
| `my_mentoring` | read_private | `GET /mentoring/spaces` |
| `create_task` | write | `POST /planner/tasks` |
| `bookmark_resource` | write | `POST /resources/{id}/bookmark` |
| `post_comment` | write | `POST /discussions/{id}/comments` |

Writes are only these three, and only after `POST /chat/confirm`.

Never registered: `download_resource`, `upload_resource`, `admin_*`, `delete_*`,
`end_mentoring_space`, any `PATCH`, any `/reports*` route.

## HTTP surface (spec §9.1)

`POST /chat`, `POST /chat/confirm`, `POST /chat/cancel`,
`GET /chat/session/{id}`, `DELETE /chat/session/{id}`, `GET /healthz`,
`GET /readyz`, `GET /metrics`.

## Tool-result envelope (spec §6.4)

Success: `{ok: true, data, meta, citations}`.
Failure: `{ok: false, error: {code, userMessage}}`.

## Settings names (spec §9.3)

`API_BASE_URL`, `JWT_SECRET`, `REDIS_URL`, `VECTOR_URL`, `EMBEDDING_MODEL`,
`EMBEDDING_DIM`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `SESSION_KEY`,
`BUDGET_TURNS_PER_MIN`, `BUDGET_TURNS_PER_DAY`, `MAX_HOPS`, `MAX_INPUT_TOKENS`,
`MAX_OUTPUT_TOKENS`, `CORS_ORIGIN`, `LOG_LEVEL`, `OTEL_EXPORTER_OTLP_ENDPOINT`.

Additions this service also reads (not renames): `SESSION_PEPPER`,
`SESSION_TTL_SECONDS`, `MAX_TOOL_CALLS`, `TURN_TIMEOUT_SECONDS`,
`UPSTREAM_TIMEOUT_SECONDS`, `LOG_PROMPTS`, `LLM_BASE_URL`,
`WATCH_MAX_CONNECTIONS`.
## Backend additions this service depends on

| Route | Auth | Added | Notes |
| --- | --- | --- | --- |
| `GET /resources/:id/summary` | required | P2 | `{id, title, excerpt, truncated}`; excerpt = 4000 chars; no points, no file bytes, no `fileKey`/`fileUrl` |

Removing or reshaping this route breaks `get_resource_text` and ingest, which are
covered by `tests/unit/test_contract.py` and the P2 integration tests.
## Write path (P4)

`POST /chat/confirm {sessionId, toolCallId, approved: bool}`

| Outcome | Status |
| --- | --- |
| executed | `200` `{ok: true, data, meta:{created:true, kind}}` |
| rejected by user | `200` `{approved: false, executed: false}` |
| upstream rejected after approval | `422` `{ok: false, error}` |
| pending belongs to another user / session not yours | `403` |
| expired, already consumed, unknown toolCallId, or the session is gone | `409` |

Plain `GET /chat` only: `create_task`, `bookmark_resource`, `post_comment`.
No `PATCH`, no `DELETE`, no update or delete tool exists in the registry.