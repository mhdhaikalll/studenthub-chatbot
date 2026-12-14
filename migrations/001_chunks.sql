-- Vector store schema (spec 7.4). This database belongs to the chatbot only:
-- nothing here is ever read or written by the StudentHub platform.
--
-- EMBEDDING_DIM in .env must equal the vector(N) below; app/settings.py refuses
-- to start on a mismatch, and backend /readyz reports a broken vector store.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per chunk of one resource. `id` is sha256(resource_id|idx|content_hash),
-- so re-indexing the same text is idempotent (spec 7.3).
CREATE TABLE IF NOT EXISTS resource_chunk (
  id            text PRIMARY KEY,           -- sha256(resource_id|idx|content_hash)
  resource_id   uuid NOT NULL,
  chunk_index   int  NOT NULL,
  content_hash  text NOT NULL,              -- for re-embed detection
  course_code   text,
  category      text,
  tags          text[] NOT NULL DEFAULT '{}',
  text          text NOT NULL,              -- header + chunk body, as embedded
  embedding     vector(1536) NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- HNSW with cosine: pgvector's suggested operator class for text embeddings.
CREATE INDEX IF NOT EXISTS resource_chunk_embedding_idx
  ON resource_chunk USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS resource_chunk_course_code_idx
  ON resource_chunk (course_code);
CREATE INDEX IF NOT EXISTS resource_chunk_tags_idx
  ON resource_chunk USING gin (tags);
-- Re-indexing deletes by resource, so this lookup must not scan the table.
CREATE INDEX IF NOT EXISTS resource_chunk_resource_id_idx
  ON resource_chunk (resource_id);

-- Which resource ids are indexed, at which content hash. The dedupe table: a
-- resource whose content_hash already matches is skipped (spec 7.4).
CREATE TABLE IF NOT EXISTS ingest_state (
  resource_id   uuid PRIMARY KEY,
  content_hash  text NOT NULL,
  indexed_at    timestamptz NOT NULL DEFAULT now(),
  chunk_count   int NOT NULL
);
