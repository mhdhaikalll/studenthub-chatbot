-- Lexical content index: search *inside* files with no embedding provider.
--
-- Plain PostgreSQL full-text search (tsvector + GIN). It needs no pgvector, no
-- embedder and no model, so it works in RETRIEVAL_MODE=keyword. Like the rest of
-- this database it belongs to the chatbot only; the platform never reads it.
--
-- Only what GET /resources/:id/summary already returns is stored (an excerpt of
-- at most 4000 chars). `summary` is an optional, schema-validated auto-summary.

CREATE TABLE IF NOT EXISTS resource_text (
  resource_id       uuid PRIMARY KEY,
  content_hash      text NOT NULL,            -- title|course|category|excerpt
  title             text NOT NULL,
  course_code       text,
  category          text,
  tags              text[] NOT NULL DEFAULT '{}',
  excerpt           text NOT NULL,
  truncated         boolean NOT NULL DEFAULT false,
  summary           jsonb,                    -- validated SummaryDoc, or NULL
  summary_text      text NOT NULL DEFAULT '', -- flattened summary, for search
  summary_attempted boolean NOT NULL DEFAULT false,
  indexed_at        timestamptz NOT NULL DEFAULT now(),
  -- Title outranks the summary, which outranks the raw excerpt.
  tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', title), 'A') ||
    setweight(to_tsvector('english', summary_text), 'B') ||
    setweight(to_tsvector('english', excerpt), 'C')
  ) STORED
);

CREATE INDEX IF NOT EXISTS resource_text_tsv_idx
  ON resource_text USING gin (tsv);
CREATE INDEX IF NOT EXISTS resource_text_course_code_idx
  ON resource_text (course_code);
