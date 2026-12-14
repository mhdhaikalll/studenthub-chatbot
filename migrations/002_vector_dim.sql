-- Make the vector width a deployment choice (spec 7.4).
--
-- `001_chunks.sql` hard-coded vector(1536). Embedding models differ: OpenAI's
-- text-embedding-3-small is 1536, Gemini's gemini-embedding-001 is 3072. Running
-- this script once re-creates the column at the width set in PSQL's `dim` below,
-- and switches to halfvec when the width exceeds what HNSW supports for `vector`
-- (2000 dims), which is what pgvector documents for high-dimension models.
--
-- Usage (idempotent; changes nothing when the width already matches):
--   psql "$VECTOR_URL" -v dim=3072 -f migrations/002_vector_dim.sql
--
-- Re-embed afterwards: app/settings.py pins EMBEDDING_DIM to the same value, so a
-- mismatch is caught at startup, and `python -m app.ingest.cli backfill` rebuilds
-- the index for the new model.

\if :{?dim}
\else
  \set dim 1536
\endif

DO $$
DECLARE
  target_dim int := :dim;
  current_dim int;
  current_type text;
  use_type text;
BEGIN
  SELECT atttypmod, format_type(atttypid, atttypmod)
    INTO current_dim, current_type
    FROM pg_attribute
   WHERE attrelid = 'resource_chunk'::regclass
     AND attname = 'embedding'
     AND NOT attisdropped;

  -- pgvector stores the declared width in atttypmod for vector(n)/halfvec(n).
  IF current_dim = target_dim AND current_type IS NOT NULL THEN
    RAISE NOTICE 'resource_chunk.embedding already % (%)', current_type, target_dim;
    RETURN;
  END IF;

  -- vector supports 2000 dims in an HNSW index; above that use halfvec, which
  -- supports 4000 and is the documented route for 3072-dim models.
  use_type := CASE WHEN target_dim > 2000 THEN 'halfvec' ELSE 'vector' END;

  RAISE NOTICE 'rebuilding resource_chunk.embedding as %(%) (was %)',
    use_type, target_dim, coalesce(current_type, 'absent');

  DROP INDEX IF EXISTS resource_chunk_embedding_idx;
  -- Existing embeddings are the wrong width for the new model, so the column is
  -- recreated empty rather than cast: stale vectors would silently poison every
  -- search. The backfill repopulates it.
  ALTER TABLE resource_chunk DROP COLUMN IF EXISTS embedding;
  EXECUTE format(
    'ALTER TABLE resource_chunk ADD COLUMN embedding %s(%s) NOT NULL DEFAULT %s',
    use_type, target_dim, repeat('0', target_dim) || '::' || use_type
  );
  -- The default is only there to satisfy NOT NULL on an existing table.
  ALTER TABLE resource_chunk ALTER COLUMN embedding DROP DEFAULT;

  IF target_dim > 2000 THEN
    CREATE INDEX resource_chunk_embedding_idx
      ON resource_chunk USING hnsw (embedding halfvec_cosine_ops);
  ELSE
    CREATE INDEX resource_chunk_embedding_idx
      ON resource_chunk USING hnsw (embedding vector_cosine_ops);
  END IF;

  -- Everything previously indexed is now unindexed: force a real backfill.
  DELETE FROM ingest_state;
END
$$;

-- Which width the table actually has, for operators and for /readyz.
CREATE OR REPLACE VIEW resource_chunk_schema AS
SELECT format_type(a.atttypid, a.atttypmod) AS embedding_type
  FROM pg_attribute a
 WHERE a.attrelid = 'resource_chunk'::regclass
   AND a.attname = 'embedding'
   AND NOT a.attisdropped;
