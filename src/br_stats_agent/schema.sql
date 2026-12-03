-- The whole schema. docker-compose.yml mounts this into the container's init
-- directory; `bsa db init` applies it to any other database. Every statement
-- must be idempotent.

CREATE EXTENSION IF NOT EXISTS vector;

-- Raw API responses, so repeated runs cost one request and do not depend on the
-- IBGE and Banco Central APIs being up.
CREATE TABLE IF NOT EXISTS http_cache (
    cache_key   text        PRIMARY KEY,
    url         text        NOT NULL,
    payload     jsonb       NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz
);

-- Expiry sweeps and "how old is this value" questions both scan by time.
CREATE INDEX IF NOT EXISTS http_cache_expires_at_idx ON http_cache (expires_at);

-- The SIDRA catalogue: every survey and every table it publishes.
CREATE TABLE IF NOT EXISTS sidra_survey (
    id    text PRIMARY KEY,
    name  text NOT NULL
);

CREATE TABLE IF NOT EXISTS sidra_table (
    id         integer PRIMARY KEY,
    survey_id  text    NOT NULL REFERENCES sidra_survey (id) ON DELETE CASCADE,
    name       text    NOT NULL
);

-- Full metadata, only for the tables in scope.yaml. `metadata` holds the parsed
-- model, so a query validator reads variables and categories without a request.
CREATE TABLE IF NOT EXISTS sidra_table_metadata (
    table_id            integer     PRIMARY KEY REFERENCES sidra_table (id) ON DELETE CASCADE,
    subject             text,
    frequency           text,
    period_start        text,
    period_end          text,
    territorial_levels  text[]      NOT NULL,
    metadata            jsonb       NOT NULL,
    fetched_at          timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS state (
    id              integer PRIMARY KEY,
    acronym         text    NOT NULL UNIQUE,
    name            text    NOT NULL,
    region_acronym  text    NOT NULL,
    region_name     text    NOT NULL
);

CREATE TABLE IF NOT EXISTS municipality (
    id               integer PRIMARY KEY,
    name             text    NOT NULL,
    normalized_name  text    NOT NULL,
    state_id         integer NOT NULL REFERENCES state (id)
);

CREATE INDEX IF NOT EXISTS municipality_normalized_name_idx ON municipality (normalized_name);

-- Normalized names shared by municipalities in more than one state.
CREATE OR REPLACE VIEW ambiguous_municipality_name AS
SELECT m.normalized_name,
       array_agg(DISTINCT s.acronym ORDER BY s.acronym) AS states,
       count(*)                                         AS municipalities
  FROM municipality m
  JOIN state s ON s.id = m.state_id
 GROUP BY m.normalized_name
HAVING count(DISTINCT m.state_id) > 1;

-- One document per SIDRA table, SGS series and Focus indicator. `search_text` is
-- the document passed through text.normalize_for_search, so full-text search
-- ignores accents the same way place lookup does. An embedding is recomputed only when the
-- document or the model changes. A discontinued table stays in the index but
-- search leaves it out unless asked.
CREATE TABLE IF NOT EXISTS search_document (
    kind             text         NOT NULL CHECK (kind IN ('sidra', 'sgs', 'focus')),
    source_id        text         NOT NULL,
    title            text         NOT NULL,
    content          text         NOT NULL,
    in_scope         boolean      NOT NULL,
    discontinued     boolean      NOT NULL DEFAULT false,
    search_text      text         NOT NULL,
    search_vector    tsvector     GENERATED ALWAYS AS (to_tsvector('portuguese', search_text)) STORED,
    embedding_model  text         NOT NULL,
    embedding        vector(1024) NOT NULL,
    PRIMARY KEY (kind, source_id)
);

CREATE INDEX IF NOT EXISTS search_document_search_vector_idx
    ON search_document USING gin (search_vector);
CREATE INDEX IF NOT EXISTS search_document_embedding_idx
    ON search_document USING hnsw (embedding vector_cosine_ops);
