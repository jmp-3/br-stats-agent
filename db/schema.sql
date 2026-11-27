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
