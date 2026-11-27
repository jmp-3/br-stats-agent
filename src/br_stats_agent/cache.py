"""Postgres-backed cache of raw API responses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.http import JsonValue


class PostgresResponseCache:
    """Stores whole JSON payloads in `http_cache`, keyed by resolved URL.

    I keep an expired row rather than deleting it. A stale payload is still
    evidence of what the API said at the time.
    """

    def __init__(self, pool: AsyncConnectionPool[AsyncConnection], ttl_seconds: int) -> None:
        self._pool = pool
        self._ttl = timedelta(seconds=ttl_seconds)

    async def get(self, cache_key: str) -> JsonValue | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    """
                    SELECT payload
                      FROM http_cache
                     WHERE cache_key = %s
                       AND (expires_at IS NULL OR expires_at > now())
                    """,
                    (cache_key,),
                )
            ).fetchone()
        if row is None:
            return None
        return row[0]

    async def set(self, cache_key: str, url: str, payload: JsonValue) -> None:
        expires_at = datetime.now(UTC) + self._ttl
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO http_cache (cache_key, url, payload, fetched_at, expires_at)
                VALUES (%s, %s, %s, now(), %s)
                ON CONFLICT (cache_key) DO UPDATE
                   SET payload    = EXCLUDED.payload,
                       url        = EXCLUDED.url,
                       fetched_at = EXCLUDED.fetched_at,
                       expires_at = EXCLUDED.expires_at
                """,
                (cache_key, url, Jsonb(payload), expires_at),
            )
