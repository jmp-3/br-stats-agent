"""The response cache. The round-trip test needs Postgres and is skipped without it."""

from __future__ import annotations

import pytest
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.db import apply_schema, open_pool
from br_stats_agent.http import cache_key_for
from tests.conftest import forget_cache_key


def test_cache_key_is_stable_and_url_specific() -> None:
    first = cache_key_for("https://apisidra.ibge.gov.br/values/t/4709/n6/3509502/v/93/p/2022")
    again = cache_key_for("https://apisidra.ibge.gov.br/values/t/4709/n6/3509502/v/93/p/2022")
    other = cache_key_for("https://apisidra.ibge.gov.br/values/t/4709/n6/3509502/v/93/p/2010")

    assert first == again
    assert first != other


async def test_an_unreachable_database_is_a_cache_miss() -> None:
    # Port 1 refuses connections.
    pool = AsyncConnectionPool("postgresql://bsa:bsa@127.0.0.1:1/bsa", open=False, timeout=0.3)
    await pool.open(wait=False)
    try:
        cache = PostgresResponseCache(pool, ttl_seconds=60)
        assert await cache.get("key") is None
        await cache.set("key", "https://example.invalid/values", [{"V": "1"}])
    finally:
        await pool.close()


@pytest.mark.integration
async def test_cache_round_trip(database_url: str) -> None:
    await apply_schema(database_url)
    payload = [{"V": "Valor"}, {"V": "1139047"}]
    key = cache_key_for("https://example.invalid/values/test-round-trip")

    async with open_pool(database_url) as pool:
        await pool.open()
        await forget_cache_key(pool, key)
        cache = PostgresResponseCache(pool, ttl_seconds=3600)

        assert await cache.get(key) is None

        await cache.set(key, "https://example.invalid/values/test-round-trip", payload)
        assert await cache.get(key) == payload

        # Writing the same key again replaces the payload rather than failing.
        await cache.set(key, "https://example.invalid/values/test-round-trip", [{"V": "0"}])
        assert await cache.get(key) == [{"V": "0"}]


@pytest.mark.integration
async def test_an_expired_entry_is_not_served(database_url: str) -> None:
    await apply_schema(database_url)
    key = cache_key_for("https://example.invalid/values/test-expiry")

    async with open_pool(database_url) as pool:
        await pool.open()
        await forget_cache_key(pool, key)
        expired = PostgresResponseCache(pool, ttl_seconds=-1)
        await expired.set(key, "https://example.invalid/values/test-expiry", [{"V": "1"}])

        assert await expired.get(key) is None
