"""The CLI's choice of response cache."""

from __future__ import annotations

import pytest

from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.cli import response_cache
from br_stats_agent.config import Settings
from br_stats_agent.http import NullCache


async def test_an_unreachable_database_falls_back_to_no_cache() -> None:
    # Port 1 refuses connections, so the pool times out instead of hanging.
    settings = Settings(database_url="postgresql://bsa:bsa@127.0.0.1:1/bsa")

    async with response_cache(settings, open_timeout=0.3) as cache:
        assert isinstance(cache, NullCache)


@pytest.mark.integration
async def test_a_reachable_database_gives_the_postgres_cache(database_url: str) -> None:
    async with response_cache(Settings(database_url=database_url)) as cache:
        assert isinstance(cache, PostgresResponseCache)
