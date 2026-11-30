"""Shared test helpers.

Every HTTP response comes from a fixture in tests/fixtures, so the suite needs
no network. Re-record them with `uv run python scripts/record_fixtures.py`.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from psycopg import AsyncConnection, conninfo, sql
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.db import apply_schema

FIXTURES = Path(__file__).parent / "fixtures"

SIDRA_BASE_URL = "https://apisidra.ibge.gov.br"
SERVICODADOS_BASE_URL = "https://servicodados.ibge.gov.br"
BCB_API_BASE_URL = "https://api.bcb.gov.br"
OLINDA_BASE_URL = "https://olinda.bcb.gov.br"


def load_fixture(name: str) -> Any:
    return json.loads(load_text(name))


def load_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture
def database_url() -> str:
    """Skip the test when no Postgres is configured."""
    url = os.environ.get("BSA_DATABASE_URL")
    if not url:
        pytest.skip("BSA_DATABASE_URL is not set; start docker compose to run this test")
    return url


async def forget_cache_key(pool: AsyncConnectionPool[AsyncConnection], cache_key: str) -> None:
    """Delete a cache row so a test starts from a known state.

    The docker compose volume outlives a run, so a test that leaves a row behind
    passes once and fails next time. CI hides this: its container is always new.
    """
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM http_cache WHERE cache_key = %s", (cache_key,))


@pytest.fixture
async def scratch_database_url(database_url: str) -> AsyncIterator[str]:
    """A new database with the schema applied, dropped after the test.

    Ingestion replaces whole tables. Run against the shared database, a test
    would replace the real catalogue and places with its fixtures.
    """
    name = f"bsa_test_{uuid.uuid4().hex[:12]}"
    admin = await AsyncConnection.connect(database_url, autocommit=True)
    try:
        await admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        url = conninfo.make_conninfo(database_url, dbname=name)
        await apply_schema(url)
        yield url
    finally:
        await admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
        await admin.close()
