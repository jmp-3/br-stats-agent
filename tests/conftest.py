"""Shared test helpers.

Every HTTP response comes from a fixture in tests/fixtures, so the suite needs
no network. Re-record them with `uv run python scripts/record_fixtures.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

FIXTURES = Path(__file__).parent / "fixtures"

SIDRA_BASE_URL = "https://apisidra.ibge.gov.br"
SERVICODADOS_BASE_URL = "https://servicodados.ibge.gov.br"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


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
