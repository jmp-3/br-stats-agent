"""Connection pool and schema application."""

from __future__ import annotations

from importlib.resources import files

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool


def open_pool(
    database_url: str, *, min_size: int = 1, max_size: int = 8
) -> AsyncConnectionPool[AsyncConnection]:
    """An unopened pool. Use as `async with open_pool(url) as pool:`."""
    return AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
    )


async def apply_schema(database_url: str) -> None:
    """Apply schema.sql. Idempotent, so it is safe to run on every deploy."""
    sql = files("br_stats_agent").joinpath("schema.sql").read_text(encoding="utf-8")
    conn = await AsyncConnection.connect(database_url, autocommit=True)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()
