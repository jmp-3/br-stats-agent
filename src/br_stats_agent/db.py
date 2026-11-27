"""Connection pool and schema application."""

from __future__ import annotations

from pathlib import Path

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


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


async def apply_schema(database_url: str, schema_path: Path = SCHEMA_PATH) -> None:
    """Apply db/schema.sql. Idempotent, so it is safe to run on every deploy."""
    sql = schema_path.read_text(encoding="utf-8")
    conn = await AsyncConnection.connect(database_url, autocommit=True)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()
