"""Connection pool and schema application."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from psycopg import AsyncConnection
from psycopg.rows import dict_row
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
    """Apply schema.sql and create the LangGraph checkpoint tables. Idempotent, so it is
    safe to run on every deploy."""
    sql = files("br_stats_agent").joinpath("schema.sql").read_text(encoding="utf-8")
    conn = await AsyncConnection.connect(database_url, autocommit=True)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()
    async with open_checkpointer(database_url) as saver:
        await saver.setup()


@asynccontextmanager
async def open_checkpointer(
    database_url: str, serde: SerializerProtocol | None = None, *, max_size: int = 8
) -> AsyncIterator[AsyncPostgresSaver]:
    """LangGraph checkpoints in Postgres, on a pool of their own: the saver needs
    autocommit and rows as dictionaries."""
    kwargs: dict[str, Any] = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=database_url, max_size=max_size, kwargs=kwargs, open=False
    )
    async with pool:
        yield AsyncPostgresSaver(pool, serde=serde)
