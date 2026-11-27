"""Smoke-test CLI for the data layer."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from typing import Annotated, Any

import typer
from psycopg_pool import PoolTimeout
from rich.console import Console
from rich.table import Table

from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import Settings, get_settings
from br_stats_agent.db import apply_schema, open_pool
from br_stats_agent.http import ApiError, JsonHttpClient, NullCache, ResponseCache
from br_stats_agent.ibge.agregados import AgregadosClient
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery

app = typer.Typer(no_args_is_help=True, help="Brazilian Statistics Assistant")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance")
app.add_typer(db_app, name="db")

console = Console()
errors = Console(stderr=True)


@asynccontextmanager
async def response_cache(
    settings: Settings, *, open_timeout: float = 2.0
) -> AsyncIterator[ResponseCache]:
    """The Postgres cache, or NullCache when the database cannot be reached."""
    pool = open_pool(settings.database_url, max_size=2)
    # The pool logs every failed attempt. The single notice below replaces those lines.
    pool_log = logging.getLogger("psycopg.pool")
    level = pool_log.level
    pool_log.setLevel(logging.CRITICAL)
    reachable = True
    try:
        await pool.open(wait=True, timeout=open_timeout)
    except PoolTimeout:
        reachable = False
        await pool.close()
    finally:
        pool_log.setLevel(level)
    if not reachable:
        errors.print("[dim]database unreachable, running without the response cache[/dim]")
        yield NullCache()
        return
    try:
        yield PostgresResponseCache(pool, ttl_seconds=settings.cache_ttl_seconds)
    finally:
        await pool.close()


def _http(settings: Settings, base_url: str, cache: ResponseCache) -> JsonHttpClient:
    return JsonHttpClient(
        base_url,
        timeout=settings.http_timeout_seconds,
        max_attempts=settings.http_max_attempts,
        user_agent=settings.user_agent,
        cache=cache,
    )


def _run(main: Coroutine[Any, Any, None]) -> None:
    """Run a command, printing an API failure as one line instead of a traceback."""
    try:
        asyncio.run(main)
    except ApiError as exc:
        errors.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@db_app.command("init")
def db_init() -> None:
    """Apply db/schema.sql. Idempotent."""
    settings = get_settings()
    asyncio.run(apply_schema(settings.database_url))
    console.print(f"[green]schema applied[/green] to {settings.database_url.split('@')[-1]}")


@app.command("values")
def values(
    table: Annotated[str, typer.Option(help="SIDRA table, e.g. 4709")],
    level: Annotated[str, typer.Option(help="Territorial level code, e.g. n6")],
    locations: Annotated[str, typer.Option(help="Location codes, or 'all'")],
    variables: Annotated[str, typer.Option(help="Variable ids, comma-separated")],
    periods: Annotated[str, typer.Option(help="Periods, comma-separated")],
) -> None:
    """One SIDRA value query."""
    query = SidraQuery(
        table=table,
        territorial_level=level,
        locations=locations,
        variables=variables.split(","),
        periods=periods.split(","),
    )

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            _http(settings, settings.sidra_base_url, cache) as http,
        ):
            rows = await SidraClient(http).values(query)
        if not rows:
            console.print("[yellow]no data for this query[/yellow]")
            return
        output = Table("value", "unit", "dimensions")
        for row in rows:
            shown = row.raw_value if row.value is None else f"{row.value:,}"
            dimensions = " | ".join(f"{d.label}={d.name}" for d in row.dimensions)
            output.add_row(shown, row.unit or "", dimensions)
        console.print(output)

    _run(run())


@app.command("metadata")
def metadata(table_id: Annotated[int, typer.Argument(help="SIDRA table id")]) -> None:
    """Variables, classifications and territorial levels of one table."""

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            _http(settings, settings.servicodados_base_url, cache) as http,
        ):
            table = await AgregadosClient(http).metadata(table_id)
        console.print(f"[bold]{table.id}[/bold] {table.name}")
        console.print(f"survey: {table.survey or '-'}    subject: {table.subject or '-'}")
        if table.territorial_levels is not None:
            console.print(f"levels: {', '.join(table.territorial_levels.all_codes())}")
        for variable in table.variables:
            console.print(f"  v{variable.id}  {variable.name}  [{variable.unit or '-'}]")
        for classification in table.classifications:
            console.print(
                f"  c{classification.id}  {classification.name} "
                f"({len(classification.categories)} categories)"
            )

    _run(run())


@app.command("municipality")
def municipality(name_or_id: Annotated[str, typer.Argument(help="Name or IBGE code")]) -> None:
    """Look up a municipality by code, or every match for a name."""

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            _http(settings, settings.servicodados_base_url, cache) as http,
        ):
            client = LocalidadesClient(http)
            if name_or_id.isdigit():
                one = await client.municipality(name_or_id)
                found = [one] if one is not None else []
            else:
                found = await client.find_municipalities(name_or_id)
        if not found:
            console.print(f"[yellow]no municipality matches {name_or_id!r}[/yellow]")
            return
        for item in found:
            console.print(f"{item.id}  {item.label()}")
        if len(found) > 1:
            console.print(
                f"[yellow]{len(found)} matches: this name needs a clarification question[/yellow]"
            )

    _run(run())


if __name__ == "__main__":
    app()
