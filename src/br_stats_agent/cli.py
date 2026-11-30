"""Smoke-test CLI for the data layer."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Any

import psycopg
import typer
from psycopg_pool import PoolTimeout
from rich.console import Console
from rich.table import Table

from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.bcb.sgs import SgsClient
from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import Settings, get_settings
from br_stats_agent.db import apply_schema, open_pool
from br_stats_agent.http import ApiError, JsonHttpClient, NullCache, ResponseCache
from br_stats_agent.ibge.agregados import AgregadosClient
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery
from br_stats_agent.ingest import IngestError, ingest_all
from br_stats_agent.scope import load_scope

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
    """Run a command, printing an API or database failure as one line instead of a traceback."""
    try:
        asyncio.run(main)
    except (ApiError, IngestError) as exc:
        errors.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except psycopg.OperationalError as exc:
        errors.print(f"[red]database unreachable: {exc}[/red]")
        raise typer.Exit(code=1) from exc


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date") from exc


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


@app.command("ingest")
def ingest() -> None:
    """Load the SIDRA catalogue, the scope tables' metadata and every place. Rerunnable."""

    async def run() -> None:
        settings = get_settings()
        await apply_schema(settings.database_url)
        async with (
            response_cache(settings) as cache,
            open_pool(settings.database_url, max_size=2) as pool,
            _http(settings, settings.servicodados_base_url, cache) as http,
        ):
            report = await ingest_all(
                pool, AgregadosClient(http), LocalidadesClient(http), load_scope()
            )
        catalogue, places = report.catalogue, report.places
        console.print(
            f"catalogue: {catalogue.tables:,} tables in {catalogue.surveys} surveys, "
            f"full metadata for {catalogue.tables_with_metadata}"
        )
        console.print(f"places: {places.states} states, {places.municipalities:,} municipalities")
        console.print(f"names in more than one state: {len(report.ambiguous_names)}")
        for name in report.ambiguous_names:
            console.print(f"  {name.normalized_name}  ({', '.join(name.states)})")

    _run(run())


@app.command("sgs")
def sgs(
    code: Annotated[int, typer.Argument(help="SGS series code, e.g. 1 for the dollar (venda)")],
    start: Annotated[str | None, typer.Option(help="First day, YYYY-MM-DD")] = None,
    end: Annotated[str | None, typer.Option(help="Last day, YYYY-MM-DD. Defaults to today")] = None,
    last: Annotated[int | None, typer.Option(help="The last N observations instead")] = None,
) -> None:
    """One Banco Central SGS series, by date range or the last N observations."""
    if (start is None) == (last is None):
        raise typer.BadParameter("give either --start or --last")

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            _http(settings, settings.bcb_api_base_url, cache) as http,
        ):
            client = SgsClient(http)
            if last is not None:
                observations = await client.latest(code, last)
            else:
                assert start is not None
                last_day = _parse_date(end) if end is not None else date.today()
                observations = await client.series(code, _parse_date(start), last_day)
        if not observations:
            console.print("[yellow]no observations in this range[/yellow]")
            return
        output = Table("date", "value")
        for observation in observations:
            output.add_row(observation.date.isoformat(), str(observation.value))
        console.print(output)

    _run(run())


@app.command("focus")
def focus(
    indicator: Annotated[str, typer.Argument(help="Focus indicator, e.g. IPCA or Selic")],
    collection_date: Annotated[str, typer.Argument(help="Collection date, YYYY-MM-DD")],
) -> None:
    """The annual Focus expectations for one indicator collected on one date."""
    day = _parse_date(collection_date)

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            _http(settings, settings.olinda_base_url, cache) as http,
        ):
            rows = await OlindaClient(http).annual_expectations(indicator, day)
        if not rows:
            console.print(
                f"[yellow]no {indicator!r} expectations collected on {day.isoformat()}[/yellow]"
            )
            return
        with_detail = any(row.indicator_detail for row in rows)
        columns = ["target year", "median", "mean", "min", "max", "respondents", "base"]
        output = Table(*(["detail"] if with_detail else []), *columns)
        for row in rows:
            cells = [
                str(row.reference_year),
                _shown(row.median),
                _shown(row.mean),
                _shown(row.minimum),
                _shown(row.maximum),
                _shown(row.respondents),
                str(row.calculation_base),
            ]
            output.add_row(*([row.indicator_detail or ""] if with_detail else []), *cells)
        console.print(f"[bold]{indicator}[/bold], collected on {day.isoformat()}")
        console.print(output)

    _run(run())


def _shown(value: object) -> str:
    return "-" if value is None else str(value)


if __name__ == "__main__":
    app()
