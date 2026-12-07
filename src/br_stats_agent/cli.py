"""The bsa command: data queries, ingestion, search and evaluation."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args
from uuid import uuid4

import psycopg
import typer
from anthropic import APIError as AnthropicError
from anthropic import AsyncAnthropicBedrock
from botocore.exceptions import BotoCoreError, ClientError
from psycopg_pool import PoolTimeout
from rich.console import Console
from rich.table import Table

from br_stats_agent.agent.graph import Ablation
from br_stats_agent.agent.system import AgentSystem
from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.bcb.sgs import SgsClient
from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import Settings, get_settings
from br_stats_agent.db import apply_schema, open_pool
from br_stats_agent.evals.baseline import BedrockBaseline
from br_stats_agent.evals.compare import RunInfo, load_entry, write_info
from br_stats_agent.evals.compare import markdown as comparison_markdown
from br_stats_agent.evals.dataset import ci_subset, review_sheet, split
from br_stats_agent.evals.gate import Baseline, baseline_of, check
from br_stats_agent.evals.harness import Result, System, load_results, run_once, write_results
from br_stats_agent.evals.judge import (
    BedrockVerdict,
    agreement,
    judge_results,
    label_sheet,
    load_judgments,
    with_section,
    write_judgments,
)
from br_stats_agent.evals.judge import markdown as faithfulness_markdown
from br_stats_agent.evals.measures import CATEGORIES
from br_stats_agent.evals.paraphrase import BedrockChat, Paraphraser, StateName
from br_stats_agent.evals.questions import (
    DEFAULT_OUTPUT,
    QUESTIONS_DIR,
    GeneratedQuestion,
    GenerationError,
    QuestionGenerator,
    category_counts,
    load_catalog,
    load_out_of_scope,
    load_questions,
    write_jsonl,
)
from br_stats_agent.evals.report import failures, markdown
from br_stats_agent.evals.retrieval import (
    DEFAULT_CASES,
    evaluate,
    load_cases,
    markdown_table,
    unknown_keys,
)
from br_stats_agent.http import ApiError, JsonHttpClient, NullCache, ResponseCache
from br_stats_agent.ibge.agregados import AgregadosClient
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery
from br_stats_agent.ingest import IngestError, ingest_all
from br_stats_agent.scope import load_scope
from br_stats_agent.search.documents import load_documents
from br_stats_agent.search.embeddings import TitanEmbedder
from br_stats_agent.search.hybrid import MODES, Mode, Searcher
from br_stats_agent.search.index import build_index

app = typer.Typer(no_args_is_help=True, help="Brazilian Statistics Assistant")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance")
app.add_typer(db_app, name="db")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluations")
app.add_typer(eval_app, name="eval")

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
    except (ApiError, IngestError, GenerationError) as exc:
        errors.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except psycopg.OperationalError as exc:
        errors.print(f"[red]database unreachable: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    except (BotoCoreError, ClientError, AnthropicError) as exc:
        errors.print(f"[red]Bedrock: {exc}[/red]")
        raise typer.Exit(code=1) from exc


def _embedder(settings: Settings) -> TitanEmbedder:
    return TitanEmbedder.for_region(settings.aws_region, settings.embedding_model)


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date") from exc


@db_app.command("init")
def db_init() -> None:
    """Apply the database schema. Idempotent."""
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
    """Load the catalogue, scope metadata and places, then build the search index. Rerunnable."""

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

        async with open_pool(settings.database_url, max_size=2) as pool:
            documents = await load_documents(pool, load_scope())
            counts = await build_index(
                pool,
                _embedder(settings),
                documents,
                progress=lambda done, total: errors.print(
                    f"[dim]embedded {done:,} of {total:,}[/dim]"
                ),
            )
        console.print(
            f"search index: {counts.documents:,} documents, {counts.embedded:,} embedded, "
            f"{counts.removed:,} removed"
        )

    _run(run())


@app.command("sgs")
def sgs(
    code: Annotated[int, typer.Argument(help="SGS series code, e.g. 1 for the dollar (venda)")],
    start: Annotated[str | None, typer.Option(help="First day, YYYY-MM-DD")] = None,
    end: Annotated[str | None, typer.Option(help="Last day, YYYY-MM-DD. Defaults to today")] = None,
    last: Annotated[int | None, typer.Option(min=1, help="The last N observations instead")] = None,
) -> None:
    """One Banco Central SGS series, by date range or the last N observations."""
    if (start is None) == (last is None):
        raise typer.BadParameter("give either --start or --last")
    if last is not None and end is not None:
        raise typer.BadParameter("--end goes with --start, not with --last")
    first_day = _parse_date(start) if start is not None else None
    last_day = _parse_date(end) if end is not None else date.today()
    if first_day is not None and first_day > last_day:
        raise typer.BadParameter(f"--start {first_day} is after the last day, {last_day}")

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
                assert first_day is not None
                observations = await client.series(code, first_day, last_day)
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


@app.command("search")
def search(
    query: Annotated[str, typer.Argument(help="A question or keywords, in Portuguese")],
    mode: Annotated[Mode, typer.Option(help="vector, text or hybrid")] = "hybrid",
    limit: Annotated[int, typer.Option(min=1, help="How many results")] = 10,
    include_discontinued: Annotated[
        bool, typer.Option("--all", help="Include discontinued tables")
    ] = False,
) -> None:
    """Search the SIDRA tables, SGS series and Focus indicators."""

    async def run() -> None:
        settings = get_settings()
        async with open_pool(settings.database_url, max_size=2) as pool:
            hits = await Searcher(pool, _embedder(settings)).search(
                query, mode=mode, limit=limit, include_discontinued=include_discontinued
            )
        if not hits:
            console.print("[yellow]no results[/yellow]")
            return
        output = Table("key", "scope", "ended", "score", "title")
        for hit in hits:
            output.add_row(
                hit.key,
                "yes" if hit.in_scope else "",
                "yes" if hit.discontinued else "",
                f"{hit.score:.4f}",
                hit.title,
            )
        console.print(output)

    _run(run())


@eval_app.command("retrieval")
def eval_retrieval(
    cases_path: Annotated[
        Path, typer.Option("--cases", help="The retrieval set, a YAML list of cases")
    ] = DEFAULT_CASES,
    show_misses: Annotated[
        bool, typer.Option("--misses", help="List the queries each mode missed")
    ] = False,
) -> None:
    """Recall@5 and top-1 accuracy of vector, text and hybrid search on the retrieval set."""
    cases = load_cases(cases_path)

    async def run() -> None:
        settings = get_settings()
        async with open_pool(settings.database_url, max_size=2) as pool:
            async with pool.connection() as conn:
                rows = await (
                    await conn.execute("SELECT kind || ':' || source_id FROM search_document")
                ).fetchall()
            unknown = unknown_keys(cases, {row[0] for row in rows})
            if unknown:
                errors.print(f"[red]expected documents not in the index: {unknown}[/red]")
                raise typer.Exit(code=1)
            reports = await evaluate(Searcher(pool, _embedder(settings)), cases, MODES)
        console.print(f"{len(cases)} queries\n")
        console.print(markdown_table(reports), markup=False)
        if show_misses:
            for report in reports:
                console.print(f"\n[bold]{report.mode}[/bold] missed {len(report.misses())}")
                for miss in report.misses():
                    console.print(f"  {miss.case.query}", markup=False)
                    console.print(
                        f"    expected {', '.join(miss.case.expected)}; "
                        f"got {', '.join(miss.ranked) or '-'}",
                        markup=False,
                    )

    _run(run())


@eval_app.command("generate")
def eval_generate(
    count: Annotated[int, typer.Option(min=1, help="How many questions")] = 400,
    seed: Annotated[
        int, typer.Option(help="Random seed; the same seed draws the same questions")
    ] = 0,
    paraphrase: Annotated[
        bool, typer.Option(help="Rewrite each question with the LLM; cached paraphrases are free")
    ] = True,
    out: Annotated[Path, typer.Option(help="Where to write the questions, as JSON lines")] = (
        DEFAULT_OUTPUT
    ),
) -> None:
    """Generate questions in all eight categories, with their expected answers."""
    out_of_scope = load_out_of_scope()

    async def run() -> None:
        settings = get_settings()
        async with (
            response_cache(settings) as cache,
            open_pool(settings.database_url, max_size=2) as pool,
            _http(settings, settings.servicodados_base_url, cache) as ibge,
            _http(settings, settings.sidra_base_url, cache) as sidra,
            _http(settings, settings.bcb_api_base_url, cache) as bcb,
            _http(settings, settings.olinda_base_url, cache) as olinda,
        ):
            catalog = await load_catalog(pool, AgregadosClient(ibge))
            generator = QuestionGenerator(
                catalog,
                SidraClient(sidra),
                SgsClient(bcb),
                OlindaClient(olinda),
                seed=seed,
                today=date.today(),
                out_of_scope=out_of_scope,
            )
            questions = await generator.generate(category_counts(count))
        if paraphrase:
            # Bedrock throttles bursts, so the SDK waits and retries more than its default.
            client = AsyncAnthropicBedrock(aws_region=settings.llm_region, max_retries=8)
            paraphraser = Paraphraser(
                BedrockChat(client, settings.paraphrase_model),
                settings.paraphrase_model,
                [StateName(s.state or "", s.name) for s in catalog.states],
            )
            questions = await paraphraser.paraphrase_all(questions)
        write_jsonl(questions, out)
        output = Table("category", "questions", "paraphrased")
        for category in CATEGORIES:
            items = [q for q in questions if q.category == category]
            rewritten = sum(q.paraphrase_style is not None for q in items)
            output.add_row(category, str(len(items)), str(rewritten))
        console.print(output)
        console.print(f"wrote {len(questions)} questions to {out}")

    _run(run())


@eval_app.command("split")
def eval_split(
    source: Annotated[Path, typer.Option(help="The generated questions")] = DEFAULT_OUTPUT,
    seed: Annotated[int, typer.Option(help="Random seed of the split and the samples")] = 0,
    ci_per_category: Annotated[int, typer.Option(min=1, help="CI questions per category")] = 5,
    review: Annotated[int, typer.Option(min=1, help="Questions in the hand-check sheet")] = 50,
) -> None:
    """Split the questions into dev and test, take the CI set from dev, write a review sheet."""
    questions = load_questions(source)
    halves = split(questions, seed=seed)
    try:
        ci = ci_subset(halves.dev, per_category=ci_per_category, seed=seed)
        sheet = review_sheet(questions, count=review, seed=seed)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    folder = source.parent
    write_jsonl(halves.dev, folder / "dev.jsonl")
    write_jsonl(halves.test, folder / "test.jsonl")
    write_jsonl(ci, folder / "ci.jsonl")
    (folder / "review.csv").write_text(sheet, encoding="utf-8")
    output = Table("category", "dev", "test", "ci")
    for category in CATEGORIES:
        output.add_row(
            category,
            *(
                str(sum(q.category == category for q in part))
                for part in (halves.dev, halves.test, ci)
            ),
        )
    output.add_row("total", str(len(halves.dev)), str(len(halves.test)), str(len(ci)))
    console.print(output)
    console.print(f"wrote dev.jsonl, test.jsonl, ci.jsonl and review.csv to {folder}")


RUNS_DIR = QUESTIONS_DIR.parent / "runs"


@eval_app.command("run")
def eval_run(
    question_set: Annotated[
        str, typer.Option("--set", help="dev, test, ci or all, from benchmark/questions")
    ] = "dev",
    runs: Annotated[int, typer.Option(min=1, help="How many times to run the set")] = 1,
    concurrency: Annotated[int, typer.Option(min=1, help="Questions in flight at once")] = 4,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Only the first N questions, for a quick check")
    ] = None,
    system_name: Annotated[
        Literal["baseline", "agent"], typer.Option("--system", help="baseline or agent")
    ] = "baseline",
    model: Annotated[str | None, typer.Option(help="Bedrock model id")] = None,
    without: Annotated[
        list[str] | None,
        typer.Option(help="Turn off part of the agent: verifier, place-resolver, hybrid-search"),
    ] = None,
    name: Annotated[
        str | None, typer.Option(help="Run folder name; date, system and set if omitted")
    ] = None,
) -> None:
    """Run the baseline or the agent over a question set and write its results and report."""
    path = QUESTIONS_DIR / f"{question_set}.jsonl"
    if not path.exists():
        raise typer.BadParameter(f"no question set {path}")
    questions = load_questions(path)[:limit]
    settings = get_settings()
    if system_name == "agent":
        if model:
            settings = settings.model_copy(update={"agent_model": model})
        model_id = settings.agent_model
    else:
        model_id = model or settings.baseline_model
    if without and system_name != "agent":
        raise typer.BadParameter("--without needs --system agent")
    unknown = set(without or []) - set(get_args(Ablation))
    if unknown:
        raise typer.BadParameter(f"--without takes {', '.join(get_args(Ablation))}")
    ablations = cast(frozenset[Ablation], frozenset(without or []))
    folder = RUNS_DIR / (name or f"{date.today().isoformat()}-{system_name}-{question_set}")
    if (folder / "results.jsonl").exists():
        raise typer.BadParameter(f"{folder} already holds a run; pass another --name")

    async def run() -> None:
        async with AsyncExitStack() as stack:
            if system_name == "agent":
                system: System = await stack.enter_async_context(
                    AgentSystem(settings, without=ablations)
                )
            else:
                system = BedrockBaseline.for_region(settings.llm_region, model_id)
            results = await _run_set(system, questions, runs, concurrency)
        write_results(results, folder / "results.jsonl")
        write_info(RunInfo(system_name, model_id, question_set, sorted(ablations)), folder)
        details = [f"model: `{model_id}`", f"run on {date.today().isoformat()}"]
        if ablations:
            details.append("without: " + ", ".join(sorted(ablations)))
        report = markdown(
            results, title=f"{system_name.capitalize()} on the {question_set} set", details=details
        )
        report += "\n## Wrong answers, first run\n\n" + failures(results)
        (folder / "report.md").write_text(report, encoding="utf-8")
        console.print(report.split("\n## Wrong")[0], markup=False)
        console.print(f"wrote {folder}")

    _run(run())


async def _run_set(
    system: System, questions: list[GeneratedQuestion], runs: int, concurrency: int
) -> list[Result]:
    results: list[Result] = []
    for number in range(1, runs + 1):
        results += await run_once(
            system,
            questions,
            run=number,
            concurrency=concurrency,
            progress=lambda done, total: (
                errors.print(f"[dim]run {number}: {done} of {total}[/dim]")
                if done % 20 == 0 or done == total
                else None
            ),
        )
    return results


@app.command("ask")
def ask(
    question: Annotated[str, typer.Argument(help="A question in Portuguese")],
    show_steps: Annotated[
        bool, typer.Option("--steps", help="Show the route, the plan and the facts")
    ] = False,
) -> None:
    """Ask the agent one question."""

    async def run() -> None:
        async with AgentSystem(get_settings()) as agent:
            thread = uuid4().hex
            state = await agent.run(question, thread)
            while "options" in state:
                console.print(f"[bold]clarify[/bold]: {state['text']}")
                for index, option in enumerate(state["options"], start=1):
                    console.print(f"  {index}. {option}")
                choice = typer.prompt("Escolha")
                state = await agent.resume(thread, choice)
        if show_steps:
            console.print(f"[dim]route: {state.get('destination')}[/dim]")
            if "plan" in state:
                console.print(f"[dim]plan: {state['plan'].model_dump(exclude_none=True)}[/dim]")
            if state.get("plan_attempts", 0) > 1:
                console.print(f"[dim]plan attempts: {state['plan_attempts']}[/dim]")
            for error in state.get("errors", []):
                console.print(f"[dim]plan error: {error}[/dim]")
            for fact in state.get("facts", []):
                console.print(f"[dim]fact: {fact.label} = {fact.value} {fact.unit}[/dim]")
            if "verification" in state:
                console.print(f"[dim]answer written by: {state['verification']}[/dim]")
        console.print(f"[bold]{state['behavior']}[/bold]: {state['text']}", markup=True)

    _run(run())


@app.command("chat")
def chat() -> None:
    """Talk with the assistant: follow-ups, clarifications and what it can answer. An
    empty line ends the conversation."""

    async def run() -> None:
        async with AgentSystem(get_settings()) as agent:
            thread = uuid4().hex
            while message := typer.prompt("você", default="", show_default=False).strip():
                async for event in agent.chat(thread, message):
                    if event.kind == "step":
                        detail = ", ".join(f"{k}={v}" for k, v in event.data.items() if k != "tool")
                        console.print(f"[dim]{event.data['tool']}: {detail}[/dim]")
                    else:
                        console.print(event.data["text"], markup=False)

    _run(run())


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option(help="Address to bind")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on")] = 8000,
) -> None:
    """Serve the HTTP API: POST /chat, /ask and /resume stream server-sent events."""
    import uvicorn

    from br_stats_agent.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


@app.command("mcp")
def mcp() -> None:
    """Serve the search, the scope tables and the agent as MCP tools, over stdio."""
    from br_stats_agent.mcp_server import create_server

    create_server(lambda: AgentSystem(get_settings())).run()


def _run_folder(folder: Path) -> Path:
    if not (folder / "results.jsonl").exists():
        raise typer.BadParameter(f"no results.jsonl in {folder}")
    return folder


@eval_app.command("compare")
def eval_compare(
    folders: Annotated[list[Path], typer.Argument(help="Run folders, one per model or variant")],
    output: Annotated[
        Path | None, typer.Option("--out", help="Also write the comparison to this file")
    ] = None,
) -> None:
    """Compare runs side by side and choose the production model with the written rule."""
    report = comparison_markdown([load_entry(_run_folder(folder)) for folder in folders])
    console.print(report, markup=False, soft_wrap=True)
    if output is not None:
        output.write_text(report, encoding="utf-8")
        console.print(f"wrote {output}")


CI_BASELINE = QUESTIONS_DIR.parent / "ci-baseline.json"


@eval_app.command("gate")
def eval_gate(
    folder: Annotated[Path, typer.Argument(help="A run of the CI set")],
    update: Annotated[
        bool, typer.Option("--update", help="Store this run as the new baseline instead")
    ] = False,
) -> None:
    """Compare a run of the CI set with benchmark/ci-baseline.json, write gate.md next to
    the run, and exit 1 when a gated metric fell more than 2 points."""
    entry = load_entry(_run_folder(folder))
    if entry.info is None or entry.info.question_set != "ci":
        raise typer.BadParameter(f"{folder} is not a run of the ci set")
    if update:
        baseline_of(entry.results, entry.info.model).save(CI_BASELINE)
        console.print(f"wrote {CI_BASELINE}")
        return
    verdict = check(entry.results, Baseline.load(CI_BASELINE), entry.info.model)
    (folder / "gate.md").write_text(verdict.markdown, encoding="utf-8")
    console.print(verdict.markdown, markup=False, soft_wrap=True)
    if not verdict.passed:
        raise typer.Exit(1)


@eval_app.command("judge")
def eval_judge(
    folder: Annotated[Path, typer.Argument(help="A run folder, e.g. benchmark/runs/<name>")],
    run_number: Annotated[
        int | None, typer.Option("--run", min=1, help="Judge one run only; all runs if omitted")
    ] = 1,
    concurrency: Annotated[int, typer.Option(min=1, help="Replies judged at once")] = 4,
) -> None:
    """Judge the faithfulness of a run's replies and add it to the run's report."""
    folder = _run_folder(folder)
    results = load_results(folder / "results.jsonl")
    if run_number is not None:
        results = [r for r in results if r.run == run_number]
    questions = load_questions(DEFAULT_OUTPUT)
    settings = get_settings()

    async def run() -> None:
        judgments = await judge_results(
            BedrockVerdict.for_region(settings.llm_region, settings.judge_model),
            results,
            questions,
            concurrency=concurrency,
            progress=lambda done, total: (
                errors.print(f"[dim]judged {done} of {total}[/dim]")
                if done % 20 == 0 or done == total
                else None
            ),
        )
        write_judgments(judgments, folder / "judgments.jsonl")
        section = faithfulness_markdown(judgments, settings.judge_model)
        report = folder / "report.md"
        old = report.read_text(encoding="utf-8") if report.exists() else ""
        report.write_text(with_section(old, section), encoding="utf-8")
        console.print(section, markup=False)
        console.print(f"wrote {folder / 'judgments.jsonl'} and updated {report}")

    _run(run())


@eval_app.command("label-sheet")
def eval_label_sheet(
    folder: Annotated[Path, typer.Argument(help="A run folder with judgments.jsonl")],
    count: Annotated[int, typer.Option(min=1, help="Replies to label")] = 30,
    seed: Annotated[int, typer.Option(help="Random seed of the sample")] = 0,
) -> None:
    """Write labels.csv: judged claims with an empty column for a human verdict."""
    folder = _run_folder(folder)
    if not (folder / "judgments.jsonl").exists():
        raise typer.BadParameter(f"no judgments.jsonl in {folder}; run bsa eval judge first")
    sheet = label_sheet(
        load_judgments(folder / "judgments.jsonl"),
        load_results(folder / "results.jsonl"),
        count=count,
        seed=seed,
    )
    (folder / "labels.csv").write_text(sheet, encoding="utf-8")
    console.print(f"wrote {folder / 'labels.csv'}: fill the human column with yes or no")


@eval_app.command("agreement")
def eval_agreement(
    sheet: Annotated[Path, typer.Argument(help="A filled labels.csv")],
) -> None:
    """How often the judge agrees with the human labels, and Cohen's kappa."""
    result = agreement(sheet.read_text(encoding="utf-8"))
    if not result.labels:
        raise typer.BadParameter("no claim has both a judge and a human label")
    kappa = "n/a" if result.kappa is None else f"{result.kappa:.2f}"
    console.print(f"{result.labels} claims, agreement {result.agreement:.1%}, kappa {kappa}")


def _shown(value: object) -> str:
    return "-" if value is None else str(value)


if __name__ == "__main__":
    app()
