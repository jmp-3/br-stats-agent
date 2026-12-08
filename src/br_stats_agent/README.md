# br_stats_agent

This package answers questions about Brazilian official statistics. It is built in
layers, and each layer imports only the layers below it.

| Layer | Contents |
|---|---|
| Entry points | `cli.py`, `api.py` and `web/` (FastAPI and the web page), `mcp_server.py` (MCP tools), `evals/` (retrieval evaluation, question generator, harness and CI gate) |
| Agent | `agent/` (graph, planner, compute, numeric verifier, chat), `tracing.py` (spans to AWS X-Ray) |
| Search | `search/` (hybrid search over tables and series), `ingest.py` (loads the catalogue and places into Postgres) |
| Data | `ibge/`, `bcb/` (Banco Central), `http.py`, `cache.py`, `db.py`, `schema.sql`, `config.py`, `text.py`, `scope.py`, `scope.yaml` |

The rest of this README describes the data layer and the ingestion.

## Data layer

Every request follows the same path. `get_settings` reads the environment. `open_pool`
opens a Postgres pool. `PostgresResponseCache` wraps that pool. `JsonHttpClient` takes
the cache and adds timeouts, retries and one cache lookup per request. A client in
`ibge/` or `bcb/` takes the HTTP client and returns typed rows. `cli.py` wires all of this
together for one query at a time.

    .../br_stats_agent
    ├── agent
    │   ├── __init__.py
    │   ├── catalog.py
    │   ├── chat.py
    │   ├── compute.py
    │   ├── format.py
    │   ├── graph.py
    │   ├── llm.py
    │   ├── plan.py
    │   ├── subjects.py
    │   ├── system.py
    │   ├── validate.py
    │   ├── verify.py
    │   └── README.md
    ├── bcb
    │   ├── __init__.py
    │   ├── olinda.py
    │   ├── sgs.py
    │   └── README.md
    ├── evals
    │   ├── __init__.py
    │   ├── baseline.py
    │   ├── compare.py
    │   ├── dataset.py
    │   ├── gate.py
    │   ├── harness.py
    │   ├── judge.py
    │   ├── measures.py
    │   ├── paraphrase.py
    │   ├── questions.py
    │   ├── report.py
    │   ├── retrieval.py
    │   ├── retrieval.yaml
    │   ├── scoring.py
    │   ├── wording.py
    │   └── README.md
    ├── ibge
    │   ├── __init__.py
    │   ├── agregados.py
    │   ├── localidades.py
    │   ├── sidra.py
    │   └── README.md
    ├── search
    │   ├── __init__.py
    │   ├── documents.py
    │   ├── embeddings.py
    │   ├── hybrid.py
    │   ├── index.py
    │   └── README.md
    ├── web
    │   └── index.html
    ├── __init__.py
    ├── api.py
    ├── cache.py
    ├── cli.py
    ├── config.py
    ├── db.py
    ├── http.py
    ├── ingest.py
    ├── mcp_server.py
    ├── schema.sql
    ├── scope.py
    ├── scope.yaml
    ├── text.py
    ├── tracing.py
    └── README.md

Subfolders:
- `agent`: the LangGraph graph that routes, searches, plans, fetches, computes and
  answers. See its README for the details.
- `bcb`: contains one client for each of the two Banco Central APIs: SGS and Olinda.
  See its README for the details.
- `evals`: scores the search on a set of 96 queries with known answers, and
  generates the benchmark questions with exact expected answers and splits them into
  development, test and CI sets. See its README for the details.
- `ibge`: contains one client for each of the three IBGE APIs: SIDRA, Agregados and
  Localidades. See its README for the details.
- `search`: indexes every SIDRA table, SGS series and Focus indicator, and finds the
  ones that answer a question with hybrid vector and full-text search. See its README
  for the details.
- `web`: the chat page the API serves at `/`.

Files:
- `config.py`: keeps every environment-specific value out of the code, such as the
  database URL, the API hosts and the retry limits, so the same package runs locally
  and in CI with nothing but environment variables changed.
- `http.py`: puts all outbound HTTP behind one client, so timeouts, retries,
  caching and error classification behave the same way for every upstream API. It defines
  the class `JsonHttpClient`, an async context manager over `httpx.AsyncClient` whose
  async method `get_json(path, params, use_cache=True)` checks the cache, retries
  transport errors and HTTP 408, 425, 429 and 5xx with tenacity's exponential backoff
  and jitter, and returns the decoded JSON, along with the protocol `ResponseCache`,
  the class `NullCache`, the function `cache_key_for(url)` and the exception classes
  `ApiError` and `ApiUnavailableError`, which carry the attributes `status_code` and
  `detail`.
- `cache.py`: allows persistence of raw API responses in Postgres, so a repeated query costs
  no request and an evaluation run keeps working while IBGE is down. It defines the class `PostgresResponseCache(pool, ttl_seconds)`,
  whose async method `get(cache_key)` returns the unexpired JSONB payload from
  `http_cache` and whose async method `set(cache_key, url, payload)` writes it with an `INSERT ... ON CONFLICT
  DO UPDATE`.
- `db.py`: executes the connection pool and the schema, so every component reaches
  Postgres the same way and a new database is initialized from one idempotent file. It defines the function `open_pool(database_url, *, min_size=1, max_size=8)`,
  which returns an unopened psycopg `AsyncConnectionPool`, and the async function
  `apply_schema(database_url)`, which
  runs `schema.sql`, which ships with the package, over an autocommit connection.
- `text.py`: defines when two names are equal, so
  "sao paulo" finds São Paulo regardless of accents, case or spacing. It defines the function `normalize(value)`, which applies Unicode NFKD decomposition, drops
  the combining marks, collapses whitespace with a regex and casefolds the result,
  and the function `normalize_for_search(value)`, which also drops a hyphen between a
  letter and a digit, so a query for "IPCA-15" matches the title "IPCA15".
- `scope.yaml`: lists the statistics in scope, so ingestion and search read one list
  instead of hard-coding table ids. It holds the keys `ibge_surveys` (id and topic;
  every active table of the survey is in scope), `ibge_tables` (id and topic, for a
  single table), `sgs_series` (code, topic, title and frequency) and
  `focus_indicators` (Olinda's indicator names). 18 surveys and the 2022 Census
  population table make 171 SIDRA tables.
- `scope.py`: turns `scope.yaml` into typed objects and rejects a misspelt key, so a
  typo fails at load time instead of silently dropping a table. It defines the
  pydantic models `Scope`, `ScopeSurvey`, `ScopeTable` and `ScopeSeries`, the methods
  `Scope.table_ids()` and `Scope.survey_ids()`, the function `parse_scope(text)` and the cached function
  `load_scope()`, which reads the file shipped inside the package.
- `ingest.py`: copies the SIDRA catalogue, the metadata of the scope tables and every
  place into Postgres, so search and the query validator read them without a request.
  It defines the function `scope_tables(surveys, table_ids, survey_ids)`, which turns
  the scope into table ids, the async functions
  `ingest_catalogue(pool, agregados, table_ids, survey_ids)`, which fetches the
  metadata one table at a time with a short pause between requests,
  `ingest_places(pool, localidades)`, `ambiguous_names(pool)` and
  `ingest_all(pool, agregados, localidades, scope)`, the frozen dataclasses
  `IngestReport`, `CatalogueCounts`, `PlaceCounts` and `AmbiguousName`, and the
  exception class `IngestError`.
- `cli.py`: the composition root for manual use, wiring the settings, the cache and
  the clients together so one query can run against the live APIs from a terminal. It
  defines `app`, the `typer.Typer` instance installed as the `bsa` command, one function
  per command (`bsa --help` and `bsa eval --help` list them), and the async context
  manager function `response_cache(settings)`, which yields a `PostgresResponseCache`,
  or a `NullCache` when the pool cannot connect within two seconds.
- `api.py`: the HTTP API. `POST /chat`, `/ask` and `/resume` stream server-sent events,
  and `/` serves the web page. The main README describes the events.
- `mcp_server.py`: the agent, the search and the scope tables' descriptions as four MCP
  tools over stdio, listed in the main README.
- `tracing.py`: OpenTelemetry spans for each request and each step, sent to AWS X-Ray
  when `BSA_TRACING` is on.
- `schema.sql`: the whole Postgres schema, idempotent, applied by `bsa db init`.

## Ingestion

`bsa ingest` applies the schema, runs `ingest_all` and then builds the search index
(see `search/README.md`). Each ingestion step fetches
everything first and writes it in one transaction. It upserts every row it fetched
and deletes the rows the API no longer returns. A run on an empty database and a
rerun on a populated one end in the same state.

| Postgres object | Contents |
|---|---|
| `sidra_survey`, `sidra_table` | every survey and table in the Agregados catalogue |
| `sidra_table_metadata` | levels, periods and the full parsed metadata of the scope tables |
| `state`, `municipality` | every state, and every municipality with its normalized name |
| `ambiguous_municipality_name` | a view of the normalized names found in more than one state |

On 27 November 2026 the catalogue held 9,351 tables in 70 surveys. Brazil had 5,571
municipalities, and 240 normalized names belonged to municipalities in more than
one state. "bom jesus" is in five: PB, PI, RN, RS and SC.

## Example Usage

```python
import asyncio

from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import get_settings
from br_stats_agent.db import apply_schema, open_pool
from br_stats_agent.http import ApiError, ApiUnavailableError, JsonHttpClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery


async def main() -> None:
    settings = get_settings()
    await apply_schema(settings.database_url)

    async with open_pool(settings.database_url) as pool:
        await pool.open()
        cache = PostgresResponseCache(pool, ttl_seconds=settings.cache_ttl_seconds)

        async with JsonHttpClient(
            settings.sidra_base_url,
            timeout=settings.http_timeout_seconds,
            max_attempts=settings.http_max_attempts,
            user_agent=settings.user_agent,
            cache=cache,
        ) as http:
            query = SidraQuery("4709", "n6", "3509502", ["93"], ["2022"])
            try:
                rows = await SidraClient(http).values(query)
            except ApiUnavailableError:
                print("IBGE unreachable")
                return
            except ApiError as error:
                print("bad query:", error)
                return

            row = rows[0]
            # 1139047 Pessoas None
            print(row.value, row.unit, row.missing_reason)


asyncio.run(main())
```

The second run of that script makes no request to IBGE. The payload comes from
`http_cache`.
