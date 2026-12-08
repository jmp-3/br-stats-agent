# br-stats-agent

Answers questions in Portuguese about Brazilian official statistics (IBGE and
Banco Central), in a conversation. An answer gives the number, its unit, period and
place, the source table and a link, or says why the data does not exist and offers
something close that does.

Every number is fetched from the official APIs and computed in code, and a verifier
rejects any reply with a number the data does not have. On a benchmark of 400
questions built from those APIs, the agent gets 80.7% of the numbers right with
Claude Haiku 4.5, against 2.9% for a model answering on its own. A pull request that
changes the agent or the search is gated on that benchmark.

<div align="center">
  <video src="https://github.com/user-attachments/assets/75befcd0-bc32-4d8a-a442-aff6067a5eb1" width="600" controls></video>
</div>

# System Overview

```mermaid
%%{init: {"themeVariables": {"fontSize": "26px"}, "flowchart": {"useMaxWidth": false, "padding": 30, "wrappingWidth": 320, "nodeSpacing": 100, "rankSpacing": 90}}}%%
flowchart TD
    user(["User"]) -- "<i>question</i>" --> api["CloudFront + WAF<br/>load balancer<br/>FastAPI on ECS Fargate"]
    api -- "<i>question</i>" --> chat["Chat agent<br/>LLM with tools"]
    chat -- "<i>answer</i>" --> api
    api -- "<i>answer</i>" --> user
    chat -- "<code>ask</code> / <code>choose</code>" --> workflow["LangGraph workflow<br/><code>route</code> → <code>search</code> → <code>plan</code><br/><code>validate</code> → <code>resolve</code> → <code>fetch</code><br/><code>answer</code> → <code>verify</code>"]
    chat -- "<code>search_tables</code><br/><code>describe_table</code>" --> lookup["Hybrid search<br/>table metadata"]
    workflow --> lookup
    workflow -- "<code>fetch</code>" --> apis["IBGE SIDRA<br/>BCB SGS · Focus"]
    lookup --> pg[("Postgres + pgvector<br/>catalogue · places<br/>search index · API cache<br/>conversations")]
    workflow --> pg
    subgraph bedrock["Amazon Bedrock"]
        claude["Claude Haiku 4.5"]
        titan["Titan Embeddings v2"]
    end
    chat -.-> claude
    workflow -. "<code>route</code> · <code>plan</code> · <code>answer</code>" .-> claude
    lookup -. "<i>query embedding</i>" .-> titan
```

## Setup

Needs [uv](https://docs.astral.sh/uv/), Docker, and AWS credentials with Bedrock
access to Titan Text Embeddings v2 in us-east-1, which embeds the search index, and in
us-east-2 to Claude Haiku 4.5, which runs the agent, paraphrases the benchmark questions
and judges the faithfulness of replies, and to Amazon Nova 2 Lite, which answers them in
the baseline.

```bash
uv sync --all-groups
cp .env.example .env
docker compose up -d db     # Postgres with pgvector, host port 5433
uv run bsa db init          # applies the schema and creates the checkpoint tables
```

## Run

```bash
# Talk with the assistant: follow-ups, clarifications and what it covers
uv run bsa chat

# Ask the agent; --steps shows the route, the plan, its errors and the computed facts.
# A municipality name found in several states makes it ask which one.
uv run bsa ask "Quanto a produção de soja do Paraná mudou entre 2020 e 2023?" --steps

# Population of Campinas in the 2022 Census
uv run bsa values --table 4709 --level n6 --locations 3509502 --variables 93 --periods 2022

# Variables, classifications and territorial levels of a table
uv run bsa metadata 4709

# A municipality by code, or every match for a name
uv run bsa municipality 3509502
uv run bsa municipality "Bom Jesus"

# The dollar rate (SGS series 1, venda) over a range, or its last 5 days
uv run bsa sgs 1 --start 2024-01-02 --end 2024-01-05
uv run bsa sgs 1 --last 5

# The Focus IPCA forecasts collected on 14 March 2025, one row per target year
uv run bsa focus IPCA 2025-03-14

# Load the SIDRA catalogue, the scope tables' metadata and every place into Postgres,
# then build the search index
uv run bsa ingest

# Search the tables, series and Focus indicators: hybrid, vector or text
uv run bsa search "produção de soja no Mato Grosso"
uv run bsa search "dólar" --mode text
uv run bsa search "produção física industrial" --all   # include discontinued tables

# Recall@5 and top-1 accuracy of each search mode on the retrieval set
uv run bsa eval retrieval --misses

# 400 questions in eight categories with their expected answers, fetched from the
# APIs and paraphrased, into benchmark/questions/all.jsonl
uv run bsa eval generate --count 400 --seed 0

# The development, test and CI sets, and a sheet of 50 questions to check by hand
uv run bsa eval split --seed 0

# The baseline over the development set, 3 times, then the agent, into benchmark/runs/
uv run bsa eval run --set dev --runs 3
uv run bsa eval run --set dev --system agent --name agent-dev   # --name keeps runs apart

# The agent with another model, or with part of it turned off, then the runs side by side
uv run bsa eval run --set test --system agent --model us.anthropic.claude-sonnet-4-6 --name sonnet
uv run bsa eval run --set test --system agent --without verifier --name no-verifier
uv run bsa eval compare benchmark/runs/<run> benchmark/runs/<run> ...

# Judge the faithfulness of the first run, then sample 30 replies to label by hand
# and measure how often the judge agrees
uv run bsa eval judge benchmark/runs/<run>
uv run bsa eval label-sheet benchmark/runs/<run>
uv run bsa eval agreement benchmark/runs/<run>/labels.csv
```

`bsa --help` lists the commands, `bsa values --help` the flags.

## API

```bash
uv run bsa serve            # the web page at http://127.0.0.1:8000, docs at /docs
```

The page at `/` is a chat: each message lists the tools the assistant calls, then
shows its reply with the source link.

`POST /chat` streams server-sent events for one message of a conversation: a `step`
event for each tool the assistant calls, then an `answer` event. The next message with
the `thread_id` of the first answer continues the conversation, which is checkpointed
in Postgres. A `thread_id` is 32 hex digits the server made; any other is rejected.

```bash
curl -N localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "Qual o PIB de Campinas em 2021?"}'
# event: step      data: {"tool": "ask", "question": "Qual é o PIB de Campinas em 2021?"}
# event: answer    data: {"thread_id": "9f1c...", "text": "O PIB de Campinas em 2021 foi de ..."}

curl -N localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "e de Sorocaba?", "thread_id": "9f1c..."}'
```

`POST /ask` answers one question, outside a conversation. It streams one `step` event
as each node of the agent finishes, then an `answer` event, or a `clarify` event with
the options when a place name is ambiguous. A `clarify` is answered with `POST /resume`
and the same `thread_id`, even after a restart.

```bash
curl -N localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Qual a população de Bom Jesus no Censo 2022?"}'
# event: step      data: {"node": "route", "destination": "ibge"}
# ...
# event: clarify   data: {"thread_id": "4b2e...", "question": "Há mais de um município ...", "options": [...]}

curl -N localhost:8000/resume -H 'content-type: application/json' \
  -d '{"thread_id": "4b2e...", "choice": "Bom Jesus (RS)"}'
# ...
# event: answer    data: {"thread_id": "4b2e...", "behavior": "answer", "text": "...", "source": "..."}
```

The answer's text arrives whole, not token by token: the verifier checks its numbers
before it is sent, so a client never shows a number that is later taken back.

## MCP

`bsa mcp` serves four tools over stdio, for another agent to use:

| Tool | What it does |
|---|---|
| `ask(question)` | runs the agent: an answer with its evidence, a clarification with its options, or a refusal |
| `choose(thread_id, choice)` | answers a clarification from `ask` |
| `search_tables(query, limit)` | finds SIDRA tables, SGS series and Focus indicators, and says which are in scope |
| `describe_table(table_id)` | the variables, categories, levels and periods of a scope table |

For Claude Code:

```bash
claude mcp add br-stats -- uv run --project /path/to/br-stats-agent bsa mcp
```

For Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "br-stats": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/br-stats-agent", "bsa", "mcp"]
    }
  }
}
```

The server needs the database running and the same AWS credentials as `bsa ask`.
`npx @modelcontextprotocol/inspector uv run bsa mcp` opens the tools in MCP Inspector.

## Docker

```bash
docker compose up --build   # Postgres and the app, on http://localhost:8000
```

The app reads AWS credentials from `~/.aws`, mounted read-only; set `AWS_PROFILE` to
use another profile. It shares the database with the local setup, so the data loaded
by `bsa ingest` is already there.

## Tracing

With `BSA_TRACING=true`, each request to the agent is a trace in AWS X-Ray: one span
for the request and one for each step, with the model, tokens and cost of every call.
The request span carries the thread id, the question or the choice, the route and the
behavior of the reply; its duration is the latency.

```bash
BSA_TRACING=true docker compose up --build
```

The traces are in the CloudWatch console under Application Signals, Transaction
search. X-Ray accepts them once Transaction Search is turned on in the account, and the
credentials need `xray:PutSpans`.

## Deploy to AWS

`infra/` is the Terraform for one ECS Fargate task behind a load balancer, and RDS
Postgres 17 with pgvector. CloudFront serves the page over HTTPS on a cloudfront.net
address, with HSTS and the other security headers. The load balancer accepts requests
only from CloudFront and only with a secret header this distribution adds, so no other
distribution can reach it without the WAF. Between CloudFront and the load balancer
the traffic is HTTP: HTTPS there needs a domain of our own for the certificate. Both
sit in the default VPC's public subnets, with no NAT gateway. RDS encrypts its storage
and keeps the database password in Secrets Manager, and the task reads it from there
and connects over TLS. The task's role can call Bedrock and send traces to X-Ray.

```bash
cd infra
echo "admin_cidr = \"$(curl -s https://checkip.amazonaws.com)/32\"" > terraform.tfvars
curl -s https://api.github.com/repos/OWNER/br-stats-agent | jq -r \
  '"github_repository = \"\(.owner.login)@\(.owner.id)/\(.name)@\(.id)\""' >> terraform.tfvars
echo 'alert_email = "you@example.com"' >> terraform.tfvars
terraform init
terraform apply
```

`admin_cidr` is the one address, besides the app, allowed to reach the database.
`github_repository` is the repository whose deploy workflow may assume the deploy role,
written with ids as GitHub puts it in the workflow's token, and only from `main`.
`alert_email` gets an AWS Budgets alert when the month's spend, actual or forecast,
passes `monthly_budget_usd` (20 by default). A WAF on CloudFront answers 429 to an IP
that sends more than `questions_per_5_minutes` (20) requests to `/chat`, `/ask` and
`/resume` in five minutes. Copy the local database into RDS from the Postgres container:

```bash
SECRET=$(terraform output -raw db_secret_arn)
HOST=$(terraform output -raw db_address)
PASSWORD=$(aws secretsmanager get-secret-value --secret-id "$SECRET" \
  --query SecretString --output text | jq -r .password)
docker compose exec -T db pg_dump -U bsa -d bsa -Fc -f /tmp/bsa.dump
docker compose exec -T -e PGPASSWORD="$PASSWORD" db \
  pg_restore -h "$HOST" -U bsa -d bsa --no-owner --no-acl /tmp/bsa.dump
```

The Deploy workflow, run by hand from the Actions tab, builds the image, pushes it to
ECR and restarts the service. It signs in to AWS through GitHub's OIDC token, with the
role in the repository variable `AWS_DEPLOY_ROLE_ARN`:

```bash
terraform output deploy_role_arn
```

`terraform output url` is the address of the page. `terraform destroy` removes
everything, the database included, with no final snapshot.

## As a library

```python
import asyncio

from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery


async def main() -> None:
    query = SidraQuery(
        table="4709",  # Census population
        territorial_level="n6",  # n1=country, n3=state, n6=municipality
        locations="3509502",  # Campinas, or "all"
        variables=["93"],  # resident population
        periods=["2022"],
    )
    async with JsonHttpClient("https://apisidra.ibge.gov.br") as http:
        for row in await SidraClient(http).values(query):
            print(row.value, row.unit)  # 1139047 Pessoas


asyncio.run(main())
```

`src/br_stats_agent/ibge/README.md` covers tables, variables, territorial levels
and classifications. `src/br_stats_agent/bcb/README.md` covers SGS windows and Focus
dates. `src/br_stats_agent/search/README.md` covers the index and the search modes,
`src/br_stats_agent/evals/README.md` the retrieval set, its results, how the benchmark
questions are made and how replies are scored, and `src/br_stats_agent/agent/README.md`
the agent graph and its results. `benchmark/README.md` is the card of the question
dataset.

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

The suite needs no network. Tests marked `integration` need Postgres and are
skipped unless `BSA_DATABASE_URL` is set:

```bash
export BSA_DATABASE_URL=postgresql://bsa:bsa@localhost:5433/bsa
uv run pytest
```

Tests marked `live` hold scripted conversations with the real model, data and APIs,
and run only when asked:

```bash
BSA_LIVE=1 uv run pytest tests/test_chat_live.py
```

API responses come from fixtures in `tests/fixtures`, recorded from the live
APIs. To re-record them:

```bash
uv run python scripts/record_fixtures.py
```

Published values get revised, so a re-record can change a fixture and fail a
test.

### Evaluation gate

On a pull request that changes the agent, the search or the scope, the Evaluation gate
workflow runs the 40 questions of the CI set through the agent and comments the
results and their cost on the pull request. It fails when numeric accuracy or correct
refusals fall more than 2 points below `benchmark/ci-baseline.json`. The comment names
each question that went from right to wrong, or back, with its reply, and the run's
results are kept as the `eval-gate-results` artifact. Pull requests from forks are
skipped, as they get no AWS role.

The runner's database starts empty, so the workflow restores a dump of the catalogue
and the search index from a private bucket. After `terraform apply`, upload the dump
and set the repository variables `AWS_EVAL_ROLE_ARN` and `EVAL_BUCKET`:

```bash
docker compose exec -T db pg_dump -U bsa -d bsa -Fc --data-only \
  -t sidra_survey -t sidra_table -t sidra_table_metadata -t state -t municipality \
  -t search_document -t http_cache > ci.dump
aws s3 cp ci.dump "s3://$(terraform -chdir=infra output -raw eval_bucket)/ci.dump"
terraform -chdir=infra output eval_role_arn
```

Upload it again after `bsa ingest` changes the catalogue. A change that is meant to
move the numbers, such as a new model, updates the baseline in the same pull request:

```bash
uv run bsa eval run --set ci --system agent --concurrency 1 --name ci
uv run bsa eval gate benchmark/runs/ci --update
```

## Layout

```
src/br_stats_agent/
  README.md          the data layer, module by module
  config.py          settings from the environment and .env
  http.py            one async JSON client: timeouts, retries, caching
  cache.py           Postgres-backed cache of raw API responses
  db.py              connection pool, schema application
  schema.sql         the whole schema, idempotent
  text.py            name normalization (accents, case, whitespace)
  scope.yaml         the surveys, tables, series and indicators in scope
  scope.py           typed loader for scope.yaml
  ingest.py          loads the catalogue and places into Postgres
  cli.py             the bsa command
  api.py             the HTTP API, streaming server-sent events
  mcp_server.py      the search, the scope tables and the agent as MCP tools
  web/index.html     the web page
  tracing.py         OpenTelemetry spans sent to AWS X-Ray
  agent/
    README.md        the graph, its nodes and its results
    llm.py           model access through init_chat_model and Bedrock
    plan.py          the route and the query plan the model fills
    catalog.py       table metadata and places, read from Postgres
    validate.py      checks a plan against the table metadata
    compute.py       every number, in pandas
    verify.py        checks every number in an answer against the data
    format.py        numbers in Brazilian style
    graph.py         the LangGraph graph and its prompts
    chat.py          the conversation graph, which calls the agent as a tool
    system.py        the agent as a harness system
  search/
    README.md        documents, search modes, discontinued tables
    documents.py     one text per table, series and Focus indicator
    embeddings.py    Titan v2 embeddings through Bedrock
    index.py         writes documents and embeddings, re-embedding only changes
    hybrid.py        vector, full-text and hybrid search
  evals/
    README.md        the retrieval set, its results and the question generator
    retrieval.py     scores the search modes on the retrieval set
    retrieval.yaml   96 search queries with the documents that answer them
    measures.py      what questions may ask of each table, series and indicator
    wording.py       Portuguese wording of places, periods and dates
    questions.py     samples questions and computes their expected answers
    paraphrase.py    rewrites questions with an LLM and checks the rewrite
    dataset.py       the development, test and CI split
    scoring.py       scores a reply in code
    harness.py       runs a question set through a system
    report.py        the Markdown report of a run
    compare.py       runs side by side, and the rule that picks the model
    gate.py          a run of the CI set against the stored baseline
    baseline.py      one LLM call per question, with no data
    judge.py         an LLM judge of faithfulness, and its agreement with people
  bcb/
    README.md        SGS windows and Focus dates
    sgs.py           time series by SGS code
    olinda.py        Focus market expectations
  ibge/
    README.md        the IBGE vocabulary and query shapes
    sidra.py         /values queries and parsing
    agregados.py     table metadata
    localidades.py   states and municipalities
benchmark/
  README.md          the dataset card
  questions/
    out_of_scope.yaml  40 hand-written questions the assistant must refuse
    new_scope.yaml   13 former out-of-scope questions on tables now in scope
    all.jsonl        400 generated questions with their expected answers
    dev.jsonl        200 for development
    test.jsonl       200 for the final measurement
    ci.jsonl         40 from the development set, for the CI gate
    paraphrases.json cached LLM paraphrases
  ci-baseline.json   what the CI gate compares with
scripts/             fixture recording
tests/               suite and fixtures
infra/               Terraform: ECS Fargate, RDS, load balancer, CloudFront, deploy and eval roles
.github/workflows/   checks on every push, the evaluation gate, and the deploy
Dockerfile           the app image
```
