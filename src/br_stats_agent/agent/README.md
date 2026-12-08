# agent

This agent module answers a question in Portuguese with official statistics. It is a
LangGraph graph whose nodes each do one step, so each step can be tested and measured on
its own. The LLM routes the question, plans the data request and words the answer. Code
checks the plan, resolves the places, queries the APIs, computes every number and checks
every number in the answer.

A second, smaller graph holds a conversation and calls the first as a tool: see
[Chat](#chat).

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}, "flowchart": {"padding": 20, "wrappingWidth": 320}}}%%
flowchart TD
    route["`**route**
    The LLM sends the question to IBGE, Banco Central or out of scope`"]
    search["`**search**
    Hybrid search returns the 5 closest tables, series or indicators in scope`"]
    plan["`**plan**
    The LLM picks a table and its variable, category, level, places, periods and operation, or says none fits`"]
    validate["`**validate**
    Code checks the plan against the table metadata`"]
    resolve["`**resolve**
    Code finds each place, and asks which one when a name is in several states`"]
    fetch["`**fetch**
    Code calls SIDRA, SGS or Olinda and computes differences, changes and rankings`"]
    answer["`**answer**
    The LLM writes one to three sentences from the computed facts`"]
    verify["`**verify**
    Code checks every number against the data and adds the source`"]
    refuse["`**refuse**
    Out of scope, no table, a period not published yet, no data or an unknown place, with the reason`"]
    route --> search --> plan --> validate --> resolve --> fetch --> answer --> verify
    validate -. "error, at most 2 retries" .-> plan
    fetch -. "no value" .-> plan
    verify -. "1 retry" .-> answer
    route -.-> refuse
    plan -.-> refuse
    validate -.-> refuse
    fetch -.-> refuse
```

agent module is structured in the following way:

    .../agent
    ├── __init__.py
    ├── catalog.py
    ├── chat.py
    ├── compute.py
    ├── format.py
    ├── graph.py
    ├── llm.py
    ├── plan.py
    ├── subjects.py
    ├── system.py
    ├── validate.py
    ├── verify.py
    └── README.md

Files:
- `llm.py`: reaches the model through LangChain's `init_chat_model` and the Bedrock
  Converse API, and records the tokens of each call.
- `plan.py`: the `Route` and `QueryPlan` the model fills through structured output.
- `catalog.py`: the scope tables' metadata and every state and municipality, read from
  Postgres once. It describes the candidate tables to the planner and resolves place
  names to codes, with fuzzy matching for misspelled names.
- `validate.py`: checks a plan against the table metadata, and repairs what code can:
  a period written "2025Q2", "Brasil" given as a place or as the area of a ranking, a
  category's id given as the classification, and a rate already accumulated in the year
  asked to accumulate, which is read in December instead.
- `compute.py`: values, differences, rankings, changes and accumulations, in pandas.
- `verify.py`: checks that every number in an answer comes from the data and that every
  computed fact is in it.
- `format.py`: numbers in Brazilian style, as the answer writes them.
- `graph.py`: the nodes, the prompts and the graph.
- `system.py`: the agent as a harness `System`, holding the database pool, the API
  clients and the checkpointer for a whole run.
- `chat.py`: the conversation graph, its prompt and its tools.

Nodes:
- `route`: the model sends the question to IBGE, Banco Central or a refusal. It routes
  by topic only and is given today's date, so a period not published yet is not taken
  for a forecast. When unsure, it sends a statistic to an institution: the planner
  refuses later if no table measures it.
- `search`: hybrid search over the tables, series and indicators in scope.
- `plan`: the model fills a `QueryPlan`: the table and variable or the series, the
  level, the places, the periods and the operation. When no candidate measures what the
  question asks, it says so and the agent refuses. A reply that does not fit the plan's
  schema is asked again, and counts as one of the three attempts.
- `validate`: the variable, category and level must exist in the table, the places at
  that level, and the periods in its range and in the years the question names. A number
  index answers only a question about the index, a change or an accumulation; a quarter
  is not answered with one of its months; a ranking has one period. An error
  goes back to the planner with the message, at most twice, and the retry sees 10
  candidates instead of 5. A period after the table's last one is a refusal that names
  the latest period and its value.
- `resolve`: each place name becomes a code. A municipality name found in several
  states pauses the graph with LangGraph's `interrupt` to ask which one, and the user's
  reply resumes it. A state the model added but the question does not name is ignored.
- `fetch`: calls SIDRA, SGS or Olinda and computes the facts. A valid query that SIDRA
  has no value for, such as the population estimates for a census year, goes back to the
  planner like a validation error. The places the user already chose are kept.
  Values SIDRA gives in thousands (mil reais, mil pessoas, mil litros) are multiplied
  out, so an answer reads "72.946.910.000 reais".
- `answer`: the model writes one to three sentences from the facts.
- `verify`: every number in the answer must match a value or a computed fact within
  0.5%, or appear in the question or a period's name, and every fact must be stated. A
  failed answer is rewritten once with the problems listed; a second failure is replaced
  by the facts as code writes them. Code then appends the source and its link.

The facts and the values behind them are returned as the answer's `evidence`, which the
faithfulness judge checks the text against.

A refusal carries a `reason`: `out_of_scope`, `no_table` (no table in scope measures it),
`unpublished`, `no_data`, `place`, `plan` (no valid plan after three attempts) or
`error` (an API failed).

Classes and functions:
- `system.AgentSystem(settings, durable=False, without=frozenset())`: use as `async with`. `answer(question)`
  returns a harness `Answer`; `run(question, thread_id)` returns the whole graph state,
  and when the agent asks which place was meant, the question in `text` and the choices
  in `options`; `resume(thread_id, choice)` goes on with the user's choice.
  `stream(thread_id, question=...)` or `stream(thread_id, choice=...)` yields an `Event`
  as each node finishes, then the answer or the clarification. With `durable`, the
  checkpoints are in Postgres, as the API uses them; evaluation runs keep them in memory.
  `without` turns off part of the graph, to measure what it adds: `verifier` keeps the
  model's answer unchecked, `place-resolver` takes a place only by its exact name and
  the first of several, and `hybrid-search` searches by vectors only.
  `search(query, limit)` and `describe_table(table_id)` give the MCP server and the chat
  the same search and table descriptions the planner sees. `chat(thread_id, message)`
  yields a `step` event for each tool the chat calls, then its `answer`.
- `graph.build_graph(deps, checkpointer)` compiles the graph from a `Deps` of the model,
  the searcher, the catalog and the three API clients.
- `validate.check(catalog, plan, today, question)` returns the repaired plan, its errors and the
  latest period when the plan asks for one not published.
- `verify.verify(text, facts, points, context)` returns the unsupported numbers and the
  missing facts. `verify.unsupported(text, sources)` returns the numbers of a chat reply
  that no source has.
- `compute.compute(operation, points, top)` returns the `Fact`s of an operation; a
  ranking lists `top` places, 3 when the question gives no number.
- `catalog.load_catalog(pool, scope)` and `Catalog.places(name, level)`.

## Chat

`chat.build_chat(model, backend, checkpointer)` is the conversation. The model sees the
recent messages, what the assistant covers, and these tools:

| Tool | What it does |
|---|---|
| `ask` | runs the graph above on one question and returns its answer, its clarification with a `thread_id`, or its refusal with the reason |
| `choose` | answers a clarification on the graph's `thread_id` |
| `search_tables` | the hybrid search, and whether each table is in scope |
| `describe_table` | a scope table's variables, levels and periods |

```mermaid
flowchart LR
    respond["`**respond**
    The LLM replies or calls tools`"]
    tools["`**tools**
    Code runs each call`"]
    check["`**check**
    Code checks every number in the reply`"]
    respond -- "tool calls" --> tools --> respond
    respond -- "reply" --> check
    check -. "1 retry" .-> respond
```

The model turns a follow-up, such as "e em 2020?", into a complete question for `ask`.
When `ask` refuses, the prompt has it say why and offer something close that exists,
such as the state's figure for a municipality, or the latest period. Anything else,
including questions about the model behind it, gets a one-sentence decline with an
example question.

`check` holds the reply to the graph's rule: every number must appear in a tool result
or in the user's messages, within 0.5%. Years and durations of up to 24 days, months or
years are allowed. A reply that fails is written again once with the numbers listed; a
second failure is replaced by the graph's verified answers of that turn, or by an
apology when there are none. A reply that passes but leaves out the link of an answer
it used gets that answer's `Fonte:` line appended, in place of any `Fonte:` line it
wrote without the link. The messages are checkpointed like the graph's.

The conversation has no benchmark. `tests/test_chat_live.py` runs eleven scripted
conversations against the real model and checks which tools each message calls.

## Results

The development set with Amazon Nova 2 Lite, over the 171 scope tables. The baseline
is the mean of three runs; each agent column is one run. The first agent had no
validator, place resolver or numeric verifier:

| Metric | Baseline | First agent | Agent |
|---|---|---|---|
| Numeric accuracy | 2.9% | 56.4% | 77.1% |
| Correct refusals | 87.8% | 95.1% | 95.1% |
| False refusals | 33.3% | 24.3% | 16.4% |
| Clarification recall | 85.0% | 70.0% | 80.0% |
| Latest period named, data not available | 0.0% | 0.0% | 76.2% |
| Latency p95 | 1.60 s | 4.79 s | 5.57 s |
| Cost per 100 questions | $0.065 | $0.196 | $0.319 |

Comparisons rose from 20.0% to 70.0%: the verifier sends back an answer that leaves out
the difference code computed.

### Error analysis

I read the 45 wrong answers of a run on the development set and grouped them by cause:

| Cause | Wrong answers |
|---|---|
| The table the question needs is not among the 5 candidates, and the planner retries a neighbouring one until it gives up | 13 |
| The plan's periods are not the question's: another year, or an annual table for a quarter | 9 |
| A state name fuzzy-matched to a municipality: "Paraíba" to Parnaíba | 2 |
| Other planner slips: a wrong category, compare for change | the rest |

In 32 of the 45 the expected table was not among the candidates, but some of those
are a neighbouring table with the same variable, which is not a mistake. The fixes:

- A retry searches for 10 candidates instead of 5. On the development set the expected
  table is among the first 5 hits for 68% of the questions and among the first 10 for 80%.
  Taking out place names and numbers before the search moved this by only 1 point.
- The validator checks that every year of the plan is in the question, that a question
  about a quarter uses a table with quarters, and reads "202309" in a quarterly table as
  the 3rd quarter.
- A name spelled exactly at the other level is not fuzzy-matched.

| Metric | Before | After |
|---|---|---|
| Accuracy, all questions | 77.6% | 81.1% |
| Numeric accuracy | 72.1% | 77.1% |
| Changes over time | 53.3% | 63.3% |
| Latency p95 | 4.50 s | 5.57 s |
| Cost per 100 questions | $0.275 | $0.319 |

### Model comparison

The test set, 199 questions, one question at a time. Each model ran 3 times, except
Claude Sonnet 4.6, the large model, once; each figure is the mean of the runs:

| Model | Numeric accuracy | Correct refusals | Accuracy, all questions | Latency p95 | Cost per 100 questions |
|---|---|---|---|---|---|
| Amazon Nova 2 Lite | 71.2% | 84.6% | 76.7% | 6.06 s | $0.305 |
| **Claude Haiku 4.5** | **80.7%** | 89.7% | 82.9% | 4.91 s | $0.778 |
| OpenAI gpt-oss-120b | 73.8% | 96.6% | 80.7% | 7.49 s | $0.097 |
| Claude Sonnet 4.6 | 82.1% | 84.6% | 83.9% | 4.46 s | $2.266 |

The rule, written before the runs: the cheapest model within 2 points of the best
numeric accuracy. Claude Haiku 4.5 is 1.4 points behind Sonnet 4.6 at a third of its
cost, so it is the agent's model. gpt-oss-120b is the cheapest, but it marks a plan
unanswerable when unsure and refuses questions it could answer.

The same agent with one part turned off, Nova 2 Lite, one run each:

| Turned off | Numeric accuracy | Accuracy, all questions |
|---|---|---|
| Nothing | 71.2% | 76.7% |
| The numeric verifier | 63.6% | 71.4% |
| Hybrid search, vectors only | 65.7% | 72.4% |
| The place resolver | 71.4% | 66.8% |

Without the place resolver the agent stops asking which municipality a name means, so
the numeric questions barely change and the ambiguous ones fail.

## Example Usage

```bash
uv run bsa ask "Qual era a taxa de desocupação em Pernambuco no 2º trimestre de 2025?" --steps
uv run bsa ask "Qual a população de Bom Jesus no Censo 2022?"   # asks which Bom Jesus
uv run bsa eval run --set dev --system agent
```

```python
import asyncio

from br_stats_agent.agent.system import AgentSystem
from br_stats_agent.config import get_settings


async def main() -> None:
    async with AgentSystem(get_settings()) as agent:
        answer = await agent.answer("Quanto o IPCA acumulou em 2024?")
    print(answer.reply.text)


asyncio.run(main())
```
