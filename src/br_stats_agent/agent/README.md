# agent

This agent module answers a question in Portuguese with official statistics. It is a
LangGraph graph whose nodes each do one step, so each step can be tested and measured on
its own. The LLM routes the question, plans the data request and words the answer. Code
checks the plan, resolves the places, queries the APIs, computes every number and checks
every number in the answer.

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
    Out of scope, a period not published yet, or no data`"]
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
    ├── compute.py
    ├── format.py
    ├── graph.py
    ├── llm.py
    ├── plan.py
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
  a period written "2025Q2", "Brasil" given as a place.
- `compute.py`: values, differences, rankings, changes and accumulations, in pandas.
- `verify.py`: checks that every number in an answer comes from the data and that every
  computed fact is in it.
- `format.py`: numbers in Brazilian style, as the answer writes them.
- `graph.py`: the nodes, the prompts and the graph.
- `system.py`: the agent as a harness `System`, holding the database pool, the API
  clients and the checkpointer for a whole run.

Nodes:
- `route`: the model sends the question to IBGE, Banco Central or a refusal. It routes
  by topic only and is given today's date, so a period not published yet is not taken
  for a forecast.
- `search`: hybrid search over the tables, series and indicators in scope.
- `plan`: the model fills a `QueryPlan`: the table and variable or the series, the
  level, the places, the periods and the operation. When no candidate measures what the
  question asks, it says so and the agent refuses.
- `validate`: the variable, category and level must exist in the table, the places at
  that level, and the periods in its range. An error goes back to the planner with the
  message, at most twice. A period after the table's last one is a refusal that names
  the latest period and its value.
- `resolve`: each place name becomes a code. A municipality name found in several
  states pauses the graph with LangGraph's `interrupt` to ask which one, and the user's
  reply resumes it. A state the model added but the question does not name is ignored.
- `fetch`: calls SIDRA, SGS or Olinda and computes the facts. A valid query that SIDRA
  has no value for, such as the population estimates for a census year, goes back to the
  planner like a validation error. The places the user already chose are kept.
- `answer`: the model writes one to three sentences from the facts.
- `verify`: every number in the answer must match a value or a computed fact within
  0.5%, or appear in the question or a period's name, and every fact must be stated. A
  failed answer is rewritten once with the problems listed; a second failure is replaced
  by the facts as code writes them. Code then appends the source and its link.

The facts and the values behind them are returned as the answer's `evidence`, which the
faithfulness judge checks the text against.

Classes and functions:
- `system.AgentSystem(settings)`: use as `async with`. `answer(question)` returns a harness
  `Answer`; `run(question, thread_id)` returns the whole graph state, and when the agent
  asks which place was meant, the question in `text` and the choices in `options`;
  `resume(thread_id, choice)` goes on with the user's choice.
- `graph.build_graph(deps, checkpointer)` compiles the graph from a `Deps` of the model,
  the searcher, the catalog and the three API clients.
- `validate.check(catalog, plan, today)` returns the repaired plan, its errors and the
  latest period when the plan asks for one not published.
- `verify.verify(text, facts, points, context)` returns the unsupported numbers and the
  missing facts.
- `compute.compute(operation, points)` returns the `Fact`s of an operation.
- `catalog.load_catalog(pool, scope)` and `Catalog.places(name, level)`.

## Results

The development set with Amazon Nova 2 Lite, over the 171 scope tables. The baseline
is the mean of three runs; each agent column is one run. The first agent had no
validator, place resolver or numeric verifier:

| Metric | Baseline | First agent | Agent |
|---|---|---|---|
| Numeric accuracy | 2.9% | 56.4% | 72.1% |
| Correct refusals | 87.8% | 95.1% | 97.6% |
| False refusals | 33.3% | 24.3% | 15.0% |
| Clarification recall | 85.0% | 70.0% | 75.0% |
| Latest period named, data not available | 0.0% | 0.0% | 76.2% |
| Latency p95 | 1.60 s | 4.79 s | 4.50 s |
| Cost per 100 questions | $0.065 | $0.196 | $0.275 |

Comparisons rose from 20.0% to 63.3%: the verifier sends back an answer that leaves out
the difference code computed. Changes over time are now the weakest category, at 53.3%.
Most other misses are search misses, where the right table is not among the five
candidates and the planner picks a neighbouring one.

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
