# agent

This agent module answers a question in Portuguese with official statistics. It is a
LangGraph graph whose nodes each do one step, so each step can be tested and measured on
its own. The LLM routes the question, plans the data request and words the answer. Code
resolves the places, queries the APIs and computes every number.

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}, "flowchart": {"padding": 20, "wrappingWidth": 320}}}%%
flowchart TD
    route["`**route**
    The LLM sends the question to IBGE, Banco Central or out of scope`"]
    search["`**search**
    Hybrid search returns the 5 closest tables, series or indicators in scope`"]
    plan["`**plan**
    The LLM picks one candidate and its variable, category, level, places, periods and operation`"]
    fetch["`**fetch**
    Code resolves the places, calls SIDRA, SGS or Olinda and computes differences, changes and rankings`"]
    answer["`**answer**
    The LLM writes one to three sentences from the computed facts and cites the source`"]
    refuse["`**refuse**
    The question is not about IBGE or Banco Central statistics`"]
    stop["`**refuse or clarify**
    No data for the period, an unknown place, or a municipality name found in several states`"]
    route --> search --> plan --> fetch --> answer
    route -.-> refuse
    plan -.-> stop
    fetch -.-> stop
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
    └── README.md

Files:
- `llm.py`: reaches the model through LangChain's `init_chat_model` and the Bedrock
  Converse API, and records the tokens of each call.
- `plan.py`: the `Route` and `QueryPlan` the model fills through structured output.
- `catalog.py`: the scope tables' metadata and every state and municipality, read from
  Postgres once. It describes the candidate tables to the planner and resolves place
  names to codes.
- `compute.py`: values, differences, rankings, changes and accumulations, in pandas.
- `format.py`: numbers in Brazilian style, as the answer writes them.
- `graph.py`: the nodes, the prompts and the graph.
- `system.py`: the agent as a harness `System`, holding the database pool and the API
  clients for a whole run.

Nodes:
- `route`: the model sends the question to IBGE, Banco Central or a refusal.
- `search`: hybrid search over the tables, series and indicators in scope.
- `plan`: the model chooses one candidate and fills a `QueryPlan`: the table and
  variable or the series, the level, the places, the periods and the operation.
- `fetch`: code repairs what the model often gets wrong (a period written "2025Q2", a
  category id given as the classification, a missing level), resolves the places, calls
  SIDRA, SGS or Olinda and computes the facts. A municipality name found in several
  states becomes a question back to the user.
- `answer`: the model writes one to three sentences from the facts and the source.

The facts and the values behind them are returned as the answer's `evidence`, which the
faithfulness judge checks the text against.

Classes and functions:
- `system.AgentSystem(settings)`: use as `async with`. `answer(question)` returns a harness
  `Answer`; `run(question)` returns the whole graph state.
- `graph.build_graph(deps)` compiles the graph from a `Deps` of the model, the searcher,
  the catalog and the three API clients.
- `compute.compute(operation, points)` returns the `Fact`s of an operation.
- `catalog.load_catalog(pool, scope)` and `Catalog.places(name, level)`.

## Results

The development set with Amazon Nova 2 Lite, over the 171 scope tables. The baseline
is the mean of three runs, the agent one run:

| Metric | Baseline | Agent |
|---|---|---|
| Numeric accuracy | 2.9% | 56.4% |
| Correct refusals | 87.8% | 95.1% |
| False refusals | 33.3% | 24.3% |
| Clarification recall | 85.0% | 70.0% |
| Latency p95 | 1.60 s | 4.79 s |
| Cost per 100 questions | $0.065 | $0.196 |

Comparisons are the weakest category, at 20.0%: the answer often leaves out the
difference that code computed. Most other misses come from the wider scope: the planner
picks a neighbouring table, such as a PNAD population table instead of the population
estimates, or a level the table does not have.

## Example Usage

```bash
uv run bsa ask "Qual era a taxa de desocupação em Pernambuco no 2º trimestre de 2025?" --steps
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
