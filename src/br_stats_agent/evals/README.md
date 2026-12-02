# evals

This evals module measures the search against a fixed set of queries with known
answers.

`load_cases` reads `benchmark/retrieval.yaml`. `evaluate` sends each query through a
`Searcher` in each search mode, and `markdown_table` prints recall@5 and top-1
accuracy per mode. `bsa eval retrieval` runs all of it.

evals module is structured in the following way:

    .../evals
    ├── __init__.py
    ├── retrieval.py
    └── README.md

Files:
- `retrieval.py`: loads the retrieval set, runs it, and scores each mode.

Classes and functions:
- `retrieval.RetrievalCase`: one query and the keys of every document that answers it.
- `retrieval.CaseResult`: a case and the keys search returned. `rank` is the position
  of the first expected document, or `None`.
- `retrieval.ModeReport`: every result of one mode, with `recall_at_5`, `top_1` and
  `misses()`.
- `retrieval.load_cases(path)`, `retrieval.evaluate(searcher, cases, modes)` and
  `retrieval.markdown_table(reports)`.
- `retrieval.unknown_keys(cases, indexed)`: expected documents missing from the index.
  `bsa eval retrieval` stops on any, because such a case could never pass.

## Retrieval set

`benchmark/retrieval.yaml` holds 80 queries. Each lists every document that answers
it, because several can: a question about a city's population fits the Census table
and the estimates table. A case counts as found when any of them is in the top 5.

A query that a scope table answers lists only the scope tables, because the agent
needs a table it can query. A query outside the scope lists the current catalogue
tables that answer it.

| Queries | Cover |
|---|---|
| 60 | every scope table, SGS series and Focus indicator, including terse ones such as "soja mt" or "IPCA acum 12m" |
| 20 | topics outside the scope, such as cattle herds, coffee, the INPC and industrial production |

## Results

On 1 December 2026, with Titan v2 over 9,359 documents:

| Method | Recall@5 | Top-1 |
|---|---|---|
| vector | 57.5% | 41.2% |
| text | 71.2% | 41.2% |
| hybrid | 86.2% | 60.0% |

Hybrid search is the method used. Leaving out discontinued tables raised its recall@5
by about 5 points and its top-1 by about 7.

The 11 misses left were checked by hand, and none is a labelling error:
- place names and years pull in unrelated tables: "pib petrolina" finds a table on
  pollinators.
- a word with two meanings misleads it: "rendimento" is both crop yield and income.
- a broad survey with many similar tables crowds out the one asked for: transport
  tables rank above the services volume index.

The set was also used to choose the discontinued filter and the "IPCA-15" rule, so
these numbers flatter the search a little.

## Example Usage

```bash
uv run bsa eval retrieval --misses
```

```python
import asyncio

from br_stats_agent.config import get_settings
from br_stats_agent.db import open_pool
from br_stats_agent.evals.retrieval import evaluate, load_cases, markdown_table
from br_stats_agent.search.embeddings import TitanEmbedder
from br_stats_agent.search.hybrid import MODES, Searcher


async def main() -> None:
    settings = get_settings()
    async with open_pool(settings.database_url) as pool:
        searcher = Searcher(pool, TitanEmbedder.for_region(settings.aws_region))
        reports = await evaluate(searcher, load_cases(), MODES)
    print(markdown_table(reports))


asyncio.run(main())
```
