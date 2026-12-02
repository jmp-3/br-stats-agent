# evals

This evals module measures the search against a fixed set of queries with known
answers, and generates the benchmark questions the agent will be scored on.

`load_cases` reads `benchmark/retrieval.yaml`. `evaluate` sends each query through a
`Searcher` in each search mode, and `markdown_table` prints recall@5 and top-1
accuracy per mode. `bsa eval retrieval` runs all of it.

evals module is structured in the following way:

    .../evals
    ├── __init__.py
    ├── measures.py
    ├── questions.py
    ├── retrieval.py
    ├── wording.py
    └── README.md

Files:
- `retrieval.py`: loads the retrieval set, runs it, and scores each mode.
- `measures.py`: lists what a question may ask of each scope table and SGS series,
  with the Portuguese noun for it.
- `wording.py`: words places, periods and dates in Portuguese, with the right
  contraction: "na Bahia", "em Pernambuco", "no 2º trimestre de 2025".
- `questions.py`: samples questions, fetches their values and computes the expected
  answers.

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
- `measures.SidraMeasure` and `measures.SgsMeasure`: one variable or series a
  question may ask about, with its noun, levels, categories and kind (`level`, `rate`
  or `index`). `SIDRA_MEASURES` and `SGS_MEASURES` hold the curated list.
- `questions.load_catalog(pool, agregados)`: reads the metadata, periods, states and
  municipalities into a `Catalog`, after `check_measures` confirms the measures.
- `questions.QuestionGenerator(catalog, sidra, sgs, *, seed, today)`:
  `generate(counts)` returns a list of `GeneratedQuestion`.
- `questions.category_counts(total)`: splits a total across the four categories.
- `questions.write_jsonl(questions, path)` and `questions.load_questions(path)`.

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

## Question generator

`bsa eval generate` writes `benchmark/questions/standard.jsonl`: 50 questions in four
categories, in the shares of the full set.

| Category | Questions | Example | Expected answer |
|---|---|---|---|
| Single value | 17 | Qual era a taxa de desocupação no Brasil no 4º trimestre de 2023? | the value and its unit |
| Comparison | 13 | Compare a população residente da Paraíba e de Goiás no Censo 2022. | both values and their difference |
| Ranking | 8 | Qual estado do Norte teve a maior quantidade produzida de soja em 2020? | the place and its value |
| Change | 12 | Quanto o IPCA acumulou em 2020? | both values, the difference and the percent change |

The generator samples each question from the ingested metadata:
- `measures.py` lists the variables worth asking about. A measure the metadata does
  not support stops the run before any request.
- Periods come from Agregados, from 2015 on. Places come from Postgres. A
  municipality whose name exists in another state is left out, because that
  question belongs to the ambiguous-place category.
- Each category takes its measures in turns, so the 11 sources all appear.
- Selic and the dollar rate appear only as single values on one day.

Every expected number is computed in code with `Decimal`:
- A difference is exact.
- A percent change is rounded to two decimals.
- A rate's difference is in percentage points.
- The IPCA accumulated in a year comes from the number index, December to December,
  which matches the published figure.

A combination SIDRA rejects is drawn again, and so is one with a missing value, a
tie for first place or a repeated question. Values are fetched without the response
cache, so `retrieved_on` is the day they were read. The same seed draws the same
questions while the published values stay the same.

Each line of the file holds:
- the question, its category and `document`, the search key of its source.
- the variable, classification, category, level, places and periods it was drawn
  from.
- the API paths queried and the observations they returned.
- `expected`, every number a correct answer gives, with its label and unit.
- `expected_place` for a ranking, and `retrieved_on`.

## Example Usage

```bash
uv run bsa eval retrieval --misses
uv run bsa eval generate --count 50 --seed 0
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
