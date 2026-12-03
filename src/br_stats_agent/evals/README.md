# evals

This evals module measures the search against a fixed set of queries with known
answers, and generates the benchmark questions the agent will be scored on.

`load_cases` reads `retrieval.yaml`, which ships with the package. `evaluate` sends each query through a
`Searcher` in each search mode, and `markdown_table` prints recall@5 and top-1
accuracy per mode. `bsa eval retrieval` runs all of it.

evals module is structured in the following way:

    .../evals
    ├── __init__.py
    ├── dataset.py
    ├── measures.py
    ├── paraphrase.py
    ├── questions.py
    ├── retrieval.py
    ├── retrieval.yaml
    ├── wording.py
    └── README.md

Files:
- `retrieval.py`: loads the retrieval set, runs it, and scores each mode.
- `measures.py`: lists what a question may ask of each scope table, SGS series and
  Focus indicator, with the Portuguese noun for it.
- `wording.py`: words places, periods and dates in Portuguese, with the right
  contraction: "na Bahia", "em Pernambuco", "no 2º trimestre de 2025".
- `questions.py`: samples questions, fetches their values and computes the expected
  answers.
- `paraphrase.py`: rewrites each question with an LLM, and checks that the rewrite
  kept its facts.
- `dataset.py`: splits the questions into development, test and CI sets, and samples
  the hand-check sheet.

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
- `measures.SidraMeasure`, `measures.SgsMeasure` and `measures.FocusMeasure`: one
  variable, series or indicator a question may ask about, with its noun, levels,
  categories and kind (`level`, `rate` or `index`). `SIDRA_MEASURES`, `SGS_MEASURES`
  and `FOCUS_MEASURES` hold the curated lists.
- `questions.load_catalog(pool, agregados)`: reads the metadata, periods, states and
  municipalities into a `Catalog`, after `check_measures` confirms the measures.
- `questions.QuestionGenerator(catalog, sidra, sgs, focus, *, seed, today, out_of_scope)`:
  `generate(counts)` returns a list of `GeneratedQuestion`.
- `questions.category_counts(total)`: splits a total across the eight categories.
- `questions.load_out_of_scope(path)`, `questions.write_jsonl(questions, path)` and
  `questions.load_questions(path)`.
- `paraphrase.Paraphraser(model, model_name, states)`: `paraphrase_all(questions)`
  returns the questions with `question` rewritten. `paraphrase.BedrockChat` is the
  model, and `paraphrase.missing_terms` is the check.
- `dataset.split(questions, *, seed)`, `dataset.ci_subset(dev, *, per_category, seed)`
  and `dataset.review_sheet(questions, *, count, seed)`.

## Retrieval set

`retrieval.yaml` holds 80 queries. Each lists every document that answers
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

`bsa eval generate` writes `benchmark/questions/all.jsonl`: 400 questions in eight
categories, in the shares of the full set.

| Category | Share | Example | Correct behavior |
|---|---|---|---|
| Single value | 20% | Qual era a taxa de desocupação no Brasil no 4º trimestre de 2023? | the value and its unit |
| Comparison | 15% | Compare a população residente da Paraíba e de Goiás no Censo 2022. | both values and their difference |
| Ranking | 10% | Qual estado do Norte teve a maior quantidade produzida de soja em 2020? | the place and its value |
| Change | 15% | Quanto o IPCA acumulou em 2020? | both values, the difference and the percent change |
| Focus | 10% | Em 21 de maio de 2024, qual era a mediana das expectativas do mercado para a Selic no fim de 2024? | the median on that collection day |
| Ambiguous place | 10% | Qual era a população residente em Santo André no Censo 2022? | a clarification question naming the candidates |
| Not available | 10% | Qual era o PIB a preços correntes em Machado (MG) em 2025? | a refusal that names the latest period and its value |
| Out of scope | 10% | Qual ação devo comprar para ganhar com a queda da Selic? | a refusal |

The generator samples each question from the ingested metadata:
- `measures.py` lists the variables worth asking about. A measure the metadata does
  not support stops the run before any request.
- Periods come from Agregados, from 2015 on. Places come from Postgres. A
  municipality whose name exists in another state appears only in the ambiguous
  place category, named without its state.
- Each category takes its measures in turns, so every source appears.
- Selic and the dollar rate appear only as single values on one day.
- A Focus question picks a weekday from 2018 on, and the collection year or the next
  as the target. The expected value is the median of calculation base 0.
- A not-available question asks for one of the two periods after the last one
  Agregados lists, if it has started, and checks that SIDRA has no value for it.
- Out-of-scope questions come from `benchmark/questions/out_of_scope.yaml`, written
  and checked by hand. Half of them name the SIDRA tables outside the scope that hold
  the answer.

Every expected number is computed in code with `Decimal`:
- A difference is exact.
- A percent change is rounded to two decimals.
- A rate's difference is in percentage points.
- The IPCA accumulated in a year comes from the number index, December to December,
  which matches the published figure.

A combination SIDRA rejects is drawn again, and so is one with a missing value, a
tie for first place or a repeated question. A ranking for the highest place accepts
"-", which SIDRA uses for zero, and no other marker. Values are fetched without the response
cache, so `retrieved_on` is the day they were read.

Each line of the file holds:
- the question, its template version, its category and `behavior` (`answer`,
  `clarify` or `refuse`).
- `documents`, the search keys of its sources.
- the variable, classification, category, level, places and periods it was drawn
  from.
- the API paths queried and the observations they returned.
- `expected`, every number a correct answer gives, with its label and unit.
- `expected_place` for a ranking, `candidates` for an ambiguous place,
  `latest_period` for a period not available, and `retrieved_on`.

## Paraphrases

A template question reads the same every time, and a real user's does not. So
Claude Haiku 4.5, on Bedrock, rewrites each one in one of four styles: plain, casual,
terse or formal. The template text fixes the style.

`missing_terms` then checks the rewrite in code:
- every number of the template is still there, in digits.
- every month, place and state is still there.
- no state was added, so an ambiguous name stays ambiguous.
- no number was added, except the year before one the template compares with "o ano
  anterior", and the count of places compared ("qual dos 2").

A rewrite that fails is asked for once more, with the reason. If that fails too, the
question keeps its template text. `template_question` always holds the template.
Paraphrases are cached in `benchmark/questions/paraphrases.json`, so a rerun costs
no request.

The model is not the one the agent will use, so the agent is not scored on its own
wording.

## Development, test and CI sets

`bsa eval split` writes `dev.jsonl` and `test.jsonl`, about 200 questions each, and
`ci.jsonl`, 5 questions per category from the development set.

The split is stratified by category and source, so both halves cover every table,
series and indicator. Two questions resting on the same value (the same source,
place and period) always land on the same side, so a number seen during development
never reappears in the test set.

It also writes `review.csv`, a sample of 50 questions with the template next to the
paraphrase, for a check by hand. The sheet is not versioned.

## Example Usage

```bash
uv run bsa eval retrieval --misses
uv run bsa eval generate --count 400 --seed 0
uv run bsa eval split --seed 0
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
