# evals

This evals module measures the search against a fixed set of queries with known
answers, generates the benchmark questions the agent is scored on, and scores a
system's replies to them, in code and with an LLM judge.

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
    ├── scoring.py
    ├── harness.py
    ├── report.py
    ├── compare.py
    ├── gate.py
    ├── baseline.py
    ├── judge.py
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
- `scoring.py`: reads the numbers in a reply and scores it against its question.
- `harness.py`: sends a question set through a system, a few questions at a time, and
  records each reply with its score, latency, tokens and cost.
- `report.py`: summarizes one or more runs as Markdown.
- `compare.py`: puts runs side by side and chooses the production model with a
  written rule.
- `gate.py`: compares a run of the CI set with `benchmark/ci-baseline.json` for the
  pull request gate.
- `baseline.py`: answers each question with one LLM call and no data.
- `judge.py`: judges whether each claim in a reply is supported by its data, and
  measures how often the judge agrees with human labels.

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
- `scoring.Reply`: what a system answered, its `behavior` (`answer`, `clarify` or
  `refuse`) and its `text`. `scoring.score(question, reply)` returns a `Score`.
- `harness.System`: anything with a `name` and an async `answer(question)` that
  returns an `Answer`, a `Reply` with the `Usage` of each model call.
- `harness.run_once(system, questions, *, run, concurrency)` returns one `Result` per
  question. A question that raises is recorded as an error, and the run goes on.
  `harness.PRICES` holds the price of each model.
- `report.markdown(results, *, title)` and `report.failures(results)`.
- `compare.RunInfo`: the system, model, question set and the parts turned off of a
  run, written as `run.json` next to its results. `compare.load_entry(folder)` reads
  a run folder.
- `compare.choose(entries)` picks the cheapest model within 2 points of the best
  numeric accuracy, never a run with part of the agent off, and none when a run that
  qualifies has no known cost. `compare.markdown(entries)` is the table and the choice;
  `bsa eval compare` prints it.
- `gate.check(results, baseline, model)` returns a `Verdict`: whether numeric accuracy
  and correct refusals held within 2 points of the `gate.Baseline`, and the Markdown
  the workflow comments. `bsa eval gate` runs it; `--update` stores a new baseline.
- `baseline.BedrockBaseline.for_region(region, model)`: the baseline, through the
  Bedrock Converse API.
- `judge.judge_results(model, results, questions)` returns one `Judgment` per reply:
  its `Claim`s and their `faithfulness`, the share supported. `judge.BedrockVerdict`
  is the model, and `judge.evidence_for(question)` the true data of a question.
- `judge.label_sheet(judgments, results, *, count, seed)` and `judge.agreement(sheet)`,
  which returns the share of matching labels and Cohen's kappa.

## Retrieval set

`retrieval.yaml` holds 96 queries. Each lists every document that answers
it, because several can: a question about a city's population fits the Census table
and the estimates table. A case counts as found when any of them is in the top 5.

A query that a scope table answers lists only the scope tables that answer it,
because the agent needs a table it can query. A query outside the scope lists the current catalogue
tables that answer it.

| Queries | Cover |
|---|---|
| 60 | the first 8 scope tables, the SGS series and the Focus indicators, including terse ones such as "soja mt" or "IPCA acum 12m" |
| 25 | the other scope surveys: livestock, crops, prices, industry, retail, services and GDP |
| 11 | topics outside the scope, such as life expectancy, construction costs and household spending |

## Results

With Titan v2 over 9,359 documents:

| Method | 8 scope tables, 80 queries | 171 scope tables, 96 queries |
|---|---|---|
| vector | 57.5% / 41.2% | 65.6% / 42.7% |
| text | 71.2% / 41.2% | 57.3% / 34.4% |
| hybrid | 86.2% / 60.0% | 84.4% / 53.1% |

Each cell is recall@5 / top-1. Hybrid search is the method used. Leaving out
discontinued tables raised its recall@5 by about 5 points and its top-1 by about 7.

The wider scope makes the search harder: 171 tables now have full documents, and
they compete with one another. Of the 15 misses with 171 tables:
- the GDP tables lose to the PNAD income tables. Their titles never say "PIB"
  ("Valores a preços correntes"), and the PNAD documents are four times longer and
  repeat "trimestre" and "em relação ao trimestre anterior".
- place names and years pull in unrelated tables: "pib petrolina" finds a table on
  pollinators.
- a word with two meanings misleads it: "rendimento" is both crop yield and income.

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
- it is at most twice as long as the template, so a reply that is not a rewrite fails.

A rewrite that fails is asked for once more, with the reason. If that fails too, the
question keeps its template text. `template_question` always holds the template.
Paraphrases are cached in `benchmark/questions/paraphrases.json`, so a rerun costs
no request.

The paraphrases were written before the model comparison, which later made Claude
Haiku 4.5 the agent's model too.

## Development, test and CI sets

`bsa eval split` writes `dev.jsonl` and `test.jsonl`, about 200 questions each, and
`ci.jsonl`, 5 questions per category from the development set.

The split is stratified by category and source, so both halves cover every table,
series and indicator. Two questions resting on the same value (the same source,
place and period) always land on the same side, so a number seen during development
never reappears in the test set.

It also writes `review.csv`, a sample of 50 questions with the template next to the
paraphrase, for a check by hand. The sheet is not versioned.

## Scoring

Every reply carries a behavior, so a refusal or a clarification is scored without
reading the text. Code scores the rest:
- an answer is correct when it has every expected number within 0.5%, and a ranking
  also names the first place. A number may be written in the SIDRA unit
  ("63.202.349 mil reais") or in units ("R$ 63,2 bilhões"), and its sign is ignored.
- a clarification is correct when it names the state of every candidate.
- a refusal is correct as a refusal. For a period not yet published, the report also
  counts the replies that name the latest one.

`bsa eval run` writes `results.jsonl` and `report.md` to `benchmark/runs/<date>-baseline-<set>/`.
The report gives each figure as the mean of the runs, with the lowest and the highest,
and lists the first run's wrong answers.

## Baseline

The baseline is one call to Amazon Nova 2 Lite per question, with no search and no
data. Its prompt lists the three behaviors, and it replies through a tool, so it is
scored like the agent.

On 3 December 2026, 3 runs over the development set (201 questions):

| Metric | Mean | Range |
|---|---|---|
| Numeric accuracy | 2.9% | 2.1% to 4.3% |
| Correct refusals | 87.8% | 87.8% |
| False refusals | 33.3% | 32.9% to 33.6% |
| Clarification precision | 78.5% | 77.3% to 81.0% |
| Clarification recall | 85.0% | 85.0% |
| Ambiguous places correct | 11.7% | 10.0% to 15.0% |
| Latency p95 | 1.60 s | 1.55 s to 1.65 s |
| Cost per 100 questions | $0.065 | |

It refuses well and asks for clarification often, but the numbers are wrong: it states
values it has memorized or invented, names states that have no municipality of that
name, and refuses a third of the questions it could answer, saying the data is not
published.

## Faithfulness

Code checks the numbers but not the rest of a reply, where a system can add a source,
a comparison or a trend that no data supports. Claude Haiku 4.5, on Bedrock, judges
that part: it lists each factual claim in a reply and marks it supported when the
data states it, rounded or in another unit allowed. The score of a reply is the share
of its claims supported. A reply with no claims has no score.

The data is what the system retrieved and computed, which it returns as `evidence`.
The baseline retrieves nothing, so it is judged against the question's true values.

`bsa eval judge` judges the first run of a folder, writes `judgments.jsonl` and adds a
Faithfulness section to `report.md`.

On the baseline's first run over the development set, 113 of 455 claims were
supported, a mean faithfulness of 27.3%, for $0.48 of judging. Nova 2 Lite, the
baseline's own model, judged the same replies at 40.1% for $0.15, but it passed wrong
numbers as "close" and false claims that data was not published, so the judge is
Claude, from another model family.

`bsa eval label-sheet` samples 30 judged replies, spread over the categories, into
`labels.csv`, one row per claim with an empty `human` column. `bsa eval agreement`
reads it back and reports the share of claims where the judge and the person agree,
and Cohen's kappa, which discounts the agreement two raters would reach by chance.

## Example Usage

```bash
uv run bsa eval retrieval --misses
uv run bsa eval generate --count 400 --seed 0
uv run bsa eval split --seed 0
uv run bsa eval run --set dev --runs 3
uv run bsa eval judge benchmark/runs/2026-12-03-baseline-dev
uv run bsa eval label-sheet benchmark/runs/2026-12-03-baseline-dev
uv run bsa eval agreement benchmark/runs/2026-12-03-baseline-dev/labels.csv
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
