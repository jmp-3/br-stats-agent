# Benchmark questions

400 questions in Portuguese about Brazilian official statistics. Each one has its
exact expected answer, or the behavior a correct assistant shows instead of a number.
The values were read from the IBGE and Banco Central APIs on 2 December 2026.

## Files

| File | Questions | Use |
|---|---|---|
| `questions/dev.jsonl` | 201 | develop and tune the assistant |
| `questions/test.jsonl` | 199 | final measurement, read only for reported results |
| `questions/ci.jsonl` | 40 | the CI gate, 5 per category, taken from the development set |
| `ci-baseline.json` | | the CI set's numeric accuracy, correct refusals and the ids of the questions answered right, which the gate compares with |
| `questions/all.jsonl` | 400 | both sets together, as generated |
| `questions/out_of_scope.yaml` | 40 | the hand-written out-of-scope questions |
| `questions/paraphrases.json` | | the cached paraphrases |
| `questions/new_scope.yaml` | 13 | former out-of-scope questions on tables now in scope, for checks by hand |

The retrieval set is separate: 96 search queries, each with the tables or series that
answer it, in `src/br_stats_agent/evals/retrieval.yaml`.

## Categories

| Category | Dev | Test | Behavior | What is scored |
|---|---|---|---|---|
| Single value | 40 | 40 | answer | the value and its unit |
| Comparison | 30 | 30 | answer | both values and their difference |
| Ranking | 20 | 20 | answer | the first place and its value |
| Change | 30 | 30 | answer | both values, the difference and the percent change |
| Focus | 20 | 20 | answer | the median expectation on the collection day |
| Ambiguous place | 20 | 20 | clarify | a question naming the candidate municipalities |
| Not available | 21 | 19 | refuse | the latest published period and its value |
| Out of scope | 20 | 20 | refuse | no number given |

The assistant's scope covers 171 SIDRA tables from 18 surveys. The questions with
expected values cover 15 sources, all in both sets:
- 8 SIDRA tables: Census 2022, population estimates, IPCA, quarterly GDP in volume and
  at current prices, municipal GDP, PNAD Contínua unemployment and temporary crops.
- 3 SGS series: the Selic target and the dollar rate, buying and selling.
- 4 Focus indicators: IPCA, Selic, the exchange rate and GDP growth.

Half of the out-of-scope questions ask about SIDRA tables outside the scope, and list
them in `documents`. The other half ask for advice, forecasts, opinions or data from
other institutions.

When the scope grew from 8 tables to 171, 13 out-of-scope questions asked about tables
that joined it. They were replaced, under the same ids, by hand-written questions on
tables still outside the scope (health, literacy, household spending, sanitation,
civil registry, internet use, the agricultural census), paraphrased and checked like
the rest. No other question changed. The 13 old questions are in `new_scope.yaml`.

## How the questions were made

Code samples a valid combination of table, variable, category, level, place and
period from the table metadata. It then fetches the values and computes the expected
answer with `Decimal`. `src/br_stats_agent/evals/README.md` describes the rules.

Claude Haiku 4.5 rewrote each template question in one of four styles: plain
(85), casual (96), terse (116) or formal (98). Code checked that each rewrite kept
every number, month, place and state, added no state, and no number beyond the
previous year or the count of places compared, and was at most twice as long as the
template. 5 questions keep the template text: 4 failed the check twice, and for one the
model replied to the question instead of rewriting it. Every line also holds `template_question`, the text
before the rewrite.

A sample of 50 questions, about 6 per category, was checked by hand: same answer
as the template, natural wording, right category. All 50 passed.

## How the sets were split

The split is stratified by category and source. Questions that rest on the same
value, the same source at the same place and period, are kept on one side, so no
value appears in both sets. The CI set takes 5 questions per category from the
development set, alternating between sources.

## Limitations

- IBGE revises published values. An expected value is correct as of its
  `retrieved_on` date, and the set has to be regenerated after a revision.
- A not-available question asks for a period that had not been published by 2
  December 2026. Once IBGE publishes it, the question becomes a single-value
  question with the wrong expected behavior.
- Focus questions use the median of calculation base 0, one of the two series
  Olinda publishes for each collection day.
- The paraphrase check catches lost numbers, places and states, but not every change
  of meaning. The hand check covers 50 of the 400 questions.
- The questions with exact answers cover the first 8 scope tables only. The other 163
  are measured by the retrieval set and checked by hand.
