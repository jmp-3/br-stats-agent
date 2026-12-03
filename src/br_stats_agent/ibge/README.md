# ibge

This ibge module contains the clients for the three IBGE APIs the project reads from.

A value query needs five IBGE codes. `AgregadosClient` supplies the codes that
describe a table, `LocalidadesClient` the code for a place, and `SidraClient` takes a
`SidraQuery` built from those and returns `SidraRow` objects holding the numbers. All
three send their requests through one `JsonHttpClient` from `http.py`, which applies
the timeouts, retries and response cache.

ibge module is structured in the following way:

    .../ibge
    ├── __init__.py
    ├── agregados.py
    ├── localidades.py
    ├── sidra.py
    └── README.md

Files:
- `sidra.py`: client for the SIDRA values API (`apisidra.ibge.gov.br`). Builds a
  `/values` path from the codes of a query, fetches it, and parses the response into
  rows, each carrying a `Decimal` value, its unit and its labelled dimensions.
  Interprets the markers SIDRA writes in place of a number.
- `agregados.py`: client for the Agregados v3 metadata API
  (`servicodados.ibge.gov.br`). Fetches the catalogue of published tables, and for one
  table its variables, periods, territorial levels and classifications. Its models
  carry English attribute names over the API's Portuguese keys.
- `localidades.py`: client for the Localidades v1 API (`servicodados.ibge.gov.br`).
  Fetches states and all municipalities, looks one up by code, and finds every
  municipality whose name matches, compared through the shared `normalize`. Flattens
  the state out of the nesting the API returns it in.

Classes:
- `sidra.SidraQuery`: frozen description of one `/values` request. `path()` joins its
  codes into SIDRA's positional path, classifications sorted so the same query always
  produces the same string.
- `sidra.SidraRow` and `sidra.SidraDimension`: one data point, and one of its
  dimensions with the label the response header gave it.
- `sidra.SidraClient`: fetches a `SidraQuery` and parses the payload into rows.
- `sidra.SidraError`: raised when SIDRA rejects the query. It carries SIDRA's reason,
  in Portuguese, as `detail`.
- `agregados.AgregadosClient`: reads the table catalogue, one table's metadata, and
  one table's published periods.
- `agregados.TableMetadata`: a table's metadata, holding `Variable`, `Classification`
  with its `Category` list, `Periodicity` and `TerritorialLevels`.
- `localidades.LocalidadesClient`: resolves states and municipalities, by code or by
  name.
- `localidades.Municipality`: a municipality, with `label()` for naming it back to the
  user and `state` flattened out of the API's nesting.

## Numeric Codes

IBGE identifies everything by a numeric code it assigns. A value query is five codes
together, and getting one wrong returns nothing or the wrong number.

`agregados.py` and `localidades.py` exist to look them up.
[sidra.ibge.gov.br](https://sidra.ibge.gov.br) shows the same codes in a browser,
which is faster when exploring by hand.

## Reading a SIDRA response

A SIDRA response is a list. The first element is a header. Every element after it is
one row of data.

A row does not name its columns. It uses numbered slots: `D1`, `D2`, `D3`, one slot
per dimension of the query. Each slot has two keys. `D1C` holds the code and `D1N`
holds the name. The header says what slot 1 means in this response.

The slots change between queries. `D1` is the municipality in one query and the year
in another. So this module never maps a slot to a field. It reads the header's label
for each slot and keeps that label with the value. You ask for a dimension by its
label:

```python
rows[0].dimension("Município")  # code 3509502, name "Campinas (SP)"
rows[0].dimension("Ano")  # code 2022
```

A value is not always a number. SIDRA writes a marker instead. `value` is then `None`
and `missing_reason` names the marker.

| Marker | Meaning |
|---|---|
| `-` | zero, or rounded to zero |
| `..` | not applicable |
| `...` | not available |
| `X` | withheld to avoid identifying the informant |

`X` is not missing data. The number exists. IBGE withholds it to protect the
informant. That is a different answer from "there is no data".

SIDRA reports problems in three different ways:

| Situation | SIDRA sends | This module returns |
|---|---|---|
| bad table, variable, place or level | HTTP 400 with a text reason | `SidraError`, reason in `detail` |
| a period the table does not have | HTTP 200, the header and no rows | an empty list |
| one value that is not published | a marker in the value field | a row with `value` `None` |

The other two APIs have their own conventions. Localidades answers an unknown
municipality code with an empty list, and `municipality()` returns `None`. Agregados
answers an unknown table id with HTTP 500 and the same body as a real outage, so the
id should come from `surveys()` first.

## Example Usage

```python
import asyncio

from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.agregados import AgregadosClient
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.ibge.sidra import SidraClient, SidraQuery

SIDRA = "https://apisidra.ibge.gov.br"
SERVICODADOS = "https://servicodados.ibge.gov.br"


async def main() -> None:
    async with JsonHttpClient(SERVICODADOS) as servicodados:
        # What can this table be asked for?
        table = await AgregadosClient(servicodados).metadata("4709")
        print(table.name)
        print([variable.id for variable in table.variables])  # [93, 5936, 10605]
        print(table.territorial_levels.all_codes())  # ['N1', 'N2', 'N6', 'N3']

        # Which place does this name mean? More than one result is normal.
        places = await LocalidadesClient(servicodados).find_municipalities("campinas")
        for place in places:
            print(place.id, place.label())  # 3509502 Campinas (SP)

    async with JsonHttpClient(SIDRA) as sidra:
        query = SidraQuery(
            table="4709",
            territorial_level="n6",
            locations=str(places[0].id),
            variables=["93"],
            periods=["2022"],
        )
        for row in await SidraClient(sidra).values(query):
            # Campinas (SP) 1139047 Pessoas
            print(row.dimension("Município").name, row.value, row.unit)


asyncio.run(main())
```

**With a breakdown.** Each classification appends `/c<classification>/<categories>`.
Tables that have several stack them: `/c81/2692/c315/7169`.

```python
SidraQuery(
    table="1612",
    territorial_level="n3",
    locations="35",
    variables=["214"],
    periods=["2024"],
    classifications={"81": ["2692"]},  # rice, in the crop classification
).path()
# /values/t/1612/n3/35/v/214/p/2024/c81/2692
```
