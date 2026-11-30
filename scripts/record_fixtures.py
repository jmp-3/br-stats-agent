"""Re-record tests/fixtures from the live APIs.

    uv run python scripts/record_fixtures.py

Published values get revised, so a re-record can change a fixture and fail a
test.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from br_stats_agent.bcb.olinda import odata_query
from br_stats_agent.config import get_settings
from br_stats_agent.http import JsonHttpClient

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# (filename, base URL attribute on Settings, path)
TARGETS: list[tuple[str, str, str]] = [
    (
        "sidra_values_4709_campinas.json",
        "sidra_base_url",
        "/values/t/4709/n6/3509502/v/93/p/2022",
    ),
    (
        "agregados_metadata_4709.json",
        "servicodados_base_url",
        "/api/v3/agregados/4709/metadados",
    ),
    (
        # 4709 has no classifications. I record 1612 as well so classification
        # parsing is tested against real data.
        "agregados_metadata_1612.json",
        "servicodados_base_url",
        "/api/v3/agregados/1612/metadados",
    ),
    (
        "localidades_municipio_3509502.json",
        "servicodados_base_url",
        "/api/v1/localidades/municipios/3509502",
    ),
    (
        # Its microrregiao is null.
        "localidades_municipio_5101837.json",
        "servicodados_base_url",
        "/api/v1/localidades/municipios/5101837",
    ),
    ("localidades_estados.json", "servicodados_base_url", "/api/v1/localidades/estados"),
    (
        # AC and MT both have a Rio Branco. Two small states stand in for the full
        # list of municipalities, which is 2.4 MB.
        "localidades_municipios_ac.json",
        "servicodados_base_url",
        "/api/v1/localidades/estados/AC/municipios",
    ),
    (
        "localidades_municipios_mt.json",
        "servicodados_base_url",
        "/api/v1/localidades/estados/MT/municipios",
    ),
    (
        # One small survey stands in for the whole catalogue, which is 1.9 MB.
        "agregados_surveys_p13.json",
        "servicodados_base_url",
        "/api/v3/agregados?periodicidade=P13",
    ),
    ("agregados_metadata_6381.json", "servicodados_base_url", "/api/v3/agregados/6381/metadados"),
    (
        "sgs_1_2024-01-02_2024-01-05.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial=02/01/2024&dataFinal=05/01/2024",
    ),
    (
        # A monthly series keeps two full windows small.
        "sgs_433_2010-01-01_2020-01-01.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.433/dados?formato=json&dataInicial=01/01/2010&dataFinal=01/01/2020",
    ),
    (
        "sgs_433_2020-01-02_2021-01-01.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.433/dados?formato=json&dataInicial=02/01/2020&dataFinal=01/01/2021",
    ),
    (
        "sgs_432_ultimos_2.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.432/dados/ultimos/2?formato=json",
    ),
    (
        "olinda_ipca_2025-03-14.json",
        "olinda_base_url",
        "/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoAnuais?"
        + odata_query(
            {"$filter": "Indicador eq 'IPCA' and Data eq '2025-03-14'", "$format": "json"}
        ),
    ),
    (
        # A Saturday: no survey.
        "olinda_ipca_2025-03-15.json",
        "olinda_base_url",
        "/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoAnuais?"
        + odata_query(
            {"$filter": "Indicador eq 'IPCA' and Data eq '2025-03-15'", "$format": "json"}
        ),
    ),
]

# Error answers, recorded as the raw body. (filename, base URL attribute, path, status)
ERROR_TARGETS: list[tuple[str, str, str, int]] = [
    (
        "sgs_1_more_than_10_years.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial=01/01/2010&dataFinal=02/01/2020",
        406,
    ),
    (
        # A weekend: no observations.
        "sgs_1_no_values.json",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial=06/01/2024&dataFinal=07/01/2024",
        404,
    ),
    (
        "sgs_unknown_series.txt",
        "bcb_api_base_url",
        "/dados/serie/bcdata.sgs.99999999/dados?formato=json&dataInicial=02/01/2024&dataFinal=05/01/2024",
        404,
    ),
]


async def main() -> None:
    settings = get_settings()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for filename, base_url_attr, path in TARGETS:
        base_url: str = getattr(settings, base_url_attr)
        async with JsonHttpClient(base_url, user_agent=settings.user_agent) as http:
            payload = await http.get_json(path, use_cache=False)
        target = FIXTURES / filename
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {target.relative_to(FIXTURES.parents[1])}")
    for filename, base_url_attr, path, status in ERROR_TARGETS:
        base_url = getattr(settings, base_url_attr)
        headers = {"User-Agent": settings.user_agent}
        async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30) as client:
            response = await client.get(path)
        if response.status_code != status:
            raise SystemExit(f"{path} returned {response.status_code}, expected {status}")
        target = FIXTURES / filename
        target.write_text(response.text.rstrip("\n") + "\n", encoding="utf-8")
        print(f"wrote {target.relative_to(FIXTURES.parents[1])}")


if __name__ == "__main__":
    asyncio.run(main())
