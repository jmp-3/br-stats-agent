"""Re-record tests/fixtures/*.json from the live APIs.

    uv run python scripts/record_fixtures.py

Published values get revised, so a re-record can change a fixture and fail a
test.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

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


if __name__ == "__main__":
    asyncio.run(main())
