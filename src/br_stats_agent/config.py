"""Settings, read from the environment and from .env."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# Generic on purpose: the IBGE and Banco Central APIs ask for no contact details, and a repository
# URL would put an account name in every outgoing request.
DEFAULT_USER_AGENT = "br-stats-agent/0.1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="BSA_", extra="ignore")

    database_url: str = "postgresql://bsa:bsa@localhost:5433/bsa"

    sidra_base_url: str = "https://apisidra.ibge.gov.br"
    servicodados_base_url: str = "https://servicodados.ibge.gov.br"
    bcb_api_base_url: str = "https://api.bcb.gov.br"
    olinda_base_url: str = "https://olinda.bcb.gov.br"

    http_timeout_seconds: float = 30.0
    http_max_attempts: int = 4
    user_agent: str = DEFAULT_USER_AGENT

    aws_region: str = "us-east-1"
    embedding_model: str = "amazon.titan-embed-text-v2:0"

    # Claude on Bedrock is enabled in a different region from Titan.
    llm_region: str = "us-east-2"
    paraphrase_model: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    baseline_model: str = "us.amazon.nova-2-lite-v1:0"
    judge_model: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    agent_model: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

    # Spans to AWS X-Ray in aws_region; needs CloudWatch Transaction Search turned on.
    tracing: bool = False

    # Seven days. Published statistics change on a release calendar.
    cache_ttl_seconds: int = 604_800


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
