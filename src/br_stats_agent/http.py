"""One async JSON client for every upstream API: timeouts, retries and caching."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from types import TracebackType
from typing import Any, Protocol, Self

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from br_stats_agent.config import DEFAULT_USER_AGENT

logger = logging.getLogger(__name__)

JsonValue = Any

# 429 and 5xx are worth retrying; 408 and 425 are transient by definition.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class ApiError(RuntimeError):
    """The upstream API answered, but not with usable data.

    `status_code` and `detail` are the HTTP status and the start of the response
    body, when there was a response.
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, detail: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class ApiUnavailableError(ApiError):
    """The upstream API could not be reached within the retry budget."""


class ResponseCache(Protocol):
    """Raw-payload cache. Implemented by PostgresResponseCache and NullCache."""

    async def get(self, cache_key: str) -> JsonValue | None: ...

    async def set(self, cache_key: str, url: str, payload: JsonValue) -> None: ...


class NullCache:
    """Caches nothing. The default, so tests need no database."""

    async def get(self, cache_key: str) -> JsonValue | None:
        return None

    async def set(self, cache_key: str, url: str, payload: JsonValue) -> None:
        return None


def cache_key_for(url: str) -> str:
    """A stable key for a fully resolved URL, query string included."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _is_retryable(exception: BaseException) -> bool:
    if isinstance(exception, httpx.TransportError):
        return True
    if isinstance(exception, httpx.HTTPStatusError):
        return exception.response.status_code in RETRYABLE_STATUS
    return False


class JsonHttpClient:
    """GET JSON from one base URL, with retries and an optional response cache."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        max_attempts: int = 4,
        user_agent: str = DEFAULT_USER_AGENT,
        cache: ResponseCache | None = None,
        retry_initial_wait: float = 0.5,
        retry_max_wait: float = 8.0,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            headers={"Accept": "application/json", "User-Agent": user_agent},
            follow_redirects=True,
        )
        self._max_attempts = max_attempts
        self._cache: ResponseCache = cache if cache is not None else NullCache()
        self._retry_initial_wait = retry_initial_wait
        self._retry_max_wait = retry_max_wait

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def resolve_url(self, path: str, params: Mapping[str, str] | None = None) -> str:
        """The URL a GET would hit. Also the cache key's input."""
        return str(self._client.build_request("GET", path, params=params).url)

    async def get_json(
        self,
        path: str,
        params: Mapping[str, str] | None = None,
        *,
        use_cache: bool = True,
    ) -> JsonValue:
        url = self.resolve_url(path, params)
        key = cache_key_for(url)

        if use_cache:
            cached = await self._cache.get(key)
            if cached is not None:
                logger.debug("cache hit for %s", url)
                return cached

        payload = await self._get_with_retries(url, path, params)

        if use_cache:
            await self._cache.set(key, url, payload)
        return payload

    async def _get_with_retries(
        self,
        url: str,
        path: str,
        params: Mapping[str, str] | None,
    ) -> JsonValue:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(
                multiplier=self._retry_initial_wait, max=self._retry_max_wait
            ),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    return await self._get_once(url, path, params)
        except httpx.TransportError as exc:
            raise ApiUnavailableError(f"{url} unreachable: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            detail = exc.response.text[:200]
            if status in RETRYABLE_STATUS:
                raise ApiUnavailableError(
                    f"{url} returned {status} on every attempt", status_code=status, detail=detail
                ) from exc
            raise ApiError(
                f"{url} returned {status}: {detail}", status_code=status, detail=detail
            ) from exc

        # Only reachable if the retry policy yields no attempt at all.
        raise ApiUnavailableError(f"{url} was never attempted")

    async def _get_once(
        self,
        url: str,
        path: str,
        params: Mapping[str, str] | None,
    ) -> JsonValue:
        response = await self._client.get(path, params=params)
        response.raise_for_status()
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise ApiError(
                f"{url} did not return JSON: {response.text[:200]}",
                status_code=response.status_code,
                detail=response.text[:200],
            ) from exc
