"""OpenSearch behind a circuit breaker. Every search needs OpenSearch, so when it is down or overloaded requests must
fail fast (and fall back, see engine.py) rather than each wait for a timeout and pile more load on it."""

import logging
from typing import Any

from opensearchpy import AsyncOpenSearch, TransportError
from opensearchpy import ConnectionError as OpenSearchConnectionError

from common.breaker import CircuitBreaker

log = logging.getLogger(__name__)


class SearchUnavailable(Exception):
    """OpenSearch can't answer right now (unreachable, timing out, overloaded, or circuit open)."""


def is_outage(e: TransportError) -> bool:
    """Connection errors and timeouts, 429 (rejecting load) and 5xx. Other 4xx mean a bad request or a missing
    document: the cluster is healthy."""
    if isinstance(e, OpenSearchConnectionError):  # includes ConnectionTimeout
        return True
    return isinstance(e.status_code, int) and (e.status_code == 429 or e.status_code >= 500)


class GuardedOpenSearch:
    """The three AsyncOpenSearch calls the request path uses."""

    def __init__(self, client: AsyncOpenSearch, breaker: CircuitBreaker | None = None):
        self.client = client
        self.breaker = breaker or CircuitBreaker(failure_threshold=5, reset_after_s=5.0)

    async def search(self, **kw: Any) -> dict:
        return await self._call(self.client.search, **kw)

    async def get(self, **kw: Any) -> dict:
        return await self._call(self.client.get, **kw)

    async def index(self, **kw: Any) -> dict:
        return await self._call(self.client.index, **kw)

    async def _call(self, fn, **kw: Any) -> dict:
        if not self.breaker.allow():
            raise SearchUnavailable("circuit open")
        try:
            resp = await fn(**kw)
        except TransportError as e:
            if is_outage(e):
                self.breaker.record_failure()
                log.warning("OpenSearch call failed (circuit %s): %s", self.breaker.state, type(e).__name__)
                raise SearchUnavailable(f"{type(e).__name__}: {e.status_code}") from e
            self.breaker.record_success()
            raise
        except BaseException:  # e.g. the client disconnected: says nothing about OpenSearch
            self.breaker.release()
            raise
        self.breaker.record_success()
        return resp
