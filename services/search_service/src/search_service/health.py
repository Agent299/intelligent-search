"""Readiness (GET /readyz), as opposed to liveness (GET /healthz: the process responds).

An instance is ready while it can answer *some* searches. Losing one shared dependency must not make every instance
unready at once: the load balancer would then have nowhere to send traffic, turning a degraded service into an
outage. So only an instance that has lost both OpenSearch and the Redis backup pages is taken out of rotation."""

import asyncio
from collections.abc import Awaitable, Callable

from common.topics import PRODUCT_SEARCH_INDEX

PROBE_TIMEOUT_S = 1.0
Probe = Callable[[], Awaitable[bool]]


async def _ok(probe: Probe) -> bool:
    try:
        return bool(await asyncio.wait_for(probe(), PROBE_TIMEOUT_S))
    except Exception:
        return False


class Readiness:
    def __init__(self, probes: dict[str, Probe], has_hot_list: Callable[[], bool]):
        self.probes = probes
        self.has_hot_list = has_hot_list

    async def check(self) -> tuple[bool, dict]:
        results = await asyncio.gather(*(_ok(p) for p in self.probes.values()))
        checks = dict(zip(self.probes, results, strict=True))
        ready = checks["opensearch"] or (checks["redis"] and self.has_hot_list())
        status = "ready" if all(results) else "degraded" if ready else "unavailable"
        return ready, {"status": status, "checks": {k: "ok" if v else "down" for k, v in checks.items()}}


def opensearch_probe(client) -> Probe:
    """A real query on the product index: a cluster that answers pings with a missing or red index isn't usable.
    Uses the unguarded client, so it reports the cluster's state rather than the breaker's."""
    async def probe() -> bool:
        await client.search(index=PRODUCT_SEARCH_INDEX, body={"size": 0, "terminate_after": 1})
        return True
    return probe
