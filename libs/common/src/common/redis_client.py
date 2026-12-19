"""Async Redis client for the request path. Every caller treats Redis as optional, so a Redis outage must cost
milliseconds: redis-py's defaults (5 s timeouts, 3 retries with backoff) would stall a search for seconds instead."""

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from common.config import get_settings


def connect_redis() -> Redis:
    s = get_settings()
    return Redis.from_url(s.redis_url, socket_timeout=s.redis_timeout_s, socket_connect_timeout=s.redis_timeout_s,
                          retry=Retry(NoBackoff(), 0))
