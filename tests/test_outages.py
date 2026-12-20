"""What shoppers get while a dependency is down: OpenSearch, Kafka, Redis, or a burst of identical LLM queries."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from opensearchpy import ConnectionError as OpenSearchConnectionError
from opensearchpy import ConnectionTimeout, NotFoundError, TransportError
from prometheus_client import REGISTRY
from test_cache import PRODUCTS, FakeEmbeddings, FakeRetriever  # tests/ is on sys.path

from common.breaker import CircuitBreaker, State
from common.config import Settings
from common.normalize import SpellCorrector
from common.schemas import ServedBy
from search_service.app import create_app
from search_service.backend import GuardedOpenSearch, SearchUnavailable, connect_opensearch
from search_service.cache import QueryCache
from search_service.engine import SearchEngine, SearchRequest
from search_service.events import EventSink, keep_connecting
from search_service.fallback import FallbackPath
from search_service.filters import SearchFilters
from search_service.health import Readiness
from search_service.retrieval import Hit


def _metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class KV:
    """async get/set only, as the backup tier uses."""

    def __init__(self):
        self.kv = {}

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value, ex=None):
        self.kv[key] = value


class FlakyRetriever(FakeRetriever):
    """`down` names the calls that fail as they would with OpenSearch unavailable."""

    def __init__(self, fast_sim=0.80):
        super().__init__(PRODUCTS, fast_sim)
        self.down: set[str] = set()

    def _check(self, call):
        if call in self.down:
            raise SearchUnavailable(call)

    async def keyword(self, *a):
        self._check("keyword")
        return await super().keyword(*a)

    async def semantic(self, *a):
        self._check("semantic")
        return await super().semantic(*a)

    async def hydrate(self, *a, **kw):
        self._check("hydrate")
        return await super().hydrate(*a, **kw)


class CountingFallback:
    def __init__(self, error=None):
        self.calls, self.error = 0, error

    async def run(self, *a):
        self.calls += 1
        if self.error:
            raise self.error
        return None


ALL = {"keyword", "semantic", "hydrate"}


class ReversingReranker:
    name = "test"

    async def rerank(self, query, user_id, session_id, ids, sims, products):
        return ids if user_id else ids[::-1]  # a known shopper sees their own order


def _engine(retriever, fallback=None, hot=("sauce",)):
    cache = QueryCache(KV(), None, 0.91, 600)
    cache.load_hot_list({"version": 1, "queries": [{"query": q} for q in hot]})

    async def no_results(key):  # the 10-minute results cache has expired
        return None

    async def skip(key, results):
        pass
    cache.get_results, cache.put_results = no_results, skip
    return SearchEngine(retriever, FakeEmbeddings(), SpellCorrector(), EventSink(None, None), Settings(), fallback,
                        cache=cache, reranker=ReversingReranker())


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


# ---- OpenSearch: the guard ----

class Client:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    async def search(self, **kw):
        self.calls += 1
        o = self.outcomes.pop(0)
        if isinstance(o, BaseException):
            raise o
        return o


DOWN = OpenSearchConnectionError("N/A", "refused", Exception())


async def test_guard_stops_calling_a_dead_cluster_and_recovers():
    now = [0.0]
    client = Client(DOWN, DOWN, {"ok": 1})
    guard = GuardedOpenSearch(client, CircuitBreaker(2, 5.0, clock=lambda: now[0]))
    for _ in range(3):
        with pytest.raises(SearchUnavailable):
            await guard.search()
    assert client.calls == 2  # the third call failed without waiting on the cluster
    now[0] = 5.0
    assert await guard.search() == {"ok": 1} and guard.breaker.state is State.closed


@pytest.mark.parametrize("status, outage", [(429, True), (503, True), (400, False)])
async def test_guard_only_treats_overload_and_server_errors_as_outages(status, outage):
    guard = GuardedOpenSearch(Client(TransportError(status, "x", {})))
    with pytest.raises(SearchUnavailable if outage else TransportError):
        await guard.search()


async def test_missing_document_is_not_a_failure():
    guard = GuardedOpenSearch(Client(NotFoundError(404, "x", {})), CircuitBreaker(1))
    with pytest.raises(NotFoundError):
        await guard.search()
    assert guard.breaker.state is State.closed


async def test_cancelled_trial_call_frees_the_half_open_breaker():
    guard = GuardedOpenSearch(Client(DOWN, asyncio.CancelledError(), {"ok": 1}), CircuitBreaker(1, 0.0))
    with pytest.raises(SearchUnavailable):
        await guard.search()
    with pytest.raises(asyncio.CancelledError):
        await guard.search()
    assert await guard.search() == {"ok": 1}


# ---- OpenSearch: what the shopper gets ----

@pytest.mark.parametrize("down", ["keyword", "semantic"])
async def test_one_retriever_down_serves_the_other_without_paying_for_an_llm(down):
    retriever, fallback = FlakyRetriever(fast_sim=0.60), CountingFallback()  # low confidence: normally -> LLM
    retriever.down = {down}
    before = _metric("search_degraded_total", mode="partial")
    resp = await _engine(retriever, fallback).search(SearchRequest(q="sauce", debug=True))
    assert resp.results and resp.degraded and resp.debug.served_by is ServedBy.fast_path
    assert fallback.calls == 0
    assert _metric("search_degraded_total", mode="partial") == before + 1


async def test_pipelines_get_an_error_not_partial_results():
    retriever = FlakyRetriever()
    retriever.down = {"semantic"}
    engine = _engine(retriever)
    from search_service.engine import parse_negations
    with pytest.raises(SearchUnavailable):
        await engine.fast_path(parse_negations("sauce"), SearchFilters())


async def test_hot_query_is_served_from_backup_when_opensearch_is_down():
    retriever = FlakyRetriever()
    engine = _engine(retriever)
    good = await engine.search(SearchRequest(q="sauce"))
    assert good.degraded is None
    await _settle()
    retriever.down = ALL
    resp = await engine.search(SearchRequest(q="sauce", debug=True))
    assert resp.degraded and resp.debug.served_by is ServedBy.stale
    assert [r.product_id for r in resp.results] == [r.product_id for r in good.results]
    with pytest.raises(SearchUnavailable):  # other filters have their own backup: never show the wrong products
        await engine.search(SearchRequest(q="sauce", filters=SearchFilters(price_max=1)))


async def test_backup_is_not_personalized_to_whoever_triggered_it():
    retriever = FlakyRetriever()
    engine = _engine(retriever)
    anonymous = [r.product_id for r in (await engine.search(SearchRequest(q="sauce"))).results]
    engine.cache.redis.kv.clear()
    personal = await engine.search(SearchRequest(q="sauce", user_id="u1"))
    await _settle()
    retriever.down = ALL
    stale = [r.product_id for r in (await engine.search(SearchRequest(q="sauce"))).results]
    assert stale == anonymous != [r.product_id for r in personal.results]


async def test_degraded_results_never_overwrite_the_backup():
    retriever = FlakyRetriever()
    engine = _engine(retriever)
    retriever.down = {"keyword"}
    await engine.search(SearchRequest(q="sauce"))
    await _settle()
    assert not engine.cache.redis.kv


async def test_outage_during_the_llm_retry_keeps_the_weak_results_marked_degraded():
    engine = _engine(FlakyRetriever(fast_sim=0.60), CountingFallback(SearchUnavailable("x")))
    resp = await engine.search(SearchRequest(q="sauce"))
    assert resp.results and resp.degraded
    await _settle()
    assert not engine.cache.redis.kv


def test_http_is_a_clean_503_when_there_is_no_backup():
    retriever = FlakyRetriever()
    retriever.down = ALL
    with TestClient(create_app(_engine(retriever))) as client:
        r = client.get("/v1/search", params={"q": "mustard"})
        assert r.status_code == 503 and r.headers["retry-after"] == "5"
        assert client.get("/healthz").status_code == 200  # alive: restarting it would not help


# ---- duplicate LLM calls ----

class SlowGateway:
    def __init__(self, keywords):
        self.calls, self.release, self.keywords = 0, asyncio.Event(), keywords

    async def rewrite(self, query, categories):
        self.calls += 1
        await self.release.wait()
        return {"valid": True, "output": {"keywords": self.keywords, "attributes": [], "categories": []}}


class RewriteRetriever(FakeRetriever):
    async def semantic(self, vector, filters, size):
        return [Hit("p1", 0.8)]


async def test_identical_queries_at_once_share_one_llm_call_even_if_the_first_leaves():
    gw = SlowGateway(["sauce"])
    fb = FallbackPath(RewriteRetriever(PRODUCTS), FakeEmbeddings(), gw, None, None, None)
    runs = [asyncio.create_task(fb.run("dorm party", [0.0], SearchFilters())) for _ in range(20)]
    other = asyncio.create_task(fb.run("tailgate", [0.0], SearchFilters()))
    await _settle()
    runs[0].cancel()  # the shopper whose request started the call closes the page
    await _settle()
    gw.release.set()
    results = await asyncio.gather(*runs[1:], other)
    assert gw.calls == 2  # one for each distinct query
    assert all(r.ranked for r in results) and not fb._rewriting


# ---- Kafka ----

class Producer:
    def __init__(self, error=None):
        self.error, self.sent = error, 0

    async def send(self, topic, value, key):
        self.sent += 1
        delivery = asyncio.get_running_loop().create_future()
        if self.error:
            delivery.set_exception(self.error)
        else:
            delivery.set_result(None)
        return delivery


async def _emit(sink):
    await sink.search(search_id="s", user_id=None, session_id=None, raw_query="q", filters={},
                      search_type="hybrid", displayed=[], device_type=None)
    await _settle()


async def test_events_resume_once_kafka_is_back_and_every_lost_event_is_counted():
    sink, producer, attempts = EventSink(None, None), Producer(), []

    async def start(bootstrap):
        attempts.append(bootstrap)
        return producer if len(attempts) == 3 else None

    before = _metric("search_event_emit_errors_total", sink="kafka")
    await _emit(sink)
    assert _metric("search_event_emit_errors_total", sink="kafka") == before + 1
    await keep_connecting(sink, "kafka:9092", start, delay_s=0)
    await _emit(sink)
    assert len(attempts) == 3 and producer.sent == 1
    sink.producer = Producer(error=RuntimeError("broker gone"))  # accepted into the buffer, never delivered
    await _emit(sink)
    assert _metric("search_event_emit_errors_total", sink="kafka") == before + 2


# ---- readiness ----

async def _yes():
    return True


async def _no():
    raise ConnectionError


async def _hang():
    await asyncio.sleep(60)


@pytest.mark.parametrize("opensearch, redis, hot, ready, status", [
    (_yes, _yes, True, True, "ready"),
    (_no, _yes, True, True, "degraded"),      # can still serve backup pages
    (_no, _yes, False, False, "unavailable"),
    (_hang, _no, True, False, "unavailable"),
    (_yes, _no, True, True, "degraded"),
])
async def test_readiness(monkeypatch, opensearch, redis, hot, ready, status):
    monkeypatch.setattr("search_service.health.PROBE_TIMEOUT_S", 0.01)
    ok, body = await Readiness({"opensearch": opensearch, "redis": redis}, lambda: hot).check()
    assert (ok, body["status"]) == (ready, status), json.dumps(body)


# ---- copies of the data ----

def test_replica_settings_reach_every_index_and_existing_ones_are_updated(monkeypatch):
    from common import indices
    monkeypatch.setattr(indices, "get_settings", lambda: Settings(opensearch_replicas=2))
    changed = []

    class Indices:
        def exists(self, index):
            return index != "warm_query_cache"

        def get_settings(self, index):
            return {index: {"settings": {"index": {"number_of_replicas": "0"}}}}

        def put_settings(self, index, body):
            changed.append((index, body["index"]["number_of_replicas"]))

        def create(self, index, body):
            changed.append((index, body["settings"]["number_of_replicas"]))

    class OS:
        indices = Indices()
    indices.ensure_indices(OS())
    assert changed == [("product_search_index", 2), ("semantic_search_index", 2), ("warm_query_cache", 2)]


def test_several_opensearch_nodes_can_be_configured():
    assert Settings(opensearch_url="http://a:9200, http://b:9200").opensearch_hosts == ["http://a:9200", "http://b:9200"]


class Node:
    """A local HTTP server standing in for an OpenSearch node; a frozen one accepts connections and never answers."""

    def __init__(self, frozen: bool):
        self.frozen, self.calls = frozen, 0

    async def _handle(self, reader, writer):
        try:
            while await reader.readuntil(b"\r\n\r\n"):
                self.calls += 1
                if not self.frozen:
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()


async def test_a_frozen_node_is_avoided_while_another_one_answers():
    async with Node(frozen=True) as frozen, Node(frozen=False) as healthy:
        client = connect_opensearch([frozen.url, healthy.url], timeout_s=0.2)
        try:
            for _ in range(6):
                assert await client.get(index="i", id="1") == {}
        finally:
            await client.close()
    assert frozen.calls <= 1
    assert healthy.calls == 6


async def test_a_single_frozen_node_is_not_waited_for_twice():
    async with Node(frozen=True) as frozen:
        client = connect_opensearch([frozen.url], timeout_s=0.2)
        try:
            with pytest.raises(ConnectionTimeout):
                await client.get(index="i", id="1")
        finally:
            await client.close()
    assert frozen.calls == 1
