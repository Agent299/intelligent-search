"""Search service (doc p.143-145, p.156-157).

    GET  /v1/search?q=&userId=&sessionId=&page=&pageSize=&filters=&sortBy=&debug=
    POST /v1/events   {"searchId", "type": "click"|"add_to_cart"|"purchase", "productId"}
    GET  /healthz (process is up), /readyz (can answer searches; for load balancers), /metrics
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Response
from opensearchpy import AsyncOpenSearch
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from common.config import get_settings
from common.embedding_service import EmbeddingService
from common.embeddings import warm_up
from common.metrics import register_process_metrics
from common.redis_client import connect_redis
from common.schemas import EventType, SearchResponse, SortBy

from ranking.model import load_ranker  # isort: skip  (loads LightGBM before torch, see ranking.model)
from ranking.serving import Reranker
from search_service import hot_list
from search_service.backend import GuardedOpenSearch, SearchUnavailable
from search_service.cache import QueryCache
from search_service.discovery import Discovery
from search_service.engine import EmptyQuery, SearchEngine, SearchRequest
from search_service.events import EventSink, keep_connecting, start_producer
from search_service.fallback import FallbackPath, upsert_smart_cache
from search_service.filters import FilterError, parse_filters
from search_service.gateway_client import GatewayClient
from search_service.health import Readiness, opensearch_probe
from search_service.retrieval import Retriever
from search_service.taxonomy import TaxonomyIndex
from search_service.vocab import build_spell_corrector

log = logging.getLogger(__name__)


class InteractionEvent(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    search_id: str
    type: EventType
    product_id: str


def create_app(engine: SearchEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resources, background, sink = [], [], None
        if engine is None:
            s = get_settings()
            os_raw = AsyncOpenSearch(s.opensearch_hosts, timeout=s.opensearch_timeout_s,
                                     max_retries=max(1, len(s.opensearch_hosts) - 1))  # try the other nodes
            os_client = GuardedOpenSearch(os_raw)
            redis = connect_redis()
            sink = EventSink(await start_producer(s.kafka_bootstrap), redis)
            if sink.producer is None:
                background.append(asyncio.create_task(keep_connecting(sink, s.kafka_bootstrap)))
            embeddings = EmbeddingService(redis)
            spell = await asyncio.to_thread(build_spell_corrector)
            await asyncio.to_thread(warm_up)  # load the model now, not on the first uncached query
            retriever = Retriever(os_client)
            fallback, gateway = None, None
            if s.fallback_enabled:
                gateway = GatewayClient(s.genai_gateway_url)
                taxonomy = await TaxonomyIndex.build(embeddings)
                fallback = FallbackPath(retriever, embeddings, gateway, taxonomy, redis, os_client,
                                        persist=upsert_smart_cache)
            cache = QueryCache(redis, os_client, s.warm_tier_min_similarity, s.results_cache_ttl_s,
                               s.results_backup_ttl_s)
            await hot_list.load(cache)
            background.append(asyncio.create_task(hot_list.follow_updates(cache)))
            app.state.engine = SearchEngine(retriever, embeddings, spell, sink, s, fallback,
                                            cache, Discovery(redis, retriever), Reranker(redis, load_ranker()))
            probes = {"opensearch": opensearch_probe(os_raw), "redis": redis.ping, "kafka": sink.connected}
            if gateway is not None:
                probes["gateway"] = gateway.healthy
            app.state.readiness = Readiness(probes, lambda: bool(cache.hot))
            resources = [os_raw, redis, gateway]
        else:
            app.state.engine = engine
        yield
        for task in background:
            task.cancel()
        if sink is not None and sink.producer is not None:
            await sink.producer.stop()
        for r in resources:
            if r is not None:
                await (getattr(r, "aclose", None) or r.close)()

    app = FastAPI(title="Search service", lifespan=lifespan)
    register_process_metrics("search_service")
    Instrumentator().instrument(app).expose(app)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(response: Response) -> dict:
        readiness: Readiness | None = getattr(app.state, "readiness", None)
        if readiness is None:  # engine injected (tests)
            return {"status": "ready", "checks": {}}
        ready, body = await readiness.check()
        if not ready:
            response.status_code = 503
        return body

    @app.get("/v1/search", response_model=SearchResponse, response_model_by_alias=True,
             response_model_exclude_none=True)
    async def search(
        q: Annotated[str, Query(min_length=1, max_length=200)],
        userId: str | None = None,  # noqa: N803 - public API uses camelCase (doc p.145)
        sessionId: str | None = None,  # noqa: N803
        page: Annotated[int, Query(ge=1, le=50)] = 1,
        pageSize: Annotated[int, Query(ge=1, le=50)] = 20,  # noqa: N803
        filters: str | None = None,
        sortBy: SortBy = SortBy.relevance,  # noqa: N803
        device: str | None = None,
        debug: bool = False,
    ) -> SearchResponse:
        try:
            req = SearchRequest(q=q, user_id=userId, session_id=sessionId, page=page, page_size=pageSize,
                                filters=parse_filters(filters), sort_by=sortBy, device_type=device, debug=debug)
            return await app.state.engine.search(req)
        except (FilterError, EmptyQuery) as e:
            raise HTTPException(422, str(e)) from e
        except SearchUnavailable as e:
            raise HTTPException(503, "search is temporarily unavailable", headers={"Retry-After": "5"}) from e

    @app.post("/v1/events", status_code=202)
    async def events(evt: InteractionEvent) -> dict:
        if evt.type is EventType.search:
            raise HTTPException(422, "search events are emitted by /v1/search")
        ctx = await app.state.engine.sink.interaction(evt.search_id, evt.type, evt.product_id)
        if not ctx:
            raise HTTPException(404, "unknown or expired searchId")
        if isinstance(ctx, dict):
            await app.state.engine.on_interaction(ctx, evt.type, evt.product_id)
        return {"status": "accepted"}

    return app


app = create_app()
