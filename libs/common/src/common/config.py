from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    opensearch_url: str = "http://localhost:9200"  # comma-separated for several nodes
    redis_url: str = "redis://localhost:6379/0"
    postgres_dsn: str = "postgresql://search:search@localhost:5432/search"
    kafka_bootstrap: str = "localhost:9092"
    s3_endpoint: str = "http://localhost:8333"
    s3_access_key: str = "minio"
    s3_secret_key: str = "minio12345"
    genai_gateway_url: str = "http://localhost:8001"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Search tuning (Fig 5.14: confidence > 0.6 skips the fallback path)
    confidence_threshold: float = 0.6
    # bge-small: 0.90 still merged 'usb c cable' with 'usb c charger'; >= 0.91 kept the product on sampled logs
    warm_tier_min_similarity: float = 0.91
    results_cache_ttl_s: int = 600
    fallback_enabled: bool = True   # LLM rewrite for low-confidence queries (Phase 4)

    # Surviving outages. Copies default to one because the local stack has one node of each; in production use
    # OPENSEARCH_REPLICAS=1 or more (needs 2+ nodes) and KAFKA_REPLICATION=3, then rerun `make bootstrap`.
    opensearch_replicas: int = 0
    kafka_replication: int = 1
    opensearch_timeout_s: float = 2.0      # per call on the request path (normal calls take milliseconds)
    redis_timeout_s: float = 0.25
    results_backup_ttl_s: int = 24 * 3600  # last good results of hot queries, served if OpenSearch is down

    # Near-real-time trends (Phase 9, doc p.169: > 100 searches in a 5-minute window sliding every 10 s)
    nrt_threshold: int = 100
    nrt_window_s: int = 300
    nrt_slide_s: int = 10
    nrt_max_llm_per_hour: int = 200   # hard cap on nrt_segment calls (cost guard)
    nrt_recheck_s: int = 24 * 3600    # a query that got a decision is not looked at again for this long
    nrt_metrics_port: int = 9102

    @property
    def opensearch_hosts(self) -> list[str]:
        return [u.strip() for u in self.opensearch_url.split(",") if u.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
