"""Concurrent queries embed in worker threads; on Apple's GPU two encodes at once can abort the process."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from common import embeddings


class FakeModel:
    """Counts how many threads are inside encode() at the same time."""

    def __init__(self, device: str):
        self.device = SimpleNamespace(type=device)
        self.active = self.peak = 0
        self.count_lock = threading.Lock()
        self.both_inside = threading.Barrier(2)

    def encode(self, texts, **kw):
        with self.count_lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            self.both_inside.wait(timeout=0.2)  # passes only if a second thread gets in as well
        except threading.BrokenBarrierError:
            pass
        with self.count_lock:
            self.active -= 1
        return np.zeros((len(texts), 384), dtype=np.float32)


@pytest.mark.parametrize(("device", "peak"), [("mps", 1), ("cpu", 2)])
def test_only_the_gpu_encodes_one_query_at_a_time(monkeypatch, device, peak):
    model = FakeModel(device)
    monkeypatch.setattr(embeddings, "_model", lambda: model)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(embeddings.embed_queries, [["red shoes"], ["blue shoes"]]))
    assert model.peak == peak
