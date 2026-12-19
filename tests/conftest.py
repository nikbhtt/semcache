import pytest

from semcache import SemanticCache, SQLiteStore


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(clock):
    return SemanticCache(SQLiteStore(), threshold=0.6, ttl_seconds=3600, clock=clock)
