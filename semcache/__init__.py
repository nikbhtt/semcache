"""semcache: a semantic cache for LLM calls with per-tenant isolation and a savings report."""
from .cache import SemanticCache, CacheHit
from .embedder import HashingEmbedder
from .store import SQLiteStore

__all__ = ["SemanticCache", "CacheHit", "HashingEmbedder", "SQLiteStore"]
__version__ = "0.1.0"
