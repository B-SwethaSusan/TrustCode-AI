"""
LRU cache with TTL for prediction results.
"""
import hashlib
import time
from collections import OrderedDict
from typing import Any, Optional
from threading import Lock

from app.config import settings


class PredictionCache:
    """Thread-safe LRU cache with TTL expiration for prediction responses."""

    def __init__(
        self,
        max_size: int = settings.cache_max_size,
        ttl_seconds: int = settings.cache_ttl_seconds,
    ):
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _make_key(prefix: str, text: str, **kwargs) -> str:
        raw = f"{prefix}:{text}:{sorted(kwargs.items())}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None
            ts, value = self._cache[key]
            if time.monotonic() - ts > self._ttl:
                del self._cache[key]
                self._misses += 1
                return None
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (time.monotonic(), value)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "ttl_seconds": self._ttl,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total else 0.0,
        }


# Shared cache instances
prediction_cache = PredictionCache()
meddra_cache = PredictionCache()
