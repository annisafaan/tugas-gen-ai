# 19.7 Background Tasks and Rate Limiting (src/middleware/rate_limit.py)
from collections import defaultdict
from fastapi import HTTPException, Request, Depends
import sqlite3
import asyncio
import time
from src.routers.chat import verify_api_key


# ── Logging interactions in the background (non-blocking) ─────────────────────
def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float):
    """Write interaction log to SQLite. Runs in a thread pool, non-blocking."""
    conn = sqlite3.connect("interactions.db")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS logs (session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
    )
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id, query, response[:500], tokens, latency_ms, time.time()),
    )
    conn.commit()
    conn.close()


# ── Simple token-bucket rate limiter ──────────────────────────────────────────
class RateLimiter:
    """
    Token-bucket rate limiter keyed by API key or IP.
    Thread-safe with asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]
            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            self._buckets[key].append(now)


# Attach to app and use as dependency
rate_limiter = RateLimiter(requests_per_minute=60)


async def rate_limit_dep(req: Request, api_key: str = Depends(verify_api_key)):
    await rate_limiter.check(api_key)
    return api_key
