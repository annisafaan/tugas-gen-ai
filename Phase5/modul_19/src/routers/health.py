# 19.8 Health and Metrics Endpoints (src/routers/health.py)
from fastapi import APIRouter, Request
from pydantic import BaseModel
import time
import os

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)

    # Run dependency checks
    checks: dict = {}

    # Check local Ollama reachability
    try:
        await req.app.state.openai.models.list()
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic Prometheus-compatible metrics endpoint.
    For production use the prometheus-fastapi-instrumentator library.
    """
    return {
        "uptime_seconds": round(time.time() - req.app.state.start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }
