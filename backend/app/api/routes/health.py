from fastapi import APIRouter
from backend.app.core.config import get_settings

# Root-level router (for GET /health)
root_health_router = APIRouter(tags=["Health"])

# Versioned router (for GET /api/v1/health)
router = APIRouter(tags=["Health"])


def _build_health_payload() -> dict[str, str]:
    """
    Shared helper to construct the standard health response from settings.
    """
    settings = get_settings()
    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@root_health_router.get("/health", summary="Root Health Check")
async def health_check() -> dict[str, str]:
    """
    Root availability check at GET /health.
    """
    return _build_health_payload()


@router.get("/health", summary="API v1 Health Check")
async def api_health_check() -> dict[str, str]:
    """
    Versioned availability check at GET /api/v1/health.
    """
    return _build_health_payload()