import logging
from fastapi import APIRouter, Query
from backend.app.api.dependencies import RequestIdDep, SettingsDep
from backend.app.schemas.common import PingResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["System"])


@router.get("/ping", response_model=PingResponse, summary="System Ping")
async def ping(request_id: RequestIdDep,settings: SettingsDep,message: str = Query(..., min_length=1, max_length=200, description="Echo message"),) -> PingResponse:
    """Verify the API can receive, validate, and respond to requests."""
    
    logger.info("Ping received | request_id=%s | env=%s", request_id, settings.ENVIRONMENT)
    return PingResponse(status="success", message=message)