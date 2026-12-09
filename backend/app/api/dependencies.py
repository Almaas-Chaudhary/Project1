import uuid
from typing import Annotated
from fastapi import Depends, Request
from backend.app.core.config import Settings, get_settings


def get_app_settings() -> Settings:
    """Provide cached application settings."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_request_id(request: Request) -> str:
    """Retrieve the current request ID from request.state."""
    request_id = getattr(request.state, "request_id", None)
    return request_id if isinstance(request_id, str) and request_id else str(uuid.uuid4())


RequestIdDep = Annotated[str, Depends(get_request_id)]