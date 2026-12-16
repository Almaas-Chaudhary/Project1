import logging
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.dependencies import get_app_settings
from backend.app.api.middleware import RequestIDMiddleware
from backend.app.api.rag import rag_lifespan
from backend.app.api.router import api_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AppException
from backend.app.core.logging import setup_logging
from backend.app.schemas.common import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(
        success=False,
        error=ErrorDetail(code=code, message=message),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "-")
        logger.warning(
            "Application error | request_id=%s | code=%s | message=%s",
            request_id,
            exc.error_code,
            exc.message,
        )
        return _error_response(exc.status_code, exc.error_code, exc.message)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "-")
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = first_err.get("msg", "Invalid request parameters")
        detail_message = f"{loc}: {msg}" if loc else msg
        logger.info(
            "Validation error | request_id=%s | detail=%s",
            request_id,
            detail_message,
        )
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            detail_message,
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "-")
        logger.exception("Unhandled error | request_id=%s", request_id)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_SERVER_ERROR",
            "An unexpected internal error occurred.",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    setup_logging()
    settings = settings or get_app_settings()

    logger.info(
        "Starting %s v%s in %s mode",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.ENVIRONMENT,
    )

    application = FastAPI(
        title=settings.APP_NAME,
        description="Backend API service built with FastAPI.",
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=rag_lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(RequestIDMiddleware)

    application.state.settings = settings
    # Register all aggregated routes (/health, /api/v1/health, /api/v1/system/ping)
    application.include_router(api_router)
    register_exception_handlers(application)

    return application


app = create_app()