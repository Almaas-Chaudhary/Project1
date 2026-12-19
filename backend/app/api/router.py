# from fastapi import APIRouter
# router = APIRouter()

# @router.get("/")
# async def root():
#     return {"message": "Hello World"}

# @router.get("/health", tags=["Health"])
# async def health_check() -> dict[str, str]:
#     return {"status": "healthy"}

from fastapi import APIRouter
from backend.app.core.config import get_settings
from backend.app.api.routes import health, system, rag

settings = get_settings()

# Main router that aggregates all endpoints
api_router = APIRouter()

# Register root-level endpoints (GET /health)
api_router.include_router(health.root_health_router)

# Versioned v1 router (applies prefix from settings, e.g., /api/v1)
v1_router = APIRouter(prefix=settings.API_V1_PREFIX)
v1_router.include_router(health.router)
v1_router.include_router(system.router, prefix="/system")
v1_router.include_router(rag.rag_router)

# Future feature routers will plug right into v1_router:
# v1_router.include_router(auth.router, prefix="/auth", tags=["Auth"])
# v1_router.include_router(documents.router, prefix="/documents", tags=["Documents"])
# v1_router.include_router(chat.router, prefix="/chat", tags=["Chat"])
# v1_router.include_router(search.router, prefix="/search", tags=["Search"])
# v1_router.include_router(evaluation.router, prefix="/evaluation", tags=["Evaluation"])

api_router.include_router(v1_router)
