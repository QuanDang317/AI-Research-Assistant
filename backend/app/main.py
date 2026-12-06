import logging
import os
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from app.api import auth, chat, compare, papers, search
from app.config import settings
from app.db.qdrant import (
    check_qdrant_health,
    init_qdrant_collection,
    is_qdrant_fallback,
    mark_rehydration_finished,
    mark_rehydration_started,
    rehydrate_memory_qdrant_from_db,
)
from app.db.session import check_db_health, init_db

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

logger = logging.getLogger(__name__)

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdn.tailwindcss.com blob:; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' https://cdn.jsdelivr.net blob:; "
    "worker-src 'self' https://cdn.jsdelivr.net blob:; "
    "frame-src 'self' blob:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast in production if JWT secret is missing or weak
    settings.get_effective_jwt_secret()
    # Initialize database tables on application start
    init_db()
    # Ensure Qdrant collection exists before the first search/chat request
    try:
        init_qdrant_collection()
        if is_qdrant_fallback() and settings.ENVIRONMENT.lower() != "test":
            mark_rehydration_started()
            try:
                threading.Thread(
                    target=rehydrate_memory_qdrant_from_db,
                    name="qdrant-memory-rehydrate",
                    daemon=True,
                ).start()
            except Exception as thread_exc:
                mark_rehydration_finished()
                logger.warning("Failed to start Qdrant rehydration thread: %s", thread_exc)
    except Exception as e:
        logger.warning("Qdrant startup initialization warning: %s", e)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Advanced RAG System for Scientific Papers",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = _CSP_POLICY
    return response


# Register API Routers
app.include_router(auth.router)
app.include_router(papers.router)
app.include_router(search.router)
app.include_router(chat.router)
app.include_router(compare.router)

# Mount Static Assets & Favicon
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "static"))
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

favicon_path = os.path.join(static_dir, "favicon.ico")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path, media_type="image/x-icon")
    return Response(status_code=404)


# Custom Swagger UI & ReDoc with research favicon
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_favicon_url="/favicon.ico",
    )


@app.get("/redoc", include_in_schema=False)
async def custom_redoc_html():
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - ReDoc",
        redoc_favicon_url="/favicon.ico",
    )


# Mount Frontend Web Interface
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend"))
if os.path.exists(frontend_dir):
    app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend_app")


@app.get("/")
def root():
    return RedirectResponse(url="/app")


@app.get("/health")
def health_check():
    db_health = check_db_health()
    qdrant_health = check_qdrant_health()
    fallback_active = bool(db_health.get("is_fallback") or qdrant_health.get("is_fallback"))
    stores_ok = bool(db_health.get("ok") and qdrant_health.get("ok"))
    if stores_ok and not fallback_active:
        status = "healthy"
    elif stores_ok:
        status = "degraded"
    else:
        status = "unhealthy"

    return {
        "status": status,
        "environment": settings.ENVIRONMENT,
        "database": db_health,
        "qdrant": qdrant_health,
        "local_fallback_active": fallback_active,
    }


@app.get("/ready")
def readiness_check():
    db_health = check_db_health()
    qdrant_health = check_qdrant_health()
    fallback_active = bool(db_health.get("is_fallback") or qdrant_health.get("is_fallback"))
    disallowed_fallback = fallback_active and not settings.local_fallback_enabled
    ready = bool(db_health.get("ok") and qdrant_health.get("ok") and not disallowed_fallback)

    payload = {
        "status": "ready" if ready else "not_ready",
        "environment": settings.ENVIRONMENT,
        "local_fallback_enabled": settings.local_fallback_enabled,
        "local_fallback_active": fallback_active,
        "database": db_health,
        "qdrant": qdrant_health,
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)
