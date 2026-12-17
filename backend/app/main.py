"""Main FastAPI application entry point for IrisVision AI v2.1."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from .config import settings
from .database import check_db_health
from .routers import admin, auth, patients, screenings
from .services.ai_service import ai_service

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="REST API Sistem Deteksi & Triase Penyakit Mata Berbasis Citra Fundus (SRS v2.1).",
)

origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = req_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail)},
            "request_id": req_id,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    msgs = [err.get("msg", "Data tidak valid") for err in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={
            "error": {"code": "VALIDATION_ERROR", "message": "; ".join(msgs)},
            "request_id": req_id,
        },
    )


@app.exception_handler(OperationalError)
async def db_unavailable_handler(request: Request, _exc: OperationalError):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "code": "SERVICE_UNAVAILABLE",
                "message": "Layanan basis data sedang tidak tersedia. Silakan coba beberapa saat lagi.",
            },
            "request_id": req_id,
        },
    )


@app.get("/health", tags=["System"])
def health_check():
    """Health check verifying API, PostgreSQL database, and MobileNetV2 AI model (OR-03)."""
    db_ok = check_db_health()
    model_ok = ai_service.is_ready()
    status_str = "ok" if (db_ok and model_ok) else "degraded"
    return {
        "status": status_str,
        "api": "ok",
        "database": "ok" if db_ok else "unavailable",
        "ai_model": "ok" if model_ok else "unavailable",
    }


app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(patients.router)
app.include_router(screenings.router)
