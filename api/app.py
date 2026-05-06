"""FastAPI app entrypoint for ChronosTutor web backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.tutor import router as tutor_router
from api.session_manager import SessionManager


def create_app(session_manager: SessionManager | None = None) -> FastAPI:
    """Create configured FastAPI application."""
    manager = session_manager or SessionManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.session_manager = manager
        yield
        app.state.session_manager.shutdown()

    app = FastAPI(title="ChronosTutor API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(tutor_router)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
