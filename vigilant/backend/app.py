import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from vigilant.backend.api.router import api_router
from vigilant.backend.api.websocket import router as websocket_router
from vigilant.backend.dependencies import detection_service
from vigilant.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    DATA_DIR,
    LOGS_DIR,
    SNAPSHOTS_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
)
from vigilant.utilities import ensure_directory, setup_logging

logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directory(DATA_DIR)
    ensure_directory(LOGS_DIR)
    ensure_directory(SNAPSHOTS_DIR)
    detection_service.bind_event_loop(asyncio.get_running_loop())
    logger.info("%s v%s started", APP_TITLE, APP_VERSION)
    yield
    detection_service.stop()
    logger.info("%s shutdown complete", APP_TITLE)


def create_app() -> FastAPI:
    app = FastAPI(
        title=APP_TITLE,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
        lifespan=lifespan,
    )

    app.include_router(api_router)
    app.include_router(websocket_router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        index_path = TEMPLATES_DIR / "index.html"
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    return app


app = create_app()
