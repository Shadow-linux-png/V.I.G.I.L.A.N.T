from fastapi import APIRouter

from vigilant.backend.api.routes import alerts, detection, health, snapshots

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router, tags=["health"])
api_router.include_router(detection.router, prefix="/detection", tags=["detection"])
api_router.include_router(alerts.router, prefix="/alerts", tags=["alerts"])
api_router.include_router(snapshots.router, prefix="/snapshots", tags=["snapshots"])
