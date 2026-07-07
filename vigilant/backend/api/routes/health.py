from fastapi import APIRouter

from vigilant.backend.dependencies import detection_service
from vigilant.config import APP_DESCRIPTION, APP_TITLE, APP_VERSION
from vigilant.models import DetectionStatus, HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        app=APP_TITLE,
        version=APP_VERSION,
        detection=detection_service.state.status,
    )


@router.get("/")
def api_root() -> dict[str, str]:
    return {
        "app": APP_TITLE,
        "version": APP_VERSION,
        "description": APP_DESCRIPTION,
        "status": DetectionStatus.IDLE.value,
    }
