from fastapi import APIRouter

from vigilant.backend.dependencies import detection_service
from vigilant.models import ActionResponse, DetectionState

router = APIRouter()


@router.get("/status", response_model=DetectionState)
def get_status() -> DetectionState:
    detection_service.state.total_alerts = detection_service.alerts.storage.count()
    return detection_service.state


@router.post("/start", response_model=ActionResponse)
def start_detection() -> ActionResponse:
    state = detection_service.start()
    return ActionResponse(success=True, message="Detection started", state=state)


@router.post("/stop", response_model=ActionResponse)
def stop_detection() -> ActionResponse:
    state = detection_service.stop()
    return ActionResponse(success=True, message="Detection stopped", state=state)
