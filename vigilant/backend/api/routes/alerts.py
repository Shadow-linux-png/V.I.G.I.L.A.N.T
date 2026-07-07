from fastapi import APIRouter, HTTPException, Query

from vigilant.backend.dependencies import alert_service
from vigilant.models import AlertResponse, StatsResponse

router = APIRouter()


@router.get("", response_model=list[AlertResponse])
def list_alerts(limit: int | None = Query(default=50, ge=1, le=500)) -> list[AlertResponse]:
    return alert_service.list_alerts(limit=limit)


@router.get("/stats", response_model=StatsResponse)
def alert_stats() -> StatsResponse:
    return alert_service.stats()


@router.get("/{alert_id}", response_model=AlertResponse)
def get_alert(alert_id: int) -> AlertResponse:
    alert = alert_service.get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert
