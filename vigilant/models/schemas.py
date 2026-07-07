from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    NONE = "NONE"


class DetectionStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class AlertCreate(BaseModel):
    confidence: float
    severity: Severity
    snapshot_path: Optional[str] = None
    snapshot_url: Optional[str] = None
    camera_id: str
    zone: str
    people_count: int = 1


class AlertResponse(BaseModel):
    id: int
    timestamp: str
    confidence: float
    severity: Severity
    alert_type: str
    snapshot_path: Optional[str] = None
    snapshot_url: Optional[str] = None
    camera_id: str
    zone: str
    people_count: int


class DetectionState(BaseModel):
    status: DetectionStatus
    person_detected: bool = False
    confidence: float = 0.0
    severity: Severity = Severity.NONE
    fps: float = 0.0
    total_alerts: int = 0
    message: str = "System idle"


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    version: str
    detection: DetectionStatus


class StatsResponse(BaseModel):
    total_alerts: int
    high_severity_count: int
    medium_severity_count: int
    last_alert_at: Optional[str] = None


class WebSocketMessage(BaseModel):
    type: str
    payload: dict = Field(default_factory=dict)


class ActionResponse(BaseModel):
    success: bool
    message: str
    state: DetectionState


def build_alert_type(severity: Severity) -> str:
    if severity == Severity.NONE:
        return "No intrusion"
    return f"Intrusion Detected - {severity.value} Severity"


def utc_timestamp() -> str:
    return datetime.now().isoformat()
