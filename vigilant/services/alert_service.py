from vigilant.config import ALERTS_FILE, CAMERA_ID, ZONE_NAME
from vigilant.models import AlertCreate, AlertResponse, Severity, StatsResponse, build_alert_type, utc_timestamp
from vigilant.services.snapshot_service import SnapshotService
from vigilant.services.storage_service import StorageService
from vigilant.utilities.logger import setup_logging

logger = setup_logging()


class AlertService:
    def __init__(self) -> None:
        self.storage = StorageService(ALERTS_FILE)
        self.snapshots = SnapshotService()

    def create(self, payload: AlertCreate, frame=None) -> AlertResponse:
        snapshot_path = payload.snapshot_path
        snapshot_url = payload.snapshot_url

        if frame is not None and snapshot_path is None:
            snapshot_path, snapshot_url = self.snapshots.save(frame, payload.confidence)

        record = self.storage.append(
            {
                "timestamp": utc_timestamp(),
                "confidence": round(payload.confidence, 3),
                "severity": payload.severity.value,
                "alert_type": build_alert_type(payload.severity),
                "snapshot_path": snapshot_path,
                "snapshot_url": snapshot_url,
                "camera_id": payload.camera_id,
                "zone": payload.zone,
                "people_count": payload.people_count,
            }
        )
        logger.info("Alert recorded: id=%s severity=%s", record["id"], record["severity"])
        return self._to_response(record)

    def list_alerts(self, limit: int | None = None) -> list[AlertResponse]:
        records = list(reversed(self.storage.read_all()))
        if limit is not None:
            records = records[:limit]
        return [self._to_response(record) for record in records]

    def get_alert(self, alert_id: int) -> AlertResponse | None:
        record = self.storage.get_by_id(alert_id)
        return self._to_response(record) if record else None

    def stats(self) -> StatsResponse:
        records = self.storage.read_all()
        high_count = sum(1 for record in records if record.get("severity") == Severity.HIGH.value)
        medium_count = sum(1 for record in records if record.get("severity") == Severity.MEDIUM.value)
        last_alert = records[-1]["timestamp"] if records else None
        return StatsResponse(
            total_alerts=len(records),
            high_severity_count=high_count,
            medium_severity_count=medium_count,
            last_alert_at=last_alert,
        )

    def _to_response(self, record: dict) -> AlertResponse:
        return AlertResponse(
            id=record["id"],
            timestamp=record["timestamp"],
            confidence=record["confidence"],
            severity=Severity(record["severity"]),
            alert_type=record["alert_type"],
            snapshot_path=record.get("snapshot_path"),
            snapshot_url=record.get("snapshot_url"),
            camera_id=record.get("camera_id", CAMERA_ID),
            zone=record.get("zone", ZONE_NAME),
            people_count=record.get("people_count", 1),
        )
