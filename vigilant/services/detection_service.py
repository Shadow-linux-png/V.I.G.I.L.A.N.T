import asyncio
import threading
import time
from typing import Any

from vigilant.ai import PersonDetector, draw_detections, resolve_severity
from vigilant.config import ALERT_COOLDOWN_SECONDS, CAMERA_ID, TARGET_FPS, ZONE_NAME
from vigilant.models import AlertCreate, DetectionState, DetectionStatus, Severity
from vigilant.services.alert_service import AlertService
from vigilant.services.notification_service import NotificationService
from vigilant.utilities import CameraCapture, draw_status_text, encode_frame_jpeg, flip_horizontal, setup_logging

logger = setup_logging()


class DetectionService:
    def __init__(
        self,
        alert_service: AlertService,
        notification_service: NotificationService,
    ) -> None:
        self.alerts = alert_service
        self.notifications = notification_service
        self._detector: PersonDetector | None = None
        self._camera = CameraCapture()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._last_alert_time = 0.0
        self.state = DetectionState(status=DetectionStatus.IDLE, message="Ready to start monitoring")

    def bind_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def start(self) -> DetectionState:
        if self._running:
            self.state.message = "Detection already running"
            return self.state

        self._running = True
        self.state = DetectionState(
            status=DetectionStatus.RUNNING,
            message="Monitoring for intrusions",
            total_alerts=self.alerts.storage.count(),
        )
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Detection service started")
        return self.state

    def stop(self) -> DetectionState:
        if not self._running:
            self.state.message = "Detection is not running"
            return self.state

        self.state.status = DetectionStatus.STOPPING
        self.state.message = "Stopping detection"
        self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

        self._camera.release()
        self.state = DetectionState(
            status=DetectionStatus.IDLE,
            message="Detection stopped",
            total_alerts=self.alerts.storage.count(),
        )
        self._publish("status", self.state.model_dump())
        logger.info("Detection service stopped")
        return self.state

    def _run_loop(self) -> None:
        frame_delay = 1.0 / TARGET_FPS
        frame_count = 0
        start_time = time.time()

        try:
            if self._detector is None:
                self._detector = PersonDetector()
            self._camera.open()

            while self._running:
                loop_start = time.time()
                success, frame = self._camera.read()
                if not success or frame is None:
                    self._set_error("Failed to read from camera")
                    break

                frame = flip_horizontal(frame)
                person_detected, confidence, detections = self._detector.detect(frame)
                annotated = draw_detections(frame, detections)
                severity = resolve_severity(confidence) if person_detected else Severity.NONE

                frame_count += 1
                elapsed = max(time.time() - start_time, 0.001)
                fps = frame_count / elapsed

                status_text = (
                    f"INTRUSION - {severity.value}" if person_detected else "Monitoring - No intrusion"
                )
                display_frame = draw_status_text(annotated, status_text, fps)

                self.state.person_detected = person_detected
                self.state.confidence = confidence
                self.state.severity = severity
                self.state.fps = round(fps, 1)
                self.state.total_alerts = self.alerts.storage.count()

                self._publish_frame(display_frame)
                self._publish("status", self.state.model_dump())

                if person_detected:
                    self._handle_intrusion(display_frame, confidence, severity, len(detections))

                sleep_time = frame_delay - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as exc:
            logger.exception("Detection loop error: %s", exc)
            self._set_error(str(exc))
        finally:
            self._camera.release()
            self._running = False
            if self.state.status != DetectionStatus.ERROR:
                self.state.status = DetectionStatus.IDLE
                self.state.message = "Detection loop ended"

    def _handle_intrusion(self, frame, confidence: float, severity: Severity, people_count: int) -> None:
        now = time.time()
        if now - self._last_alert_time < ALERT_COOLDOWN_SECONDS:
            return

        self._last_alert_time = now
        self.notifications.play_alert_sound()

        alert = self.alerts.create(
            AlertCreate(
                confidence=confidence,
                severity=severity,
                camera_id=CAMERA_ID,
                zone=ZONE_NAME,
                people_count=people_count,
            ),
            frame=frame,
        )
        self.state.total_alerts = self.alerts.storage.count()
        self._publish("alert", alert.model_dump())
        self._publish("status", self.state.model_dump())

    def _set_error(self, message: str) -> None:
        self.state = DetectionState(
            status=DetectionStatus.ERROR,
            message=message,
            total_alerts=self.alerts.storage.count(),
        )
        self._publish("status", self.state.model_dump())

    def _publish_frame(self, frame) -> None:
        try:
            encoded = encode_frame_jpeg(frame)
            self._publish("frame", {"image": encoded})
        except ValueError:
            logger.warning("Skipped frame broadcast due to encoding failure")

    def _publish(self, message_type: str, payload: dict[str, Any]) -> None:
        if self._loop is None:
            return
        asyncio.run_coroutine_threadsafe(
            self.notifications.broadcast(message_type, payload),
            self._loop,
        )
