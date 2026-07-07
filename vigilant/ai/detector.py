from vigilant.config import CONFIDENCE_THRESHOLD, HIGH_SEVERITY_THRESHOLD, PERSON_CLASS_ID, YOLO_MODEL
from vigilant.models import Severity


def resolve_severity(confidence: float) -> Severity:
    if confidence > HIGH_SEVERITY_THRESHOLD:
        return Severity.HIGH
    if confidence >= CONFIDENCE_THRESHOLD:
        return Severity.MEDIUM
    return Severity.NONE


class PersonDetector:
    def __init__(self) -> None:
        from ultralytics import YOLO

        self._model = YOLO(YOLO_MODEL)

    def detect(self, frame) -> tuple[bool, float, list[dict]]:
        results = self._model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
            classes=[PERSON_CLASS_ID],
        )

        detections: list[dict] = []
        max_confidence = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf[0])
                class_name = self._model.names[int(box.cls[0])]
                if class_name != "person":
                    continue
                max_confidence = max(max_confidence, confidence)
                detections.append(
                    {
                        "box": box.xyxy[0].tolist(),
                        "confidence": confidence,
                        "class_name": class_name,
                    }
                )

        return bool(detections), max_confidence, detections
