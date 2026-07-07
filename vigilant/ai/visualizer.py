import cv2
import numpy as np

from vigilant.ai.detector import resolve_severity
from vigilant.models import Severity


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        severity = resolve_severity(detection["confidence"])
        color = (0, 0, 220) if severity == Severity.HIGH else (0, 140, 255)
        x1, y1, x2, y2 = map(int, detection["box"])
        label = f"person {detection['confidence']:.2f} - {severity.value}"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(output, (x1, y1 - label_size[1] - 8), (x1 + label_size[0], y1), color, -1)
        cv2.putText(output, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return output
