import base64
from typing import Optional

import cv2
import numpy as np


def flip_horizontal(frame: np.ndarray) -> np.ndarray:
    return cv2.flip(frame, 1)


def encode_frame_jpeg(frame: np.ndarray, quality: int = 80) -> str:
    success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise ValueError("Failed to encode frame")
    return base64.b64encode(buffer).decode("ascii")


def draw_status_text(frame: np.ndarray, text: str, fps: float) -> np.ndarray:
    output = frame.copy()
    cv2.putText(output, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 120), 2)
    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (10, output.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )
    return output
