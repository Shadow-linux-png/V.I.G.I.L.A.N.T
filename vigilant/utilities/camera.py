from typing import Optional

import cv2

from vigilant.config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH
from vigilant.utilities.logger import setup_logging

logger = setup_logging()


class CameraCapture:
    def __init__(self, index: int = CAMERA_INDEX) -> None:
        self.index = index
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        self._capture = cv2.VideoCapture(self.index)
        if not self._capture.isOpened():
            raise RuntimeError("Unable to access webcam")

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        logger.info("Camera %s opened at %sx%s", self.index, FRAME_WIDTH, FRAME_HEIGHT)

    def read(self) -> tuple[bool, Optional[object]]:
        if self._capture is None:
            return False, None
        return self._capture.read()

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("Camera released")
