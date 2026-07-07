from datetime import datetime
from pathlib import Path

import cv2

from vigilant.config import SNAPSHOTS_DIR
from vigilant.utilities.logger import ensure_directory, setup_logging

logger = setup_logging()


class SnapshotService:
    def __init__(self, output_dir: Path = SNAPSHOTS_DIR) -> None:
        self.output_dir = ensure_directory(output_dir)

    def save(self, frame, confidence: float) -> tuple[str, str]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"intrusion_{timestamp}_conf_{confidence:.2f}.jpg"
        file_path = self.output_dir / filename
        cv2.imwrite(str(file_path), frame)
        snapshot_url = f"/api/snapshots/{filename}"
        logger.info("Snapshot saved: %s", file_path)
        return str(file_path), snapshot_url

    def get_path(self, filename: str) -> Path:
        safe_name = Path(filename).name
        return self.output_dir / safe_name
