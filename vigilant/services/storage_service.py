import json
from pathlib import Path
from typing import Any

from vigilant.utilities.logger import ensure_directory, setup_logging

logger = setup_logging()


class StorageService:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        ensure_directory(file_path.parent)
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.file_path.exists():
            self.write_all([])

    def read_all(self) -> list[dict[str, Any]]:
        try:
            with self.file_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, FileNotFoundError):
            logger.warning("Storage file corrupted or missing, resetting: %s", self.file_path)
            return []

    def write_all(self, records: list[dict[str, Any]]) -> None:
        with self.file_path.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        records = self.read_all()
        record["id"] = len(records) + 1
        records.append(record)
        self.write_all(records)
        return record

    def get_by_id(self, record_id: int) -> dict[str, Any] | None:
        for record in self.read_all():
            if record.get("id") == record_id:
                return record
        return None

    def count(self) -> int:
        return len(self.read_all())
