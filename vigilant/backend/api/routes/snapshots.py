from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from vigilant.services.snapshot_service import SnapshotService

router = APIRouter()
snapshot_service = SnapshotService()


@router.get("/{filename}")
def get_snapshot(filename: str) -> FileResponse:
    file_path = snapshot_service.get_path(filename)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(file_path, media_type="image/jpeg")
