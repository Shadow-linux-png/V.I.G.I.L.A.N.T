from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from vigilant.backend.dependencies import detection_service, notification_service

router = APIRouter()


@router.websocket("/ws")
async def detection_websocket(websocket: WebSocket) -> None:
    await notification_service.connect(websocket)
    await notification_service.broadcast("status", detection_service.state.model_dump())

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await notification_service.disconnect(websocket)
