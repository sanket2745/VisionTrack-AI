
import asyncio
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


app = FastAPI(
    title="VisionTrack AI API",
    description="Real-time vehicle detection, video streaming and analytics API",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DetectionEvent(BaseModel):
    frame: int
    source_id: int = 0
    objects: list[dict[str, Any]]


class ConnectionManager:
    def __init__(self):
        self.connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.connections:
            self.connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []

        for connection in self.connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)

        for connection in disconnected:
            self.disconnect(connection)


manager = ConnectionManager()

class_counts = Counter()
unique_tracks = set()
recent_events = []
processed_frames = set()
total_detections = 0

latest_frame = {
    "frame": 0,
    "source_id": 0,
    "objects": [],
}

# Latest annotated JPEG frame received from DeepStream.
latest_video_frame: bytes | None = None
video_frame_number = 0


@app.get("/")
async def root():
    return {
        "name": "VisionTrack AI",
        "status": "running",
        "docs": "/docs",
        "video_stream": "/api/video/stream",
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


# --------------------------------------------------
# VIDEO STREAMING
# --------------------------------------------------

@app.post("/api/video/frame")
async def receive_video_frame(request: Request):
    """Receive an annotated JPEG frame from DeepStream."""
    global latest_video_frame, video_frame_number

    content_type = request.headers.get("content-type", "")

    if "image/jpeg" not in content_type:
        raise HTTPException(
            status_code=415,
            detail="Expected image/jpeg",
        )

    frame = await request.body()

    if not frame:
        raise HTTPException(
            status_code=400,
            detail="Empty video frame",
        )

    if len(frame) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Frame exceeds 5 MB limit",
        )

    if not frame.startswith(b"\xff\xd8"):
        raise HTTPException(
            status_code=400,
            detail="Invalid JPEG frame",
        )

    latest_video_frame = frame
    video_frame_number += 1

    return {
        "accepted": True,
        "frame_number": video_frame_number,
    }


async def generate_video_stream():
    """Continuously serve the latest JPEG frame as MJPEG."""
    last_sent = 0

    while True:
        if latest_video_frame is not None and video_frame_number != last_sent:
            current_frame = latest_video_frame
            last_sent = video_frame_number

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(current_frame)).encode() + b"\r\n"
                b"\r\n" + current_frame + b"\r\n"
            )

        await asyncio.sleep(0.04)


@app.get("/api/video/stream")
async def video_stream():
    return StreamingResponse(
        generate_video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/video/status")
async def video_status():
    return {
        "video_available": latest_video_frame is not None,
        "frames_received": video_frame_number,
    }


# --------------------------------------------------
# DETECTION API
# --------------------------------------------------

@app.post("/api/detections")
async def receive_detections(event: DetectionEvent):
    global total_detections, latest_frame

    timestamp = datetime.now(timezone.utc).isoformat()

    processed_frames.add((event.source_id, event.frame))

    for obj in event.objects:
        total_detections += 1

        class_name = obj.get("class", "unknown")
        class_counts[class_name] += 1

        track_id = obj.get("track_id")

        if track_id is not None:
            unique_tracks.add((event.source_id, track_id))

        recent_events.append({
            **obj,
            "frame": event.frame,
            "source_id": event.source_id,
            "timestamp": timestamp,
        })

    latest_frame = {
        "frame": event.frame,
        "source_id": event.source_id,
        "objects": event.objects,
        "timestamp": timestamp,
    }

    if len(recent_events) > 500:
        del recent_events[:-500]

    message = {
        "type": "detection_update",
        "frame": latest_frame,
        "stats": {
            "total_detections": total_detections,
            "unique_tracks": len(unique_tracks),
            "frames_processed": len(processed_frames),
            "class_counts": dict(class_counts),
        },
    }

    await manager.broadcast(message)

    return {
        "accepted": True,
        "objects_received": len(event.objects),
    }


@app.get("/api/stats")
async def get_stats():
    return {
        "frames_processed": len(processed_frames),
        "total_detections": total_detections,
        "unique_tracks": len(unique_tracks),
        "class_counts": dict(class_counts),
        "latest_frame": latest_frame,
    }


@app.get("/api/detections")
async def get_detections(limit: int = 100):
    limit = max(1, min(limit, 500))

    return {
        "count": len(recent_events),
        "detections": recent_events[-limit:][::-1],
    }


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await manager.connect(websocket)

    try:
        await websocket.send_json({
            "type": "connection",
            "message": "Connected to VisionTrack AI",
        })

        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        manager.disconnect(websocket)
