# VisionTrack AI

### Real-Time AI-Powered Video Analytics and Object Detection

VisionTrack AI is a real-time video analytics system built using NVIDIA DeepStream 8.0, YOLOv8, TensorRT, FastAPI, and React.

The system processes video streams, detects objects, tracks detected objects across frames, calculates analytics, and displays results through a live web dashboard.

---

## Features

- Real-time object detection using YOLOv8n.
- GPU-accelerated inference using NVIDIA TensorRT FP16.
- NVIDIA DeepStream 8.0 video processing pipeline.
- Object tracking with unique tracking IDs.
- Vehicle and object counting.
- Detection confidence scores and bounding boxes.
- Live video streaming to the web dashboard.
- FastAPI backend for video and analytics communication.
- React dashboard with analytics visualizations.
- Docker-based DeepStream deployment.

## Technology Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv8n |
| Video Analytics | NVIDIA DeepStream 8.0 |
| Inference Engine | NVIDIA TensorRT |
| GPU Acceleration | CUDA |
| Object Tracking | DeepStream IOU Tracker |
| Backend | Python, FastAPI |
| Frontend | React 19, Vite |
| Styling | Tailwind CSS |
| Charts | Recharts |
| Containerization | Docker |

---

## System Architecture

```text
                 VIDEO SOURCE
                      |
                      v
             NVIDIA DeepStream 8.0
                      |
                      v
                 GStreamer
                      |
                      v
                YOLOv8 Model
                      |
                      v
              TensorRT FP16 Engine
                      |
                      v
               Object Detection
                      |
                      v
                Object Tracker
                      |
              +-------+-------+
              |               |
              v               v
        Video Frames     Detection Data
              |               |
              +-------+-------+
                      |
                      v
                FastAPI Backend
                 Port 8000
                      |
             +--------+--------+
             |                 |
             v                 v
        Live Video         Analytics API
             |                 |
             +--------+--------+
                      |
                      v
                React Dashboard
                  Port 5173
```

## Project Structure

```text
VisionTrack-AI/
│
├── backend/
│   ├── app/
│   │   └── main.py
│   └── requirements.txt
│
├── deepstream/
│   ├── app.py
│   ├── yolo_validation.py
│   ├── config/
│   │   ├── yolov8n.txt
│   │   ├── trafficcamnet.txt
│   │   └── config_tracker_IOU.yml
│   ├── DeepStream-Yolo/
│   ├── models/
│   └── sources/
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── docs/
├── scripts/
├── tests/
├── output/
├── Dockerfile.deepstream
└── README.md
```

## Prerequisites

### Hardware

- NVIDIA GPU compatible with the installed NVIDIA driver and DeepStream.
- NVIDIA GPU with sufficient VRAM for the selected model.
- Recommended: 8 GB or more RAM.
- Video source or test video file.

The development configuration was tested with an NVIDIA GeForce GTX 1650 4 GB GPU. Performance depends on the GPU, video resolution, and workload.

### Software

Install the following:

1. Ubuntu 22.04 or 24.04 (or compatible Linux environment).
2. NVIDIA GPU drivers.
3. Docker Desktop with WSL2 GPU support, or Docker Engine.
4. NVIDIA Container Toolkit where required by the Docker environment.
5. NVIDIA DeepStream SDK 8.0.
6. Python 3.10 or newer for the host backend.
7. Node.js compatible with Vite 8.
8. npm.

Useful installation references:

- NVIDIA DeepStream: https://docs.nvidia.com/metropolis/deepstream/dev-guide/
- NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/
- Docker: https://docs.docker.com/
- Python: https://www.python.org/
- Node.js: https://nodejs.org/
- PostgreSQL: https://www.postgresql.org/download/

### PostgreSQL

PostgreSQL is not currently required by the implemented application. The current FastAPI backend maintains video and analytics statistics in memory.

PostgreSQL can be added in a future version for persistent storage of detection events, tracking history, and analytics.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd VisionTrack-AI
```

### 2. Backend Setup

Create a Python virtual environment:

```bash
cd backend

python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Start the FastAPI backend:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Backend URL:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

Keep the backend running.

### 3. Frontend Setup

Open a new terminal:

```bash
cd VisionTrack-AI/frontend
npm install
```

Start the frontend:

```bash
npm run dev -- --host 0.0.0.0
```

Open the dashboard:

```text
http://localhost:5173
```

Production build:

```bash
npm run build
```

Lint the frontend:

```bash
npm run lint
```

### 4. DeepStream Docker Image

The project uses NVIDIA DeepStream 8.0 with Python bindings.

Build the custom Docker image:

```bash
cd VisionTrack-AI

docker build \
  -f Dockerfile.deepstream \
  -t visiontrack-deepstream:8.0 .
```

The Dockerfile installs the DeepStream Python bindings wheel for Python 3.12.

Check GPU availability:

```bash
docker info
```

Where supported, verify GPU access:

```bash
docker run --rm --gpus all \
  visiontrack-deepstream:8.0 nvidia-smi
```

### 5. YOLOv8 Model Configuration

The production application uses YOLOv8n.

The inference configuration is:

```text
deepstream/config/yolov8n.txt
```

Important parameters:

| Parameter | Configuration |
|---|---|
| Model | YOLOv8n |
| Input Resolution | 640 × 640 |
| Batch Size | 1 |
| Network Mode | FP16 |
| Number of Classes | 80 |
| Confidence Threshold | 0.25 |
| NMS IoU Threshold | 0.45 |
| Tracker | IOU Tracker |

The configuration references the following files inside the mounted DeepStream-Yolo directory:

```text
/workspace/deepstream/DeepStream-Yolo/yolov8n.onnx
/workspace/deepstream/DeepStream-Yolo/yolov8n_b1_gpu0_fp16.engine
/workspace/deepstream/DeepStream-Yolo/labels.txt
/workspace/deepstream/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so
```

These artifacts must be generated or obtained before running the production pipeline.

The ONNX model and TensorRT engine must be compatible with the GPU and TensorRT environment.

The custom YOLO parser must be compiled using the matching DeepStream and CUDA development environment.

Build the parser inside the DeepStream 8.0 Docker image:

```bash
docker run --rm --gpus all -v "$PWD/deepstream:/workspace/deepstream" visiontrack-deepstream:8.0 make -C /workspace/deepstream/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo CUDA_VER=12.8
```

This generates the custom parser shared library and intermediate object files locally. These generated files are excluded from Git. The TensorRT engine must be generated in the target DeepStream environment because it depends on the GPU and TensorRT environment.


Refer to the official implementation:

https://github.com/marcoslucianops/DeepStream-Yolo

### 6. DeepStream Container Configuration

The production application is:

```text
deepstream/app.py
```

The active model is configured through:

```python
ACTIVE_MODEL = "yolov8n"
```

The YOLO configuration is selected through:

```python
YOLO_CONFIG = "/workspace/deepstream/config/yolov8n.txt"
```

The application sends detection data and video frames to the FastAPI backend.

The current development configuration uses:

```python
API_URL = "http://192.168.65.254:8000/api/detections"

VIDEO_API_URL = "http://192.168.65.254:8000/api/video/frame"
```

These addresses are specific to the development Docker Desktop/WSL networking setup. Update them if your host networking configuration is different.

### 7. Run DeepStream

Make sure the backend is running first.

From the project root:

```bash
docker run -d \
  --name visiontrack-deepstream \
  --gpus all \
  --restart unless-stopped \
  -v "$PWD/deepstream:/workspace/deepstream" \
  visiontrack-deepstream:8.0 \
  python3 /workspace/deepstream/app.py
```

View logs:

```bash
docker logs -f visiontrack-deepstream
```

Stop the container:

```bash
docker stop visiontrack-deepstream
```

Start it again:

```bash
docker start visiontrack-deepstream
```

Remove the container when it is no longer needed:

```bash
docker rm -f visiontrack-deepstream
```

Do not remove the container while using the running dashboard.

---

## API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend information |
| GET | `/health` | Backend health check |
| POST | `/api/video/frame` | Receive video frames |
| GET | `/api/video/stream` | Stream processed video |
| GET | `/api/video/status` | Video processing status |
| POST | `/api/detections` | Receive detection data |
| GET | `/api/detections` | Retrieve detections |
| GET | `/api/stats` | Retrieve analytics statistics |

Interactive API documentation:

```text
http://localhost:8000/docs
```

---

## Pipeline Configuration

### Detection Pipeline

1. Video input is received by the DeepStream application.
2. GStreamer processes the video stream.
3. YOLOv8 performs object detection.
4. TensorRT accelerates model inference.
5. DeepStream tracking assigns tracking IDs.
6. Detection metadata is extracted.
7. Video frames and detection events are sent to FastAPI.
8. The React dashboard displays live video and analytics.

### Object Tracking

The tracker configuration is:

```text
deepstream/config/config_tracker_IOU.yml
```

The configuration controls object association, matching thresholds, target creation, and track termination.

### Model Configuration

The production model can be changed through the model configuration in:

```text
deepstream/app.py
```

The current production model is YOLOv8n.

---

## Verification

Check backend health:

```bash
curl http://localhost:8000/health
```

Check video status:

```bash
curl http://localhost:8000/api/video/status
```

Check analytics:

```bash
curl http://localhost:8000/api/stats
```

Check the running DeepStream container:

```bash
docker ps
```

Check container logs:

```bash
docker logs --tail 50 visiontrack-deepstream
```

---

## Troubleshooting

### DeepStream container is not running

```bash
docker ps -a
docker logs --tail 100 visiontrack-deepstream
```

### GPU is not accessible

Check NVIDIA drivers and Docker GPU support:

```bash
nvidia-smi
docker info
```

### Backend connection errors

Verify the backend:

```bash
curl http://localhost:8000/health
```

Check the backend address configured in `deepstream/app.py`.

### Video is not appearing

Check:

```bash
curl http://localhost:8000/api/video/status
```

Verify that the DeepStream container is running and that the video-frame API is reachable.

### YOLO model loading errors

Verify that the ONNX model, TensorRT engine, labels file, and custom parser library exist at the paths specified in `yolov8n.txt`.

TensorRT engines may need to be regenerated when the GPU or TensorRT environment changes.

---

## Development Notes

- The current backend analytics are maintained in memory and reset when the backend restarts.
- PostgreSQL persistence is not implemented in this version.
- The YOLOv8 TensorRT engine and custom parser are environment-dependent artifacts.
- The Docker image requires an NVIDIA-compatible GPU runtime.
- The IP address used by DeepStream to reach the host backend may need adjustment on other systems.

## Future Improvements

- PostgreSQL-based persistent analytics.
- Multi-camera video analytics.
- Event history and searchable detection records.
- Advanced vehicle analytics.
- User authentication and role management.
- Cloud deployment and remote monitoring.
- Configurable alerting and notifications.

## License

Add the appropriate license before distributing this repository. Check the licenses of NVIDIA DeepStream, model weights, and third-party dependencies separately.

---

**VisionTrack AI**
Real-Time Object Detection, Tracking, and Video Analytics.

## Third-Party Attribution

This project uses the following third-party components:

- **DeepStream-Yolo** by Marcos Luciano Piropo Santos and contributors.
  Source: https://github.com/marcoslucianops/DeepStream-Yolo
  License: MIT. See `deepstream/DeepStream-Yolo/LICENSE.md`.

- **NVIDIA DeepStream SDK**: subject to NVIDIA's applicable license terms.
- **Ultralytics YOLOv8**: model usage and redistribution are subject to the applicable Ultralytics licensing terms.

Third-party software, models, and dependencies retain their respective licenses.
