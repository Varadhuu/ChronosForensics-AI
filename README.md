# CyberForensic (ChronosForensics): Video Deepfake Localization & Social Reel Scanner

[![Python Version](https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688.svg?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20%2B%20Vite-61dafb.svg?style=flat-square&logo=react)](https://react.dev/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7+-5c3ee8.svg?style=flat-square&logo=opencv)](https://opencv.org/)

**CyberForensic** (built on the ChronosForensics dual-domain engine) detects deepfake and synthetic manipulations in videos and social media Reels, localizing altered intervals down to exact timestamps. Designed to remain resilient under aggressive social-platform video compression (H.264/H.265), it fuses pretrained **ResNet18** spatial embeddings and **8x8 block-wise Discrete Cosine Transform (DCT)** frequency features through a **Bidirectional LSTM (BiLSTM)**, paired with a hybrid ONNX scene-level AI detector for non-human / CGI Reels and a React + Vite **Social Reel Scanner** interface.

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Key Features](#key-features)
4. [Repository Structure](#repository-structure)
5. [Installation and Setup](#installation-and-setup)
6. [Running the Application](#running-the-application)
7. [Running Unit Tests](#running-unit-tests)
8. [Training the Neural Network](#training-the-neural-network)
9. [Authors](#authors)

---

## Overview

Modern deepfakes and generative videos frequently lose fine spatial cues when re-encoded on social feeds. CyberForensic inspects two complementary domains while handling both facial manipulations and full-frame synthetic Reels:
* **Spatial Domain (`ResNet18`)**: Captures pixel-level blending artifacts, facial boundary seams, and skin-texture inconsistencies across `224x224` aligned facial crops.
* **Frequency Domain (`8x8 Block-DCT`)**: Converts facial luminance into `88x88` log-amplitude frequency maps that retain upsampling gridlines and compression fingerprints even after heavy re-encoding.
* **Temporal Consistency (`BiLSTM`)**: Processes overlapping `30`-frame sequences bidirectionally to detect unnatural blinking, expression jitter, and frame-to-frame temporal drift.
* **Hybrid CGI / Scene Path (`ONNX Runtime`)**: When consistent human faces are absent (`face_detection_rate < 0.55`), an optional Swin Transformer ONNX scene detector inspects full frames to flag synthetic CGI/diffusion Reels without misclassifying authentic human camera footage.

---

## System Architecture

```
[ Input Video or Social Reel URL (yt-dlp) ]
                     │
                     ▼
[ Frame Sampling & Haar Face Tracking (OpenCV) ] ──(face_detection_rate < 0.55)──> [ Path B: ONNX Scene AI Detector ]
                     │                                                                           │
         (face_detection_rate >= 0.55)                                                           │
                     │                                                                           │
                     ├──> [ Spatial Branch: 224x224 RGB ] ──> [ ResNet18 (256D) ] ──┐            │
                     │                                                              ├─> [ Concat ] -> [ BiLSTM ]
                     └──> [ Frequency Branch: 8x8 DCT ] ──> [ Freq CNN (128D) ] ───┘            │
                                                                                                 ▼
                                                        [ Forensic Reporter (Edge-Padded Smoothing & Clustering) ]
                                                                           │
                                            ┌──────────────────────────────┼──────────────────────────────┐
                                            ▼                              ▼                              ▼
                                [ Social Reel Scanner Overlay ]  [ Forensic Lab Timeline ]  [ Printable HTML Certificate ]
```

### 1. Spatial Processing Branch (`ResNet18`)
Extracts facial crops (`224x224x3`), applies ImageNet mean/std normalization inside the model, and passes chunked sequences through a pretrained `ResNet18` encoder to produce `256D` spatial embeddings.

### 2. Frequency Processing Branch (`8x8 Block-DCT`)
Computes `8x8` block-wise 2D DCT log-amplitude coefficients on facial luminance (`88x88x1`) and feeds them through a CNN to extract `128D` compression-resilient frequency embeddings.

### 3. Temporal Modeling (`BiLSTM`)
Concatenates spatial and frequency features (`384D`) and models forward/backward dependencies across sliding `30`-frame windows using a Bidirectional LSTM with dual clip-level and per-frame classification heads.

### 4. Hybrid Two-Path AI Routing
Tracks true Haar Cascade detections per check (without counting stale cached frames). Human-centric videos stay on `facial_forensics` (`ResNet18 + DCT + BiLSTM`), while non-human/CGI clips (`real_face_rate < 0.55`) route to `scene_ai_detector` (`app/models/sdxl_detector.onnx`, if present) with automatic fallback to `facial_forensics`.

### 5. Forensic Smoothing, Localization & Reel Overlay
Edge-replicated moving-average smoothing suppresses isolated spikes and groups consecutive flagged frames into timestamped intervals for both the **Forensic Lab** diagnostics view and the **Social Reel Scanner** (`altered_region`, AI duration %, detection confidence %, and clickable timeline zones).

---

## Key Features

* **Social Reel Scanner & Direct URL Fetcher**: Paste a public Instagram Reel or social video link to fetch via `yt-dlp`, play back inside a mobile Reels preview with live green/red face-tracking boxes, and jump directly to flagged AI second windows.
* **Forensic Lab Dashboard**: Modular **React + Vite** dual-view workspace with drag-and-drop upload (`.mp4`, `.avi`, `.mov`, `.mkv`), synchronized video playback, live face crop & `8x8` DCT heatmap previews, interactive Chart.js timeline, and Demo Simulation mode (`35%–70%`).
* **Hybrid Two-Path Detection**: Combines Celeb-DF (v2) trained `ResNet18 + Block-DCT + BiLSTM` facial forensics (`Val AUC: 0.965` on cached evaluation sequences) with optional ONNX synthetic-scene detection for full-frame CGI Reels.
* **Automated HTML Forensic Certificate**: Exports printable forensic integrity reports containing SHA-256 checksums, detection mode, confidence scores, and localized manipulation segments.

---

## Repository Structure

```
ChronosForensics-AI/
├── app/
│   ├── backend/
│   │   ├── main.py                      # FastAPI entry point, static React/legacy UI mounts
│   │   ├── model.py                     # ResNet18 + Frequency CNN + BiLSTM PyTorch model
│   │   ├── pipeline.py                  # Frame sampling, Haar face tracking, Block-DCT, ONNX scene router
│   │   ├── reporter.py                  # Edge-padded smoothing, segment localization, HTML report generator
│   │   ├── routes/
│   │   │   └── analysis_routes.py       # /api/upload, /api/fetch-url, /api/uploads, /api/analyze, /api/report/download
│   │   └── services/
│   │       ├── reel_overlay.py          # Computes Reel AI %, timeline zones, and altered region summaries
│   │       └── url_fetcher.py           # yt-dlp wrapper for public Reel / video link ingestion
│   ├── frontend-react/                  # Primary React + Vite SPA served by FastAPI
│   │   ├── index.html
│   │   ├── package.json
│   │   ├── vite.config.js
│   │   └── src/
│   │       ├── App.jsx                  # Root state manager switching Forensic Lab & Social Reel Scanner
│   │       ├── api/client.js            # Fetch wrappers for backend FastAPI endpoints
│   │       ├── components/              # Header, ReelOverlayView, UploadControls, VideoPlayer, etc.
│   │       └── styles/app.css           # Dark-mode forensic UI & mobile Reels overlay styling
│   ├── frontend/                        # Legacy static HTML/CSS/JS fallback interface
│   ├── chronos_model_history.json       # Training metric log
│   └── tests/
│       └── test_pipeline.py             # Unit tests for model shapes, DCT, smoothing, overlay, routing
├── train.py                             # PyTorch training script for FaceForensics++ / Celeb-DF / DFDC
├── requirements.txt                     # Python backend, PyTorch, ONNX Runtime, and yt-dlp dependencies
├── create_placeholders.py               # Utility script for legacy standby diagnostic assets
└── README.md
```

---

## Installation and Setup

Ensure you have **Python 3.8+** and **Node.js 18+** (to build the React frontend) installed.

### 1. Setup Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the React + Vite Frontend

FastAPI serves the compiled bundle from `app/frontend-react/dist` automatically when present:

```bash
cd app/frontend-react
npm install
npm run build
cd ../..
```

*(Optional)* Place trained model weights at `app/chronos_model.pth` and an ONNX scene AI classifier (e.g., `Organika/sdxl-detector` exported to ONNX) at `app/models/sdxl_detector.onnx` if running full two-path inference. Without `sdxl_detector.onnx`, the pipeline falls back cleanly to facial forensics.

---

## Running the Application

### 1. Launch the FastAPI Server

Start `uvicorn` from the repository root:

```bash
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Open the Web Interface

Navigate to:

```text
http://127.0.0.1:8000/
```

### 3. Usage Walkthrough

* **Social Reel Scanner (Default View):**
  1. Paste a public Instagram Reel or video URL and click **Fetch & Check Reel** (or **Re-Scan Current** after adjusting Demo Simulation).
  2. Watch playback inside the phone-frame overlay with live bounding-box tracking, AI duration %, confidence %, altered area (`Facial / Lip-Sync Region` vs `Full-Frame Synthetic / CGI Scene`), and clickable manipulated timestamp chips.
* **Forensic Lab View:**
  1. Switch to **Forensic Lab** in the top header to drag and drop local video files (`.mp4`, `.avi`, `.mov`, `.mkv`).
  2. Optionally enable **Simulate localized AI segment (35%–70%)** for live presentation demos without trained weights.
  3. Scrub the synchronized Chart.js timeline to inspect frame-by-frame face crops and `8x8` Block-DCT heatmaps, or export an HTML integrity certificate.

---

## Running Unit Tests

Verify model shapes, Block-DCT normalization, temporal smoothing, timestamp clustering, Reel overlay generation, and scene routing:

```bash
python -m unittest discover -s app/tests -v
```

---

## Training the Neural Network

Use `train.py` to train the dual-branch CNN-BiLSTM model on datasets such as **FaceForensics++**, **Celeb-DF (v2)**, or **DFDC**:

```bash
python train.py --dataset_type celebdf --data_dir data/Celeb-DF --epochs 15 --batch_size 8 --lr 1e-4
```

### Arguments Configuration

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset_type` | `str` | `ffpp` | Dataset type: `ffpp` (FaceForensics++), `celebdf` (Celeb-DF), `dfdc` (DFDC), or `synthetic` |
| `--data_dir` | `str` | `data` | Path to the directory containing dataset files |
| `--epochs` | `int` | `10` | Total number of training epochs |
| `--batch_size` | `int` | `16` | Number of sequence samples per training batch |
| `--lr` | `float` | `1e-4` | Learning rate for the Adam optimizer |
| `--seq_length` | `int` | `30` | Number of sequential frames to analyze per sample |

*Note: If no dataset is found at `--data_dir`, `train.py` falls back to synthetic sequences to verify the end-to-end training loop.*

---

## Authors

Varadha Rajan S , Kulasekaran A
