# ChronosForensics: Video Deepfake Localization Framework

[![Python Version](https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688.svg?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7+-5c3ee8.svg?style=flat-square&logo=opencv)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

ChronosForensics is a hybrid dual-domain deep learning application designed to detect face manipulations in videos and localize them at the timestamp level. It is built to maintain robustness against lossy video compression typical of social media platforms by combining spatial convolutional embeddings and block-wise Discrete Cosine Transform (DCT) frequency patterns with recurrent temporal modeling.

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Key Features](#key-features)
4. [Repository Structure](#repository-structure)
5. [Installation and Setup](#installation-and-setup)
6. [Running the Application](#running-the-application)
7. [Training the Neural Network](#training-the-neural-network)
8. [License](#license)

---

## Overview

Modern deepfakes have reached levels of visual realism that easily bypass human observation. However, they leave behind subtle anomalies in two primary domains:
* **Spatial Domain**: Pixel-level blending artifacts, structural irregularities around facial boundaries, and unnatural skin texturing.
* **Frequency Domain**: Micro-structural gridlines and upsampling anomalies introduced during generative reconstruction, which are particularly detectable using Discrete Cosine Transform (DCT) patterns.

**ChronosForensics** addresses these challenges by processing video feeds through a dual-domain convolutional pipeline, pooling spatial and frequency features frame-by-frame, and passing them through a Bidirectional LSTM (BiLSTM) network to model temporal irregularities over time.

---

## System Architecture

The pipeline processes input videos through four major components:

```
[ Input Video ] ──> [ Frame Extraction & Face Tracking (OpenCV Haar Cascades) ]
                           │
                           ├──> [ Spatial Branch: Face Crop (224x224 RGB) ] ──> [ CNN Embedding ] ──┐
                           │                                                                        ├──> [ Concatenation ] ──> [ BiLSTM ] ──> [ Sigmoid Classifiers ]
                           └──> [ Frequency Branch: Block-DCT (88x88 Log-Amp) ] ──> [ CNN Embedding ] ┘                                          │
                                                                                                                                                 ▼
                                                                                                                                   [ Forensic Reporter (MA Smoothing) ]
                                                                                                                                                 │
                                                                                                                                                 ├──> Interactive Timeline Chart
                                                                                                                                                 └──> Printable HTML PDF Certificate
```

### 1. Spatial Processing Branch
Extracts high-resolution facial crops (resized to `224x224x3`) from video sequences. A dedicated CNN extracts structural and boundary features to identify spatial irregularities and blending masks.

### 4. Frequency Processing Branch
Transforms facial luminance blocks into the frequency domain using a 2D Discrete Cosine Transform (DCT). It maps these into log-amplitude maps (resized to `88x88x1`) that expose checkerboard patterns, upsampling filters, and lossy compression fingerprints.

### 3. Temporal Modeling (BiLSTM)
A Bidirectional Long Short-Term Memory (BiLSTM) network captures temporal inconsistencies, such as abnormal eye-blinking rates, flickering edges, and sudden boundary jitters that occur when deepfake generators fail to maintain coherence across frames.

### 4. Forensic Smoothing & Reporting
A moving average filter smooths prediction noise, clustering consecutive frames that surpass the confidence threshold into localized forgery intervals. It outputs structured reports and a visual, interactive diagnostics timeline.

---

## Key Features

* **Dual-Branch Deep Learning**: Combines spatial CNN embeddings with block-wise 2D DCT log-amplitude maps to maximize detection rate.
* **Temporal Sequence Modeling**: Uses a Bidirectional LSTM (BiLSTM) to analyze temporal consistency across overlapping frame sequences.
* **Timestamp-Level Localization**: Identifies precise start and end times of manipulated video segments rather than returning a single video-level label.
* **Diagnostics Spectator Dashboard**: Glassmorphic dark-mode web interface with real-time synchronized playback, updating the facial crop and active DCT spectrogram frame-by-frame.
* **HTML Forensic Reports**: Instant download of printable forensic certificates complete with overall confidence ratings, localized suspect segments, and system information.

---

## Repository Structure

```
ChronosForensics/
├── app/
│   ├── backend/
│   │   ├── main.py              # FastAPI server, REST API endpoints, and static mounts
│   │   ├── model.py             # PyTorch implementation of Dual-Branch CNN-BiLSTM
│   │   ├── pipeline.py          # OpenCV preprocessing (face tracking, Haar cascade, block-DCT)
│   │   └── reporter.py          # Smoothing filters, segment clustering, and HTML/JSON reporting
│   ├── frontend/
│   │   ├── index.html           # Glassmorphism frontend dashboard template
│   │   ├── css/
│   │   │   ├── style.css        # Dashboard stylesheet (flex layouts, glass effects, custom charts)
│   │   │   └── placeholder_*.jpg# Default standby assets for the user interface
│   │   └── js/
│   │       └── dashboard.js     # Chart.js sync, playback handlers, and API integration
│   └── tests/
│       └── test_pipeline.py     # Unit test suite for verifying model outputs and tracking
├── train.py                     # Optimization loop with joint multi-task loss functions
├── requirements.txt             # Python deep learning and scientific library dependencies
├── create_placeholders.py       # Utility helper script to generate standard diagnostic assets
└── README.md                    # System documentation and instructions
```

---

## Installation and Setup

Ensure you have **Python 3.8+** installed on your system.

### 1. Setup Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Project Dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate Standby Graphics
Run the helper script to create the CSS diagnostic placeholder graphics required by the glassmorphism frontend:

```bash
python create_placeholders.py
```

---

## Running the Application

### 1. Launch the Server
Start the FastAPI server using `uvicorn` from the root directory:

```bash
python -m uvicorn app.backend.main:app --reload
```

*By default, the server runs on `http://127.0.0.1:8000`.*

### 2. Open the Dashboard
Open your web browser and navigate to:
```
http://127.0.0.1:8000/
```

### 3. Execution Walkthrough
1. **Ingest Video**: Drag and drop your target MP4 video into the **Staged Video Ingest** area.
2. **Toggle Demo Mode (Optional)**: If you do not have trained weights, check the **Inject Simulated Forgery** option to run a pipeline simulation with a mock anomaly interval.
3. **Execute Analysis**: Click the analysis button. The backend will perform face-cropping, DCT mapping, sequence modeling, and report compilation.
4. **Interactive Playback**: Play the video. Observe the face crop and the frequency spectrogram update in real-time, synchronized with the red playhead line on the Chart.js timeline.
5. **Download Forensic Certificate**: Click **Save Report** to download the printable HTML forensic document.

---

## Training the Neural Network

A fully customizable PyTorch training script is included in `train.py`.

To train the network on face forensics datasets (e.g., **FaceForensics++**, **Celeb-DF**, or **DFDC**):

```bash
python train.py --dataset_type ffpp --data_dir /path/to/FFPP_dataset --epochs 15 --batch_size 8 --lr 1e-4
```

### Arguments Configuration

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset_type` | `str` | `ffpp` | Dataset type: `ffpp` (FaceForensics++), `celebdf` (Celeb-DF), `dfdc` (DFDC), or `synthetic` |
| `--data_dir` | `str` | `data` | Path to the directory containing dataset files |
| `--epochs` | `int` | `10` | Total number of training epochs |
| `--batch_size`| `int` | `16` | Number of sequence samples per training batch |
| `--lr` | `float` | `1e-4` | Learning rate for the Adam optimizer |
| `--seq_length` | `int` | `30` | Number of sequential frames to analyze per sample |

*Note: If no dataset is detected at the specified directory path, the training script will automatically switch to synthetic sequence generators so you can verify the end-to-end training loop and model saving pipeline.*

---

## Authors

Varadha Rajan S , Kulasekaran A
