# ChronosForensics: Video Deepfake Localization Framework

ChronosForensics is a hybrid dual-domain deep learning application designed to detect face manipulations in videos and localize them at the timestamp level. It is built to maintain robustness against lossy video compression typical of social media platforms by combining spatial convolutional embeddings and block-wise Discrete Cosine Transform (DCT) frequency patterns with recurrent temporal modeling.

---

## 🚀 Key Features

* **Dual-Branch Feature Extraction**:
  * **Frequency Branch**: Computes block-wise 2D Discrete Cosine Transform (DCT) log-amplitude maps to detect gridlines, upsampling patterns, and compression anomalies.
  * **Spatial Branch**: Implements a deep CNN to capture macro-level face structure, geometry, and boundary texture cues from aligned face crops.
* **Temporal Modeling**: Bidirectional LSTM (BiLSTM) maps temporal irregularities (e.g., blink cadence disruption, facial boundary jitter) over overlapping frame sequences.
* **Timestamp-Level Localization**: Produces both a clip-level verdict and per-frame confidence scores, which are smoothed using a moving average and grouped into localized suspicious intervals.
* **Interactive Forensic Dashboard**: A glassmorphic dark-mode web dashboard containing a synchronized timeline chart, face crop/DCT spectators updating in real-time, and printable HTML forensic certificates.

---

## 📁 Repository Structure

```
e:\final year project\
├── app\
│   ├── backend\
│   │   ├── main.py              # FastAPI server & API endpoints
│   │   ├── model.py             # PyTorch Dual-Branch CNN-BiLSTM model
│   │   ├── pipeline.py          # OpenCV preprocessing (face tracking, block-DCT)
│   │   └── reporter.py          # Prediction smoothing & forensic reporting
│   ├── frontend\
│   │   ├── index.html           # Glassmorphism HTML5 dashboard
│   │   ├── css\
│   │   │   ├── style.css        # Dashboard stylesheet (layout, glows, charts)
│   │   │   └── placeholder_*.jpg# Standby graphics for diagnostics
│   │   └── js\
│   │       └── dashboard.js     # Chart.js sync, playback triggers, and REST requests
│   └── tests\
│       └── test_pipeline.py     # Unit test suite (unittest)
├── train.py                     # Optimization loop with joint multi-task loss
├── requirements.txt             # Python deep learning and scientific packages
├── create_placeholders.py       # Helper script to compile default assets
└── README.md                    # System documentation
```

---

## ⚙️ Installation & Setup

1. **Clone/Verify Files** inside the project workspace directory.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Compile Placeholders**:
   ```bash
   python create_placeholders.py
   ```

---

## 🖥️ Running the Application

### 1. Launch the Server
Start the FastAPI server on localhost (port 8000):
```bash
python -m uvicorn app.backend.main:app --reload
```

### 2. View the Dashboard
Open your browser and navigate to:
```
http://127.0.0.1:8000/
```

### 3. Usage Steps
1. **Ingest Video**: Drag and drop an MP4 video into the **Staged Video Ingest** zone. The video will upload and load into the player.
2. **Configure Demo Mode (Optional)**: If testing without pre-trained weights, toggle **Inject Simulated Forgery** to inject a simulated manipulation interval (e.g., between 35% and 70% of the video).
3. **Run Forensic Analysis**: Click the analysis button. The pipeline will:
   * Perform face crop detection and alignment.
   * Extract block-DCT log frequency representations.
   * Run the model to generate the anomaly timeline.
4. **Inspect Diagnostics**: Play the video. You will see the cropped face and active DCT spectrogram update frame-by-frame. The seekers on the line chart will update in sync.
5. **Download Certificate**: Click **Save Report** to download the printable HTML forensic document.

---

## 🏋️ Training the Neural Network

A fully-functional training loop utilizing a joint loss function is provided in `train.py`.

To train on your own preprocessed FaceForensics++, DFDC, or Celeb-DF sequences:
```bash
python train.py --data_dir /path/to/preprocessed_data --epochs 10 --batch_size 16 --lr 1e-4
```

*If no local data is found, the script generates synthetic sequences automatically to verify the training and checkpoint pipeline works correctly.*
