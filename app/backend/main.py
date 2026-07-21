import os
import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.backend.pipeline import VideoInferencePipeline
from app.backend.reporter import ForensicReporter

# Initialize FastAPI App
app = FastAPI(
    title="ChronosForensics API",
    description="Backend API for hybrid CNN-BiLSTM video deepfake localization",
    version="1.0.0"
)

# Workspace directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = BASE_DIR / "app" / "uploads"
FRONTEND_DIR = BASE_DIR / "app" / "frontend"
CACHE_DIR = BASE_DIR / "app" / "cache"

# Create directories if they don't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIR / "css", exist_ok=True)
os.makedirs(FRONTEND_DIR / "js", exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Mount static directories for frontend styling & JavaScript
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")

# In-memory session store for analysis reports (keyed by filename)
reports_cache = {}

# Initialize pipeline and reporter
weights_file = BASE_DIR / "app" / "chronos_model.pth"
pipeline = VideoInferencePipeline(
    model_weights_path=str(weights_file) if weights_file.exists() else None,
    device="cpu"
)
reporter = ForensicReporter(threshold=0.5, min_segment_duration_sec=0.3)

class AnalyzeRequest(BaseModel):
    file_name: str
    simulate_fake: bool = False
    fake_start_percent: float = 35.0
    fake_end_percent: float = 70.0

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """
    Serves the main dashboard user interface.
    """
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard index.html not found.")
    
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Accepts an uploaded video file and saves it to the temporary uploads directory.
    """
    # Verify file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in [".mp4", ".avi", ".mov", ".mkv"]:
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload MP4, AVI, MOV, or MKV.")

    # Prevent path traversal attacks and ensure safe name
    safe_filename = Path(file.filename).name
    save_path = UPLOAD_DIR / safe_filename

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded video: {e}")

    return {
        "status": "success",
        "file_name": safe_filename,
        "message": "Video successfully uploaded and staged for analysis."
    }

@app.post("/api/analyze")
async def analyze_video(request: AnalyzeRequest):
    """
    Runs face-detection, block-DCT feature extraction, PyTorch CNN-BiLSTM inference,
    and rolling averages timeline localization on the selected video.
    """
    file_path = UPLOAD_DIR / request.file_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested video file does not exist in staging.")
        
    try:
        # Run computer vision and PyTorch pipeline
        # Determine fake frames if simulation requested
        fake_range = None
        if request.simulate_fake:
            # We will calculate frame boundaries during pipeline execution
            pass

        # We load, preprocess and run forward pass
        raw_result = pipeline.process_video(
            video_path=str(file_path),
            sequence_length=30,
            max_frames=2000,
            simulate_fake=request.simulate_fake
        )
        
        # Calculate fake frame boundaries for simulation if specified
        if request.simulate_fake:
            tot_frames = raw_result["total_frames"]
            start_f = int(tot_frames * (request.fake_start_percent / 100.0))
            end_f = int(tot_frames * (request.fake_end_percent / 100.0))
            raw_result = pipeline.process_video(
                video_path=str(file_path),
                sequence_length=30,
                max_frames=2000,
                simulate_fake=True,
                fake_range=(start_f, end_f)
            )

        # Run reporter to smooth anomalies and extract flagged timeline segments
        final_report = reporter.generate_report_data(raw_result)
        
        # Store in cache (in-memory) for report downloading
        reports_cache[request.file_name] = final_report
        
        # Return summary to the dashboard, including downsampled frames for drawing the timeline
        # We strip the large base64 face crops from the primary JSON payload to keep response lightweight,
        # but keep thumbnails/previews
        return {
            "status": "success",
            "metadata": final_report["metadata"],
            "flagged_segments": final_report["flagged_segments"],
            "frames": [
                {
                    "frame_idx": f["frame_idx"],
                    "timestamp": f["timestamp"],
                    "face_detected": f["face_detected"],
                    "prob": f["prob"],
                    "smoothed_prob": f["smoothed_prob"]
                }
                for f in final_report["frames"]
            ],
            "previews": [
                {
                    "frame_idx": p["frame_idx"],
                    "timestamp": p["timestamp"],
                    "face_b64": p["face_b64"],
                    "dct_b64": p["dct_b64"]
                }
                for p in final_report["previews"]
            ]
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference pipeline execution error: {e}")

@app.get("/api/report/download/{file_name}")
async def download_report(file_name: str):
    """
    Renders and downloads a printable, automated HTML forensic certificate for a completed analysis.
    """
    report_data = reports_cache.get(file_name)
    if not report_data:
        raise HTTPException(status_code=404, detail="No analysis record found for this file. Run analysis first.")
        
    html_content = reporter.generate_html_report(report_data)
    
    headers = {
        "Content-Disposition": f"attachment; filename=ChronosForensics_Report_{file_name}.html"
    }
    return Response(content=html_content, media_type="text/html", headers=headers)

if __name__ == "__main__":
    import uvicorn
    # Start ASGI server on port 8000
    uvicorn.run("app.backend.main:app", host="127.0.0.1", port=8000, reload=True)
