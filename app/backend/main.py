import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.backend.pipeline import VideoInferencePipeline
from app.backend.reporter import ForensicReporter
from app.backend.routes.analysis_routes import create_analysis_router

app = FastAPI(
    title="CyberForensic API",
    description="Backend API for hybrid CNN-BiLSTM deepfake localization & Reel verification",
    version="2.0.0",
)

# Workspace directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = BASE_DIR / "app" / "uploads"
LEGACY_FRONTEND_DIR = BASE_DIR / "app" / "frontend"
REACT_DIST_DIR = BASE_DIR / "app" / "frontend-react" / "dist"
CACHE_DIR = BASE_DIR / "app" / "cache"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(LEGACY_FRONTEND_DIR / "css", exist_ok=True)
os.makedirs(LEGACY_FRONTEND_DIR / "js", exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Mount legacy static assets (placeholder images & optional fallback)
app.mount("/css", StaticFiles(directory=str(LEGACY_FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(LEGACY_FRONTEND_DIR / "js")), name="js")

if (REACT_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(REACT_DIST_DIR / "assets")), name="react-assets")

# In-memory session store
reports_cache = {}

# Initialize pipeline and reporter
weights_file = BASE_DIR / "app" / "chronos_model.pth"
pipeline = VideoInferencePipeline(
    model_weights_path=str(weights_file) if weights_file.exists() else None,
    device="cpu",
)
reporter = ForensicReporter(threshold=0.5, min_segment_duration_sec=0.3)

# Register modular API routes
app.include_router(
    create_analysis_router(
        upload_dir=UPLOAD_DIR,
        pipeline=pipeline,
        reporter=reporter,
        reports_cache=reports_cache,
    )
)


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serves the compiled React frontend if available, with fallback to legacy HTML."""
    react_index = REACT_DIST_DIR / "index.html"
    target = react_index if react_index.exists() else (LEGACY_FRONTEND_DIR / "index.html")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard index.html not found.")
    with open(target, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.backend.main:app", host="127.0.0.1", port=8000, reload=True)
