import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.backend.services.reel_overlay import build_reel_overlay_summary
from app.backend.services.url_fetcher import fetch_video_from_url


class AnalyzeRequest(BaseModel):
    file_name: str
    simulate_fake: bool = False
    fake_start_percent: float = 35.0
    fake_end_percent: float = 70.0


class FetchUrlRequest(BaseModel):
    url: str


def create_analysis_router(upload_dir: Path, pipeline, reporter, reports_cache: dict):
    """Builds the FastAPI APIRouter for video upload, Reel URL fetch, analysis, and report download."""
    router = APIRouter(prefix="/api", tags=["CyberForensic API"])

    @router.post("/upload")
    async def upload_video(file: UploadFile = File(...)):
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in [".mp4", ".avi", ".mov", ".mkv"]:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload MP4, AVI, MOV, or MKV.")

        safe_filename = Path(file.filename).name
        save_path = upload_dir / safe_filename

        try:
            with open(save_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save uploaded video: {e}")

        return {
            "status": "success",
            "file_name": safe_filename,
            "video_url": f"/api/uploads/{safe_filename}",
            "message": "Video successfully uploaded and staged for analysis."
        }

    @router.post("/fetch-url")
    async def fetch_reel_url(request: FetchUrlRequest):
        try:
            result = fetch_video_from_url(request.url, upload_dir)
            return {"status": "success", **result}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(
                status_code=502,
                detail=f"Unable to fetch video from link ({e}). Instagram/social links may require public access or local MP4 upload."
            )

    @router.get("/uploads/{file_name}")
    async def stream_staged_video(file_name: str):
        safe_name = Path(file_name).name
        file_path = upload_dir / safe_name
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Video file not found.")
        return FileResponse(path=str(file_path), media_type="video/mp4")

    @router.post("/analyze")
    async def analyze_video(request: AnalyzeRequest):
        file_path = upload_dir / Path(request.file_name).name
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Requested video file does not exist in staging.")

        try:
            fake_pct = (request.fake_start_percent, request.fake_end_percent) if request.simulate_fake else None
            raw_result = pipeline.process_video(
                video_path=str(file_path),
                sequence_length=30,
                max_frames=2000,
                simulate_fake=request.simulate_fake,
                fake_percent_range=fake_pct,
            )

            final_report = reporter.generate_report_data(raw_result)
            reel_overlay = build_reel_overlay_summary(final_report)
            final_report["reel_overlay"] = reel_overlay
            reports_cache[request.file_name] = final_report

            return {
                "status": "success",
                "metadata": final_report["metadata"],
                "flagged_segments": final_report["flagged_segments"],
                "reel_overlay": reel_overlay,
                "frames": [
                    {
                        "frame_idx": f["frame_idx"],
                        "timestamp": f["timestamp"],
                        "face_detected": f["face_detected"],
                        "bbox_norm": f.get("bbox_norm"),
                        "prob": f["prob"],
                        "smoothed_prob": f["smoothed_prob"],
                    }
                    for f in final_report["frames"]
                ],
                "previews": [
                    {
                        "frame_idx": p["frame_idx"],
                        "timestamp": p["timestamp"],
                        "face_b64": p["face_b64"],
                        "dct_b64": p["dct_b64"],
                    }
                    for p in final_report["previews"]
                ],
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Inference pipeline execution error: {e}")

    @router.get("/report/download/{file_name}")
    async def download_report(file_name: str):
        report_data = reports_cache.get(file_name)
        if not report_data:
            raise HTTPException(status_code=404, detail="No analysis record found for this file. Run analysis first.")

        html_content = reporter.generate_html_report(report_data)
        headers = {"Content-Disposition": f"attachment; filename=CyberForensic_Report_{file_name}.html"}
        return Response(content=html_content, media_type="text/html", headers=headers)

    return router
