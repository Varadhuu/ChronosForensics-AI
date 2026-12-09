import re
import time
from pathlib import Path
from urllib.parse import urlparse
import requests


def _detect_platform(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "instagram.com" in host or "instagr.am" in host:
        return "Instagram Reel"
    if "youtube.com" in host or "youtu.be" in host:
        return "YouTube Shorts"
    if "tiktok.com" in host:
        return "TikTok"
    if "x.com" in host or "twitter.com" in host:
        return "X / Twitter"
    return "Web Video"


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return cleaned or f"reel_{int(time.time())}.mp4"


def fetch_video_from_url(url: str, upload_dir: Path) -> dict:
    """
    Downloads a social Reel / Short or direct MP4 URL into upload_dir
    and returns staged filename + basic source metadata.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http:// or https:// video or Reel URL.")

    platform = _detect_platform(url)
    stamp = int(time.time())

    # Direct MP4/MOV/WEBM file download
    if parsed.path.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        raw_name = Path(parsed.path).name or f"web_{stamp}.mp4"
        file_name = _sanitize_filename(f"{stamp}_{raw_name}")
        save_path = upload_dir / file_name
        with requests.get(url, stream=True, timeout=30, headers={"User-Agent": "Mozilla/5.0"}) as resp:
            resp.raise_for_status()
            with open(save_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        return {
            "file_name": file_name,
            "title": raw_name,
            "uploader": "@web_source",
            "platform": platform,
            "video_url": f"/api/uploads/{file_name}",
        }

    # Social media URL download via yt-dlp
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed on the server for social URL fetching.") from exc

    out_tpl = str(upload_dir / f"reel_{stamp}_%(id)s.%(ext)s")
    ydl_opts = {
        "format": "best[ext=mp4][vcodec!=none]/best[ext=mp4]/best",
        "outtmpl": out_tpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
        "socket_timeout": 25,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = Path(ydl.prepare_filename(info))
        if not downloaded_path.exists():
            mp4_candidate = downloaded_path.with_suffix(".mp4")
            if mp4_candidate.exists():
                downloaded_path = mp4_candidate

    if not downloaded_path.exists():
        raise RuntimeError("Could not retrieve a playable video file from that link.")

    uploader = info.get("uploader_id") or info.get("uploader") or info.get("channel") or "social_creator"
    if not str(uploader).startswith("@"):
        uploader = f"@{uploader}"

    return {
        "file_name": downloaded_path.name,
        "title": info.get("title") or "Fetched Social Reel",
        "uploader": str(uploader),
        "platform": platform,
        "video_url": f"/api/uploads/{downloaded_path.name}",
    }
