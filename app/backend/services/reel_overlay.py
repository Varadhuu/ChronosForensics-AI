def _merge_timeline_zones(duration, flagged_segments):
    """Splits [0, duration] into contiguous 'authentic' and 'ai_altered' percentage spans."""
    if duration <= 0:
        return [{"kind": "authentic", "start_pct": 0.0, "width_pct": 100.0, "start_time": 0.0, "end_time": 0.0}]

    sorted_segs = sorted(flagged_segments, key=lambda s: s["start_time"])
    zones = []
    cursor = 0.0

    for seg in sorted_segs:
        s_t = max(cursor, min(duration, float(seg["start_time"])))
        e_t = max(s_t, min(duration, float(seg["end_time"])))
        if s_t > cursor + 1e-4:
            zones.append({
                "kind": "authentic",
                "start_pct": round((cursor / duration) * 100.0, 2),
                "width_pct": round(((s_t - cursor) / duration) * 100.0, 2),
                "start_time": round(cursor, 2),
                "end_time": round(s_t, 2),
            })
        if e_t > s_t + 1e-4:
            zones.append({
                "kind": "ai_altered",
                "start_pct": round((s_t / duration) * 100.0, 2),
                "width_pct": round(((e_t - s_t) / duration) * 100.0, 2),
                "start_time": round(s_t, 2),
                "end_time": round(e_t, 2),
                "confidence": round(float(seg.get("avg_confidence", 0.0)) * 100.0, 1),
            })
        cursor = max(cursor, e_t)

    if cursor < duration - 1e-4:
        zones.append({
            "kind": "authentic",
            "start_pct": round((cursor / duration) * 100.0, 2),
            "width_pct": round(((duration - cursor) / duration) * 100.0, 2),
            "start_time": round(cursor, 2),
            "end_time": round(duration, 2),
        })

    return zones or [{"kind": "authentic", "start_pct": 0.0, "width_pct": 100.0, "start_time": 0.0, "end_time": round(duration, 2)}]


def build_reel_overlay_summary(report_data):
    """
    Generates the Social Reel AI Overlay breakdown directly from the Dual-Domain
    CNN-BiLSTM analysis report (AI duration %, flagged seconds, and altered region).
    """
    meta = report_data["metadata"]
    segments = report_data.get("flagged_segments", [])
    duration = float(meta.get("duration") or 0.0)

    flagged_duration = sum(float(s.get("duration", 0.0)) for s in segments)
    ai_duration_pct = round(min(100.0, (flagged_duration / duration) * 100.0), 1) if duration > 0 else 0.0
    if meta.get("global_verdict") == "FAKE" and ai_duration_pct == 0.0:
        ai_duration_pct = round(float(meta.get("global_confidence", 0.5)) * 100.0, 1)

    # If nearly the entire clip (>= 97%) is a single continuous AI span, snap boundary stride to 100%
    if len(segments) == 1 and ai_duration_pct >= 97.0:
        ai_duration_pct = 100.0
        segments = [{
            **segments[0],
            "start_time": 0.0,
            "end_time": duration,
            "start_time_fmt": "00:00.00",
            "end_time_fmt": meta.get("duration_fmt", segments[0]["end_time_fmt"]),
            "duration": duration,
        }]
        report_data["flagged_segments"] = segments

    timeline_zones = _merge_timeline_zones(duration, segments)
    verdict = meta.get("global_verdict", "REAL")
    confidence_pct = round(float(meta.get("global_confidence", 0.0)) * 100.0, 1)
    is_authentic = (verdict == "REAL" and len(segments) == 0)

    face_rate = float(meta.get("face_detection_rate", 1.0))
    detection_mode = meta.get("detection_mode", "facial_forensics")
    if is_authentic:
        if detection_mode == "scene_ai_detector":
            plain_summary = (
                f"No synthetic or AI-generated visual traces detected across the {meta.get('duration_fmt', '00:00.00')} clip. "
                f"Frame textures and scene composition match real camera footage."
            )
        elif face_rate < 0.45:
            plain_summary = (
                f"No human face deepfake traces detected (face visible in {round(face_rate * 100)}% of frames). "
                f"Note: CyberForensic is trained on human facial manipulations rather than CGI/non-human scenes."
            )
        else:
            plain_summary = (
                f"No AI facial manipulation detected across the {meta.get('duration_fmt', '00:00.00')} clip. "
                f"Spatial texture, frequency spectrum, and blink/motion continuity match real camera footage."
            )
        altered_region = "None (Authentic)"
        status = "AUTHENTIC"
        headline = "Authentic Reel — 0% AI Altered"
    else:
        windows = ", ".join(f"{s['start_time_fmt']}–{s['end_time_fmt']}" for s in segments[:3]) or "full clip"
        if detection_mode == "scene_ai_detector":
            plain_summary = (
                f"{ai_duration_pct}% of this Reel ({windows}) contains AI-generated / synthetic scene content "
                f"with {confidence_pct}% detection confidence."
            )
            altered_region = "Full-Frame Synthetic / CGI Scene"
        else:
            plain_summary = (
                f"{ai_duration_pct}% of this Reel ({windows}) contains AI-altered facial content "
                f"with {confidence_pct}% detection confidence."
            )
            altered_region = "Facial / Lip-Sync Region"
        status = "AI_ALTERED"
        headline = f"{ai_duration_pct}% of Reel is AI-Altered"

    return {
        "status": status,
        "is_authentic": is_authentic,
        "headline": headline,
        "plain_summary": plain_summary,
        "ai_duration_percent": 0.0 if is_authentic else ai_duration_pct,
        "confidence_percent": confidence_pct,
        "altered_region": altered_region,
        "timeline_zones": timeline_zones,
    }
