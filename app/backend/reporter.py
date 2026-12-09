import time
import numpy as np
from datetime import datetime

class ForensicReporter:
    """
    Processes frame-by-frame deepfake probabilities to smooth predictions,
    localize manipulated video segments, and generate forensic JSON and HTML reports.
    """
    def __init__(self, threshold=0.5, min_segment_duration_sec=0.3):
        self.threshold = threshold
        self.min_segment_duration_sec = min_segment_duration_sec

    def smooth_predictions(self, frame_probs, window_size=5):
        """
        Applies a moving average filter using edge replication so boundary frames
        are not artificially pulled down toward zero.
        """
        if len(frame_probs) == 0:
            return np.array([])
        if len(frame_probs) < window_size:
            return np.array(frame_probs)

        pad_left = window_size // 2
        pad_right = window_size - 1 - pad_left
        padded = np.pad(np.asarray(frame_probs, dtype=np.float32), (pad_left, pad_right), mode="edge")
        kernel = np.ones(window_size, dtype=np.float32) / window_size
        smoothed = np.convolve(padded, kernel, mode="valid")
        return np.clip(smoothed, 0.0, 1.0)

    def format_timestamp(self, seconds):
        """
        Formats float seconds into MM:SS.hundredths
        """
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        hundredths = int((seconds - int(seconds)) * 100)
        return f"{minutes:02d}:{secs:02d}.{hundredths:02d}"

    def _build_segment(self, frames_data, smoothed_probs, start_idx, end_idx_exclusive, fps):
        """Builds a localized segment record using actual frame timestamps when present."""
        last_idx = end_idx_exclusive - 1
        start_time = float(frames_data[start_idx]["timestamp"]) if start_idx < len(frames_data) and "timestamp" in frames_data[start_idx] else (start_idx / fps)
        end_time = float(frames_data[last_idx]["timestamp"]) if last_idx < len(frames_data) and "timestamp" in frames_data[last_idx] else (last_idx / fps)
        start_frame = int(frames_data[start_idx]["frame_idx"]) if start_idx < len(frames_data) and "frame_idx" in frames_data[start_idx] else start_idx
        end_frame = int(frames_data[last_idx]["frame_idx"]) if last_idx < len(frames_data) and "frame_idx" in frames_data[last_idx] else last_idx

        segment_probs = smoothed_probs[start_idx:end_idx_exclusive]
        avg_conf = float(np.mean(segment_probs))
        max_conf = float(np.max(segment_probs))
        duration = max(1.0 / fps, (end_time - start_time) + (1.0 / fps))

        return {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_time": start_time,
            "end_time": end_time,
            "start_time_fmt": self.format_timestamp(start_time),
            "end_time_fmt": self.format_timestamp(end_time),
            "duration": float(duration),
            "avg_confidence": avg_conf,
            "max_confidence": max_conf,
            "risk_level": "CRITICAL" if avg_conf >= 0.8 else "SUSPICIOUS",
        }

    def localize_manipulated_segments(self, frames_data, smoothed_probs, fps, threshold=None):
        """
        Identifies contiguous sequences where smoothed probability exceeds the threshold.
        """
        total_frames = len(smoothed_probs)
        min_frames = max(1, int(self.min_segment_duration_sec * fps))

        if threshold is None:
            threshold = self.threshold

        segments = []
        in_segment = False
        start_idx = 0

        for idx in range(total_frames):
            is_flagged = smoothed_probs[idx] >= threshold
            if is_flagged and not in_segment:
                in_segment = True
                start_idx = idx
            elif not is_flagged and in_segment:
                in_segment = False
                if (idx - start_idx) >= min_frames:
                    segments.append(self._build_segment(frames_data, smoothed_probs, start_idx, idx, fps))

        if in_segment and (total_frames - start_idx) >= min_frames:
            segments.append(self._build_segment(frames_data, smoothed_probs, start_idx, total_frames, fps))

        return segments

    def generate_report_data(self, pipeline_result):
        """
        Takes raw pipeline results and adds smoothed probabilities and localization.
        """
        fps = pipeline_result["fps"]
        frames = pipeline_result["frames"]
        raw_probs = [f["prob"] for f in frames]
        
        # Smooth and localize
        smoothed_probs = self.smooth_predictions(raw_probs)
        for idx, f in enumerate(frames):
            f["smoothed_prob"] = float(smoothed_probs[idx])
            
        # Calculate dynamic threshold:
        # If overall clip is FAKE, but frame probabilities hover below the 0.5 threshold,
        # we adjust the threshold dynamically to capture the top 30% most anomalous frames.
        effective_threshold = self.threshold
        clip_prob = pipeline_result["clip_prob"]
        
        if clip_prob >= 0.5:
            max_prob = np.max(smoothed_probs) if len(smoothed_probs) > 0 else 0.0
            if max_prob < self.threshold:
                effective_threshold = max(0.1, float(np.percentile(smoothed_probs, 70)))
                
        flagged_segments = self.localize_manipulated_segments(
            frames, smoothed_probs, fps, threshold=effective_threshold
        )
        
        # Fallback: If clip is FAKE but no contiguous segments were flagged (e.g. flat scores),
        # flag the entire timeline as one suspicious segment since the video is fully manipulated.
        if clip_prob >= 0.5 and len(flagged_segments) == 0 and len(smoothed_probs) > 0:
            avg_conf = float(np.mean(smoothed_probs))
            max_conf = float(np.max(smoothed_probs))
            total_frames = len(smoothed_probs)
            
            flagged_segments.append({
                "start_frame": 0,
                "end_frame": total_frames - 1,
                "start_time": 0.0,
                "end_time": (total_frames - 1) / fps,
                "start_time_fmt": self.format_timestamp(0.0),
                "end_time_fmt": self.format_timestamp((total_frames - 1) / fps),
                "duration": total_frames / fps,
                "avg_confidence": avg_conf if avg_conf > 0 else clip_prob,
                "max_confidence": max_conf if max_conf > 0 else clip_prob,
                "risk_level": "CRITICAL" if clip_prob >= 0.8 else "SUSPICIOUS"
            })
            
        # Add timestamp formatting to frame objects for reference
        for f in frames:
            f["timestamp_fmt"] = self.format_timestamp(f["timestamp"])
            
        report_data = {
            "metadata": {
                "file_name": pipeline_result["file_name"],
                "sha256": pipeline_result.get("sha256", "N/A"),
                "fps": fps,
                "total_frames": pipeline_result["total_frames"],
                "duration": pipeline_result["duration"],
                "duration_fmt": self.format_timestamp(pipeline_result["duration"]),
                "face_detection_rate": pipeline_result["face_detection_rate"],
                "detection_mode": pipeline_result.get("detection_mode", "facial_forensics"),
                "analysis_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "integrity_index": float(1.0 - pipeline_result["clip_prob"]),
                "global_verdict": pipeline_result["verdict"],
                "global_confidence": pipeline_result["clip_prob"]
            },
            "flagged_segments": flagged_segments,
            "frames": frames,
            "previews": pipeline_result.get("previews", [])
        }
        
        return report_data

    def generate_html_report(self, report_data):
        """
        Renders a printable forensic HTML report document using CSS styling.
        """
        meta = report_data["metadata"]
        segments = report_data["flagged_segments"]
        
        # Calculate localized integrity summary
        total_suspicious_duration = sum(s["duration"] for s in segments)
        suspicious_percent = (total_suspicious_duration / meta["duration"]) * 100 if meta["duration"] > 0 else 0
        
        # Build HTML content
        segments_rows_html = ""
        if len(segments) == 0:
            segments_rows_html = """
            <tr>
                <td colspan="6" class="no-data">No manipulated segments detected. The video sequence exhibits standard physiological and temporal continuity.</td>
            </tr>
            """
        else:
            for s in segments:
                risk_class = "risk-critical" if s["risk_level"] == "CRITICAL" else "risk-suspicious"
                segments_rows_html += f"""
                <tr>
                    <td>{s['start_time_fmt']} - {s['end_time_fmt']}</td>
                    <td>{s['duration']:.2f}s</td>
                    <td>{s['start_frame']} - {s['end_frame']}</td>
                    <td>{s['avg_confidence']*100:.1f}%</td>
                    <td>{s['max_confidence']*100:.1f}%</td>
                    <td><span class="badge {risk_class}">{s['risk_level']}</span></td>
                </tr>
                """

        # Generate HTML page template
        html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>ChronosForensics - Analysis Report</title>
    <style>
        body {{
            font-family: 'Courier New', Courier, monospace, Arial, sans-serif;
            background: #fff;
            color: #000;
            padding: 40px;
            margin: 0;
            line-height: 1.4;
        }}
        .report-header {{
            border-bottom: 3px double #000;
            padding-bottom: 20px;
            margin-bottom: 30px;
            text-align: center;
        }}
        .report-header h1 {{
            margin: 0 0 5px 0;
            font-size: 28px;
            letter-spacing: 2px;
        }}
        .report-header p {{
            margin: 0;
            font-size: 14px;
            color: #555;
            text-transform: uppercase;
        }}
        .verdict-box {{
            border: 2px solid #000;
            padding: 15px;
            margin-bottom: 30px;
            text-align: center;
            background: #f8f9fa;
        }}
        .verdict-title {{
            font-weight: bold;
            font-size: 16px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 5px;
        }}
        .verdict-value {{
            font-size: 32px;
            font-weight: 900;
            letter-spacing: 3px;
        }}
        .verdict-value.fake {{
            color: #dc3545;
        }}
        .verdict-value.real {{
            color: #198754;
        }}
        .section {{
            margin-bottom: 30px;
        }}
        .section-title {{
            font-size: 16px;
            font-weight: bold;
            border-bottom: 1px solid #000;
            padding-bottom: 5px;
            margin-bottom: 15px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        table.meta-table, table.data-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            margin-bottom: 20px;
        }}
        table.meta-table td {{
            padding: 6px 12px;
            vertical-align: top;
        }}
        table.meta-table td.label {{
            font-weight: bold;
            width: 30%;
            text-transform: uppercase;
            font-size: 12px;
        }}
        table.data-table th, table.data-table td {{
            border: 1px solid #000;
            padding: 8px 10px;
            text-align: center;
        }}
        table.data-table th {{
            background: #f2f2f2;
            text-transform: uppercase;
            font-size: 12px;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 8px;
            font-size: 11px;
            font-weight: bold;
            border-radius: 3px;
            color: #fff;
        }}
        .risk-critical {{
            background-color: #dc3545;
        }}
        .risk-suspicious {{
            background-color: #fd7e14;
        }}
        .no-data {{
            padding: 20px !important;
            font-style: italic;
            color: #666;
        }}
        .report-footer {{
            margin-top: 60px;
            border-top: 1px solid #000;
            padding-top: 20px;
            font-size: 11px;
            color: #777;
        }}
        .sign-off-container {{
            display: flex;
            justify-content: space-between;
            margin-top: 50px;
        }}
        .signature-line {{
            width: 40%;
            border-top: 1px solid #000;
            text-align: center;
            padding-top: 5px;
            font-size: 12px;
            text-transform: uppercase;
        }}
        /* Print rules */
        @media print {{
            body {{
                padding: 20px;
            }}
            .no-print {{
                display: none;
            }}
        }}
    </style>
</head>
<body>
    <div class="report-header">
        <h1>CHRONOSFORENSICS INTEGRITY REPORT</h1>
        <p>Hybrid Dual-Domain CNN-BiLSTM Video Deepfake Localization Framework</p>
    </div>
    
    <div class="verdict-box">
        <div class="verdict-title">Forensic Assessment Verdict</div>
        <div class="verdict-value {'fake' if meta['global_verdict'] == 'FAKE' else 'real'}">
            {meta['global_verdict']}
        </div>
        <div style="font-size: 12px; margin-top: 5px; color: #555;">
            Confidence Score: {meta['global_confidence']*100:.2f}% | Integrity Index: {meta['integrity_index']*100:.2f}%
        </div>
    </div>
    
    <div class="section">
        <div class="section-title">Case and File Metadata</div>
        <table class="meta-table">
            <tr>
                <td class="label">Target File Name:</td>
                <td>{meta['file_name']}</td>
                <td class="label">Analysis Date/Time:</td>
                <td>{meta['analysis_date']}</td>
            </tr>
            <tr>
                <td class="label">Video Duration:</td>
                <td>{meta['duration_fmt']} ({meta['total_frames']} frames)</td>
                <td class="label">Sampling Rate:</td>
                <td>{meta['fps']:.2f} FPS</td>
            </tr>
            <tr>
                <td class="label">Face Detection Rate:</td>
                <td>{meta['face_detection_rate']*100:.2f}%</td>
                <td class="label">Suspicious Segments:</td>
                <td>{len(segments)} segment(s) identified</td>
            </tr>
            <tr>
                <td class="label">Manipulated Fraction:</td>
                <td colspan="3">{suspicious_percent:.1f}% of entire timeline ({total_suspicious_duration:.2f} seconds)</td>
            </tr>
            <tr>
                <td class="label">SHA-256 Digest:</td>
                <td colspan="3" style="word-break: break-all; font-size: 11px;">{meta.get('sha256', 'N/A')}</td>
            </tr>
        </table>
    </div>
    
    <div class="section">
        <div class="section-title">Localized Manipulation Timeline</div>
        <table class="data-table">
            <thead>
                <tr>
                    <th>Suspicious Interval (Time)</th>
                    <th>Duration</th>
                    <th>Frame Span</th>
                    <th>Avg Confidence</th>
                    <th>Max Confidence</th>
                    <th>Risk Severity</th>
                </tr>
            </thead>
            <tbody>
                {segments_rows_html}
            </tbody>
        </table>
    </div>

    <div class="section">
        <div class="section-title">Methodology & Forensic Footprints</div>
        <p style="font-size: 12px; color: #333; margin: 0 0 10px 0;">
            <strong>Frequency Domain (DCT Branch):</strong> The system extracts block-wise 2D Discrete Cosine Transform patterns to locate high-frequency grid gridlines and GAN checkerboard artifacts. Aggressive lossy compression artifacts are parsed to isolate compression-resilient forgery indicators.
        </p>
        <p style="font-size: 12px; color: #333; margin: 0;">
            <strong>Temporal Domain (BiLSTM Branch):</strong> Frame sequence embeddings are run through a Bidirectional LSTM. Physiological blink rate dynamics and inter-frame facial coordinate boundary trajectories are modeled to identify micro-expression temporal disruptions.
        </p>
    </div>
    
    <div class="sign-off-container">
        <div class="signature-line">
            ChronosForensics Automated Auditor
        </div>
        <div class="signature-line">
            Lead Forensic Analyst
        </div>
    </div>
    
    <div class="report-footer">
        <div style="float: left;">CHRONOSFORENSICS REPORT ID: CF-{int(time.time()) % 1000000}</div>
        <div style="float: right;">Page 1 of 1</div>
        <div style="clear: both; text-align: center; padding-top: 10px;">
            CONFIDENTIAL - DIGITAL FORENSIC EVIDENCE - FOR COURT USE ONLY
        </div>
    </div>
</body>
</html>
"""
        return html_template
