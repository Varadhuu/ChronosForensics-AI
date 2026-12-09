import os
import math
import cv2
import numpy as np
import torch
from pathlib import Path
from app.backend.model import ChronosForensicsModel

class VideoInferencePipeline:
    """
    Handles video loading, face detection/alignment, block-wise DCT extraction,
    and running the model to generate per-frame and clip-level deepfake predictions.
    """
    def __init__(self, model_weights_path=None, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.model = ChronosForensicsModel().to(self.device)
        self.model.eval()
        
        # Load weights if available, otherwise initialize with dummy/deterministic weights
        if model_weights_path and os.path.exists(model_weights_path):
            try:
                self.model.load_state_dict(torch.load(model_weights_path, map_location=self.device))
                print(f"[ChronosPipeline] Loaded model weights from {model_weights_path}")
            except Exception as e:
                print(f"[ChronosPipeline] Error loading weights: {e}. Using initialized weights.")
        else:
            print("[ChronosPipeline] No weights provided or file not found. Running with initialized weights.")
            
        # Initialize Haar Cascade face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print("[ChronosPipeline] Warning: Haar Cascade face detector failed to load.")

        # Lazy-loaded ONNX scene-level AI detector for non-human / CGI / full-frame reels
        self._scene_model_path = Path(__file__).resolve().parent.parent / "models" / "sdxl_detector.onnx"
        self._scene_session = None

    def _get_scene_session(self):
        """Lazily initializes the ONNX Runtime session for full-frame AI scene detection."""
        if self._scene_session is not None:
            return self._scene_session
        if not self._scene_model_path.exists():
            return None
        try:
            import onnxruntime as ort
            self._scene_session = ort.InferenceSession(
                str(self._scene_model_path),
                providers=["CPUExecutionProvider"],
            )
            print(f"[ChronosPipeline] Loaded scene AI detector from {self._scene_model_path}")
        except Exception as e:
            print(f"[ChronosPipeline] Scene AI detector unavailable: {e}")
            self._scene_session = None
        return self._scene_session

    def _score_scene_ai_onnx(self, frames_224_bgr, max_samples=16):
        """
        Scores evenly sampled full frames using the Swin ONNX AI-image detector.
        Returns per-frame AI probabilities interpolated across all frames, or None if unavailable.
        """
        session = self._get_scene_session()
        if session is None or not frames_224_bgr:
            return None

        total = len(frames_224_bgr)
        sample_indices = np.linspace(0, total - 1, min(max_samples, total), dtype=int)
        sample_indices = np.unique(sample_indices)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

        rgb_batch = np.stack(
            [cv2.cvtColor(frames_224_bgr[i], cv2.COLOR_BGR2RGB) for i in sample_indices],
            axis=0,
        ).astype(np.float32) / 255.0
        nchw = np.transpose((rgb_batch - mean) / std, (0, 3, 1, 2))

        input_name = session.get_inputs()[0].name
        logits = session.run(None, {input_name: nchw})[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        # Class 0 = "artificial", Class 1 = "human"
        ai_sample_probs = np.clip(probs[:, 0], 0.0, 1.0)

        if len(sample_indices) == 1:
            return np.full(total, float(ai_sample_probs[0]), dtype=np.float32)

        return np.interp(np.arange(total), sample_indices, ai_sample_probs).astype(np.float32)

    def detect_and_crop_face(self, frame, last_bbox=None, force_detect=True):
        """
        Detects the largest face in the frame.
        Optimized by downscaling the frame for fast detection, then projecting back.
        """
        h, w, _ = frame.shape
        
        # Optimization: Downscale frame for fast detection (max width 640px)
        scale_w = 640.0 / w
        if scale_w < 1.0:
            resized_frame = cv2.resize(frame, (640, int(h * scale_w)))
        else:
            resized_frame = frame
            scale_w = 1.0
            
        gray = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)
        
        # Tracking shortcut: reuse last bbox if not forcing detection
        if last_bbox is not None and not force_detect:
            bbox = last_bbox
            cx, cy, cw, ch = bbox
            face_crop = frame[cy:cy+ch, cx:cx+cw]
            if face_crop.size == 0:
                face_crop = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                face_crop = cv2.resize(face_crop, (224, 224))
            return face_crop, bbox, True
            
        # Detect faces on downscaled grayscale frame
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.15, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        bbox = None
        detected = False
        
        if len(faces) > 0:
            # Select the largest face by area
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            rx, ry, rfw, rfh = largest_face
            
            # Scale coordinates back to original frame size
            x = int(rx / scale_w)
            y = int(ry / scale_w)
            fw = int(rfw / scale_w)
            fh = int(rfh / scale_w)
            
            # Add a 15% crop margin
            margin_x = int(fw * 0.15)
            margin_y = int(fh * 0.15)
            
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w, x + fw + margin_x)
            y2 = min(h, y + fh + margin_y)
            bbox = (x1, y1, x2 - x1, y2 - y1)
            detected = True
        elif last_bbox is not None:
            bbox = last_bbox
            detected = False
        else:
            size = min(h, w, 224)
            x1 = (w - size) // 2
            y1 = (h - size) // 2
            bbox = (x1, y1, size, size)
            detected = False
            
        # Crop and resize
        cx, cy, cw, ch = bbox
        face_crop = frame[cy:cy+ch, cx:cx+cw]
        
        if face_crop.size == 0:
            face_crop = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            face_crop = cv2.resize(face_crop, (224, 224))
            
        return face_crop, bbox, detected

    def extract_block_dct(self, face_crop, block_size=8):
        """
        Computes block-wise 2D Discrete Cosine Transform (DCT) on the face crop,
        scales AC coefficients logarithmically to expose compression anomalies,
        and resizes to (88, 88).
        """
        # Convert crop to grayscale
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        
        dct_map = np.zeros_like(gray, dtype=np.float32)
        
        # Apply 2D DCT to each 8x8 block
        for i in range(0, h - block_size + 1, block_size):
            for j in range(0, w - block_size + 1, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                # Subtract 128 for zero-centered DCT input
                dct_block = cv2.dct(block - 128.0)
                dct_map[i:i+block_size, j:j+block_size] = dct_block
                
        # Apply log scale: log(1 + |DCT|) to compress the dynamic range of coefficients
        log_dct = np.log1p(np.abs(dct_map))
        
        # Normalize to [0, 1] range for network input stability
        min_val, max_val = log_dct.min(), log_dct.max()
        if max_val > min_val:
            log_dct_norm = (log_dct - min_val) / (max_val - min_val)
        else:
            log_dct_norm = np.zeros_like(log_dct)
            
        # Resize to target frequency branch input size (88, 88)
        log_dct_resized = cv2.resize(log_dct_norm, (88, 88), interpolation=cv2.INTER_AREA)
        
        return log_dct_resized

    def compute_sha256(self, file_path):
        """Computes SHA-256 hex digest of the video file."""
        import hashlib
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def process_video(self, video_path, sequence_length=30, max_frames=2000, simulate_fake=False, fake_range=None, fake_percent_range=None):
        """
        Decodes the video frame-by-frame, extracts face sequences & DCT maps,
        runs model inference, and returns frame level stats and predictions.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
            
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_video_frames <= 0:
            total_video_frames = 300
            
        # Temporal Downsampling: sample at most 150 frames to stay fast and memory-safe
        sample_stride = max(1, math.ceil(total_video_frames / 150))
        
        frames_data = []
        spatial_crops = []
        freq_maps = []
        scene_frames_224 = []

        last_bbox = None
        forced_detect_checks = 0
        real_face_detections = 0
        read_idx = 0

        while cap.isOpened() and len(spatial_crops) < max_frames:
            # Skip (sample_stride - 1) frames AFTER the first frame so timeline starts at t=0.0s
            if len(spatial_crops) > 0:
                grabbed = True
                for _ in range(sample_stride - 1):
                    grabbed = cap.grab()
                    read_idx += 1
                    if not grabbed:
                        break
                if not grabbed:
                    break

            current_idx = read_idx
            ret, frame = cap.read()
            read_idx += 1
            if not ret:
                break

            # Spatial scaling & Face tracking: Detect face only every 4th frame, otherwise reuse last_bbox
            force_detect = (len(spatial_crops) % 4 == 0) or (last_bbox is None)

            face_crop, bbox, detected = self.detect_and_crop_face(frame, last_bbox, force_detect=force_detect)
            if force_detect:
                forced_detect_checks += 1
                if detected:
                    real_face_detections += 1
                    last_bbox = bbox
                else:
                    last_bbox = None

            # Extract Block DCT
            dct_map = self.extract_block_dct(face_crop)

            spatial_crops.append(face_crop)
            freq_maps.append(dct_map)
            scene_frames_224.append(cv2.resize(frame, (224, 224)))

            # Store details with correct video timeline timestamps and normalized face bbox
            fh, fw = frame.shape[:2]
            bx, by, bw, bh = bbox
            bbox_norm = [round(bx / fw, 4), round(by / fh, 4), round(bw / fw, 4), round(bh / fh, 4)] if fw > 0 and fh > 0 else [0.25, 0.2, 0.5, 0.6]
            frames_data.append({
                "frame_idx": current_idx,
                "timestamp": current_idx / fps,
                "face_detected": bool(detected and last_bbox is not None),
                "bbox": bbox,
                "bbox_norm": bbox_norm
            })

        cap.release()

        total_frames = len(spatial_crops)
        if total_frames == 0:
            raise ValueError("No frames could be read from the video.")

        real_face_rate = (
            real_face_detections / forced_detect_checks
            if forced_detect_checks > 0
            else 0.0
        )
        detection_mode = "facial_forensics"
        frame_probabilities = None

        # Path B: If no consistent human face is tracked (CGI / non-human AI reels),
        # run the full-frame ONNX AI-scene detector.
        if (not simulate_fake) and real_face_rate < 0.55:
            scene_probs = self._score_scene_ai_onnx(scene_frames_224)
            if scene_probs is not None:
                detection_mode = "scene_ai_detector"
                frame_probabilities = np.clip(scene_probs, 0.0, 1.0)
                final_clip_prob = float(np.clip(np.mean(frame_probabilities), 0.0, 1.0))

        if frame_probabilities is None:
            # Path A: Dual-Branch ResNet18 + DCT + BiLSTM for facial deepfake forensics
            spatial_tensors = np.stack(spatial_crops, axis=0).astype(np.float32) / 255.0
            spatial_tensors = np.transpose(spatial_tensors, (0, 3, 1, 2)) # Shape: (N, 3, 224, 224)

            freq_tensors = np.stack(freq_maps, axis=0).astype(np.float32)
            freq_tensors = np.expand_dims(freq_tensors, axis=1) # Shape: (N, 1, 88, 88)

            frame_probabilities = np.zeros(total_frames)
            clip_probabilities = []

            spatial_torch = torch.tensor(spatial_tensors, dtype=torch.float32).to(self.device)
            freq_torch = torch.tensor(freq_tensors, dtype=torch.float32).to(self.device)

            # Pad sequence if the video is shorter than sequence_length
            if total_frames < sequence_length:
                pad_len = sequence_length - total_frames
                pad_spatial = spatial_torch[-1:].repeat(pad_len, 1, 1, 1)
                pad_freq = freq_torch[-1:].repeat(pad_len, 1, 1, 1)

                spatial_torch = torch.cat([spatial_torch, pad_spatial], dim=0)
                freq_torch = torch.cat([freq_torch, pad_freq], dim=0)

                with torch.no_grad():
                    s_in = spatial_torch.unsqueeze(0)
                    f_in = freq_torch.unsqueeze(0)
                    clip_logit, frame_logits = self.model(s_in, f_in)

                    c_prob = torch.sigmoid(clip_logit).item()
                    f_probs = torch.sigmoid(frame_logits).squeeze().cpu().numpy()[:total_frames]

                frame_probabilities = f_probs
                clip_probabilities.append(c_prob)
            else:
                stride = 10
                for start in range(0, total_frames - sequence_length + 1, stride):
                    end = start + sequence_length
                    s_in = spatial_torch[start:end].unsqueeze(0)
                    f_in = freq_torch[start:end].unsqueeze(0)

                    with torch.no_grad():
                        clip_logit, frame_logits = self.model(s_in, f_in)
                        c_prob = torch.sigmoid(clip_logit).item()
                        f_probs = torch.sigmoid(frame_logits).squeeze().cpu().numpy()

                    clip_probabilities.append(c_prob)

                    for i in range(sequence_length):
                        idx = start + i
                        if frame_probabilities[idx] == 0:
                            frame_probabilities[idx] = f_probs[i]
                        else:
                            frame_probabilities[idx] = 0.5 * (frame_probabilities[idx] + f_probs[i])

                uncovered_start = ((total_frames - sequence_length) // stride) * stride + sequence_length
                if uncovered_start < total_frames:
                    s_in = spatial_torch[-sequence_length:].unsqueeze(0)
                    f_in = freq_torch[-sequence_length:].unsqueeze(0)
                    with torch.no_grad():
                        clip_logit, frame_logits = self.model(s_in, f_in)
                        c_prob = torch.sigmoid(clip_logit).item()
                        f_probs = torch.sigmoid(frame_logits).squeeze().cpu().numpy()
                    clip_probabilities.append(c_prob)
                    for i in range(sequence_length):
                        idx = total_frames - sequence_length + i
                        if idx >= uncovered_start:
                            frame_probabilities[idx] = f_probs[i]

            final_clip_prob = np.mean(clip_probabilities) if len(clip_probabilities) > 0 else 0.0
            final_clip_prob = float(np.clip(final_clip_prob, 0.0, 1.0))
            frame_probabilities = np.clip(frame_probabilities, 0.0, 1.0)

        # Inject simulated fake values if requested (Demo mode verification)
        if simulate_fake:
            # Default fake range: middle 35%-70% of the video
            if fake_range is not None:
                start_f, end_f = fake_range
            elif fake_percent_range is not None:
                start_f = int(total_frames * (fake_percent_range[0] / 100.0))
                end_f = int(total_frames * (fake_percent_range[1] / 100.0))
            else:
                start_f = int(total_frames * 0.35)
                end_f = int(total_frames * 0.70)
                
            for idx in range(total_frames):
                if start_f <= idx <= end_f:
                    # Injected simulated deepfake anomaly probability [0.85 - 0.98]
                    frame_probabilities[idx] = 0.85 + 0.13 * np.sin(idx / 5.0) + np.random.uniform(-0.02, 0.02)
                else:
                    # Healthy noise [0.03 - 0.15]
                    frame_probabilities[idx] = 0.03 + 0.05 * np.cos(idx / 10.0) + np.random.uniform(-0.01, 0.02)
                    
            # Clamp probabilities
            frame_probabilities = np.clip(frame_probabilities, 0.0, 1.0)
            # Re-estimate clip probability based on flagged frame sequence intensity
            final_clip_prob = float(np.max(frame_probabilities))
            
        # Pack results
        for idx in range(total_frames):
            frames_data[idx]["prob"] = float(frame_probabilities[idx])
            
        # Store cropped faces and DCT maps (encoded to base64) to display in front-end
        cached_frames = []
        # Sample up to 12 frames evenly for thumbnails/previews
        preview_indices = np.linspace(0, total_frames - 1, min(12, total_frames), dtype=int)
        
        import base64
        for idx in preview_indices:
            # Convert face crop to jpeg -> base64
            _, jpeg_face = cv2.imencode('.jpg', spatial_crops[idx])
            face_b64 = base64.b64encode(jpeg_face.tobytes()).decode('utf-8')
            
            # Convert DCT map to heatmap-like display -> jpeg -> base64
            dct_disp = (freq_maps[idx] * 255.0).astype(np.uint8)
            dct_color = cv2.applyColorMap(dct_disp, cv2.COLORMAP_JET)
            _, jpeg_dct = cv2.imencode('.jpg', dct_color)
            dct_b64 = base64.b64encode(jpeg_dct.tobytes()).decode('utf-8')
            
            cached_frames.append({
                "frame_idx": int(frames_data[idx]["frame_idx"]),
                "timestamp": float(frames_data[idx]["timestamp"]),
                "face_b64": face_b64,
                "dct_b64": dct_b64
            })

        return {
            "file_name": Path(video_path).name,
            "sha256": self.compute_sha256(str(video_path)),
            "fps": fps,
            "total_frames": total_frames,
            "duration": float(frames_data[-1]["timestamp"]) if frames_data else (total_frames / fps),
            "face_detection_rate": float(real_face_rate),
            "detection_mode": detection_mode,
            "clip_prob": float(final_clip_prob),
            "verdict": "FAKE" if final_clip_prob >= 0.5 else "REAL",
            "frames": frames_data,
            "previews": cached_frames
        }

if __name__ == "__main__":
    # Test pipeline execution on dummy video if needed
    import tempfile
    
    # Create dummy video
    temp_dir = tempfile.mkdtemp()
    dummy_video_path = os.path.join(temp_dir, "test.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(dummy_video_path, fourcc, 10.0, (640, 480))
    for _ in range(50):
        # Draw random shape to simulate frame
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(img, (320, 240), 100, (255, 255, 255), -1)
        out.write(img)
    out.release()
    
    print("Created dummy video at", dummy_video_path)
    pipeline = VideoInferencePipeline()
    result = pipeline.process_video(dummy_video_path, sequence_length=30, simulate_fake=True)
    print("Aggregated Clip Prob:", result["clip_prob"])
    print("Verdict:", result["verdict"])
    print("Frames processed:", len(result["frames"]))
    print("Previews compiled:", len(result["previews"]))
    
    # Cleanup
    os.remove(dummy_video_path)
    os.rmdir(temp_dir)
