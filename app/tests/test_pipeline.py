import unittest
import numpy as np
import torch
import os
import sys

# Ensure backend directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.backend.model import ChronosForensicsModel, FrequencyBranch, SpatialBranch
from app.backend.pipeline import VideoInferencePipeline
from app.backend.reporter import ForensicReporter
from app.backend.services.reel_overlay import build_reel_overlay_summary

class TestChronosModel(unittest.TestCase):
    def test_frequency_branch_shape(self):
        """
        Verify the Frequency branch CNN reduces block-DCT features to correct dimensions.
        """
        B = 4
        # Frequency branch takes (B, 1, 88, 88) log-DCT map
        x = torch.randn(B, 1, 88, 88)
        branch = FrequencyBranch(embedding_dim=128)
        out = branch(x)
        self.assertEqual(out.shape, (B, 128))

    def test_spatial_branch_shape(self):
        """
        Verify the Spatial branch CNN reduces RGB crops to correct dimensions.
        """
        B = 4
        # Spatial branch takes (B, 3, 224, 224) RGB crop
        x = torch.randn(B, 3, 224, 224)
        branch = SpatialBranch(embedding_dim=256)
        out = branch(x)
        self.assertEqual(out.shape, (B, 256))

    def test_full_model_inference_shapes(self):
        """
        Verify that the joint dual-branch CNN-BiLSTM processes sequence streams and returns correct shapes.
        """
        B = 2  # batch size
        T = 30 # sequence length
        spatial_in = torch.randn(B, T, 3, 224, 224)
        freq_in = torch.randn(B, T, 1, 88, 88)
        
        model = ChronosForensicsModel(freq_dim=128, spatial_dim=256, lstm_hidden=256)
        clip_logit, frame_logits = model(spatial_in, freq_in)
        
        # Expected outputs
        self.assertEqual(clip_logit.shape, (B, 1))
        self.assertEqual(frame_logits.shape, (B, T, 1))


class TestPipelinePreprocessing(unittest.TestCase):
    def setUp(self):
        self.pipeline = VideoInferencePipeline()

    def test_block_dct_calculation(self):
        """
        Ensure block-wise 2D DCT yields a log-amplitude grid of size 88x88 normalized to [0, 1].
        """
        # Create a mock face crop image (224x224x3 RGB)
        mock_face = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        
        dct_map = self.pipeline.extract_block_dct(mock_face)
        
        self.assertEqual(dct_map.shape, (88, 88))
        self.assertTrue(np.all(dct_map >= 0.0) and np.all(dct_map <= 1.0))


class TestForensicReporter(unittest.TestCase):
    def setUp(self):
        self.reporter = ForensicReporter(threshold=0.5, min_segment_duration_sec=0.3)

    def test_prediction_smoothing(self):
        """
        Ensure rolling average filters out high-frequency noise spikes.
        """
        # Frame probs with a single noisy peak
        probs = [0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1]
        smoothed = self.reporter.smooth_predictions(probs, window_size=3)
        
        self.assertEqual(len(smoothed), len(probs))
        # The peak at index 2 (0.9) should be smoothed down
        self.assertLess(smoothed[2], 0.7)
        self.assertGreater(smoothed[2], 0.2)

    def test_flagged_segments_localization(self):
        """
        Test that contiguous frames above threshold are grouped into localized timestamps.
        """
        fps = 10
        # 40 frames total (4 seconds)
        # We inject a fake segment from frame 10 to 25 (1.5 seconds)
        smoothed = [0.1] * 10 + [0.85] * 16 + [0.15] * 14
        
        # Build dummy frame objects
        frames_data = [{"frame_idx": i, "timestamp": i / fps, "prob": smoothed[i]} for i in range(40)]
        
        segments = self.reporter.localize_manipulated_segments(frames_data, smoothed, fps)
        
        self.assertEqual(len(segments), 1)
        seg = segments[0]
        self.assertEqual(seg["start_frame"], 10)
        self.assertEqual(seg["end_frame"], 25)
        self.assertAlmostEqual(seg["start_time"], 1.0)
        self.assertAlmostEqual(seg["end_time"], 2.5)
        self.assertAlmostEqual(seg["duration"], 1.6)
        self.assertEqual(seg["risk_level"], "CRITICAL")

    def test_reel_overlay_ai_altered_and_authentic(self):
        """
        Verify Reel Overlay service computes AI percentage, timeline zones, and authentic status.
        """
        fake_report = {
            "metadata": {
                "file_name": "reel_fake.mp4",
                "sha256": "deadbeef12345678",
                "duration": 10.0,
                "duration_fmt": "00:10.00",
                "integrity_index": 0.12,
                "global_verdict": "FAKE",
                "global_confidence": 0.88,
                "analysis_date": "2026-12-09 20:25:00",
            },
            "flagged_segments": [
                {"start_time": 3.0, "end_time": 7.0, "start_time_fmt": "00:03.00", "end_time_fmt": "00:07.00", "duration": 4.0, "avg_confidence": 0.91}
            ],
        }
        reel_fake = build_reel_overlay_summary(fake_report)
        self.assertEqual(reel_fake["status"], "AI_ALTERED")
        self.assertFalse(reel_fake["is_authentic"])
        self.assertAlmostEqual(reel_fake["ai_duration_percent"], 40.0)
        self.assertEqual(len(reel_fake["timeline_zones"]), 3)

        real_report = {
            "metadata": {
                "file_name": "reel_real.mp4",
                "sha256": "cafebabe87654321",
                "duration": 8.0,
                "duration_fmt": "00:08.00",
                "integrity_index": 0.96,
                "global_verdict": "REAL",
                "global_confidence": 0.04,
                "analysis_date": "2026-12-09 20:25:00",
            },
            "flagged_segments": [],
        }
        reel_real = build_reel_overlay_summary(real_report)
        self.assertEqual(reel_real["status"], "AUTHENTIC")
        self.assertTrue(reel_real["is_authentic"])
        self.assertEqual(reel_real["ai_duration_percent"], 0.0)
        self.assertEqual(reel_real["altered_region"], "None (Authentic)")

    def test_reel_overlay_scene_ai_detector_region(self):
        """
        Verify scene_ai_detector mode labels altered_region as full-frame CGI/synthetic.
        """
        scene_fake_report = {
            "metadata": {
                "file_name": "cgi_bunny.mp4",
                "sha256": "abcd1234",
                "duration": 10.0,
                "duration_fmt": "00:10.00",
                "face_detection_rate": 0.25,
                "detection_mode": "scene_ai_detector",
                "integrity_index": 0.01,
                "global_verdict": "FAKE",
                "global_confidence": 0.99,
                "analysis_date": "2026-12-09 22:05:00",
            },
            "flagged_segments": [
                {"start_time": 0.0, "end_time": 10.0, "start_time_fmt": "00:00.00", "end_time_fmt": "00:10.00", "duration": 10.0, "avg_confidence": 0.99}
            ],
        }
        overlay = build_reel_overlay_summary(scene_fake_report)
        self.assertEqual(overlay["status"], "AI_ALTERED")
        self.assertEqual(overlay["altered_region"], "Full-Frame Synthetic / CGI Scene")
        self.assertIn("synthetic scene content", overlay["plain_summary"].lower())

    def test_pipeline_scene_routing_when_no_consistent_human_face(self):
        """
        Verify low face_detection_rate routes to scene_ai_detector without inflating face_detection_rate.
        """
        import os
        import tempfile
        import cv2
        from unittest.mock import patch
        from app.backend.pipeline import VideoInferencePipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "synthetic_no_face.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(vid_path, fourcc, 10.0, (320, 240))
            for _ in range(20):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.circle(frame, (160, 120), 40, (200, 180, 100), -1)
                out.write(frame)
            out.release()

            pipeline = VideoInferencePipeline()
            with patch.object(pipeline, "_score_scene_ai_onnx", return_value=np.full(20, 0.96, dtype=np.float32)):
                res = pipeline.process_video(vid_path, sequence_length=10, simulate_fake=False)

            self.assertEqual(res["detection_mode"], "scene_ai_detector")
            self.assertEqual(res["face_detection_rate"], 0.0)
            self.assertEqual(res["verdict"], "FAKE")
            self.assertGreater(res["clip_prob"], 0.9)


if __name__ == "__main__":
    unittest.main()
