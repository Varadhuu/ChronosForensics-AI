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


if __name__ == "__main__":
    unittest.main()
