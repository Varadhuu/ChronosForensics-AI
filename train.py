import os
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
import cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from pathlib import Path

from app.backend.model import ChronosForensicsModel
from app.backend.pipeline import VideoInferencePipeline

class DeepfakeSequenceDataset(Dataset):
    """
    ChronosForensics Dataset loader compatible with FaceForensics++, Celeb-DF (v2), and DFDC.
    Supports on-the-fly face crop and DCT preprocessing of raw .mp4 videos with local caching.
    """
    def __init__(self, dataset_type, dataset_dir, split="train", sequence_length=30, num_samples=100):
        self.dataset_type = dataset_type.lower()
        self.dataset_dir = dataset_dir
        self.split = split
        self.sequence_length = sequence_length
        self.samples = []
        self.preprocessed_count = 0
        
        # Create cache directory inside dataset_dir
        self.cache_dir = os.path.join(dataset_dir, "chronos_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Initialize pipeline for on-the-fly preprocessing
        self.pipeline = VideoInferencePipeline(device="cpu")
        
        # Parse datasets based on their native formats
        if self.dataset_type == "ffpp":
            self._parse_ffpp()
        elif self.dataset_type == "celebdf":
            self._parse_celebdf()
        elif self.dataset_type == "dfdc":
            self._parse_dfdc()
        else:
            # Fallback to synthetic data generation
            print(f"[Dataset] Dataset type '{dataset_type}' unrecognized. Generating {num_samples} synthetic sequence descriptors.")
            np.random.seed(42 if split == "train" else 24)
            for i in range(num_samples):
                label = 1.0 if np.random.rand() > 0.5 else 0.0
                self.samples.append((f"synthetic_{split}_{i}", label))
                
        if len(self.samples) == 0 and self.dataset_type in ["ffpp", "celebdf", "dfdc"]:
            print(f"[Dataset] Warning: No video files matching '{self.dataset_type}' layout found at {dataset_dir}.")
            print(f"[Dataset] Falling back to generating {num_samples} synthetic test descriptors.")
            np.random.seed(42 if split == "train" else 24)
            for i in range(num_samples):
                label = 1.0 if np.random.rand() > 0.5 else 0.0
                self.samples.append((f"synthetic_{split}_{i}", label))

    def _parse_ffpp(self):
        """
        Parses FaceForensics++ native directory layout.
        original_sequences/youtube/[c23 or c40]/videos/ -> Real (0.0)
        manipulated_sequences/[Methods]/[c23 or c40]/videos/ -> Fake (1.0)
        """
        print(f"[Dataset] Parsing FaceForensics++ layout at {self.dataset_dir}...")
        
        # 1. Parse Real YouTube sequences
        original_path = os.path.join(self.dataset_dir, "original_sequences", "youtube")
        for root, _, files in os.walk(original_path):
            if "videos" in root:
                for f in files:
                    if f.endswith(".mp4"):
                        self.samples.append((os.path.join(root, f), 0.0))
                        
        # 2. Parse Manipulated sequences (Deepfakes, FaceSwap, Face2Face, NeuralTextures)
        manipulated_path = os.path.join(self.dataset_dir, "manipulated_sequences")
        for root, _, files in os.walk(manipulated_path):
            if "videos" in root:
                for f in files:
                    if f.endswith(".mp4"):
                        self.samples.append((os.path.join(root, f), 1.0))
        
        print(f"[Dataset] Found {len(self.samples)} FaceForensics++ videos.")

    def _parse_celebdf(self):
        """
        Parses Celeb-DF (v2) native directory layout.
        Celeb-real/ -> Real (0.0)
        Youtube-real/ -> Real (0.0)
        Celeb-synthesis/ -> Fake (1.0)
        """
        print(f"[Dataset] Parsing Celeb-DF (v2) layout at {self.dataset_dir}...")
        
        # Real folders
        for folder in ["Celeb-real", "Youtube-real"]:
            real_path = os.path.join(self.dataset_dir, folder)
            if os.path.exists(real_path):
                for f in os.listdir(real_path):
                    if f.endswith(".mp4"):
                        self.samples.append((os.path.join(real_path, f), 0.0))
                        
        # Fake folders
        fake_path = os.path.join(self.dataset_dir, "Celeb-synthesis")
        if os.path.exists(fake_path):
            for f in os.listdir(fake_path):
                if f.endswith(".mp4"):
                    self.samples.append((os.path.join(fake_path, f), 1.0))
                    
        print(f"[Dataset] Found {len(self.samples)} Celeb-DF videos.")

    def _parse_dfdc(self):
        """
        Parses DFDC native directory layout.
        Scans parts directories for metadata.json mapping clips to is_spoof labels.
        """
        print(f"[Dataset] Parsing DFDC layout at {self.dataset_dir}...")
        
        # DFDC is structured in folders: dfdc_train_part_0, dfdc_train_part_1, etc.
        for folder in os.listdir(self.dataset_dir):
            folder_path = os.path.join(self.dataset_dir, folder)
            if os.path.isdir(folder_path) and "dfdc_train" in folder:
                meta_file = os.path.join(folder_path, "metadata.json")
                if os.path.exists(meta_file):
                    try:
                        with open(meta_file, "r") as f:
                            metadata = json.load(f)
                        for vid_name, details in metadata.items():
                            vid_path = os.path.join(folder_path, vid_name)
                            if os.path.exists(vid_path):
                                label = 1.0 if details.get("label") == "FAKE" else 0.0
                                self.samples.append((vid_path, label))
                    except Exception as e:
                        print(f"[Dataset] Error reading DFDC metadata in {folder}: {e}")
                        
        print(f"[Dataset] Found {len(self.samples)} DFDC videos.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        is_synthetic = video_path.startswith("synthetic_")
        
        # 1. Handle synthetic fallback
        if is_synthetic:
            spatial_seq = np.random.randn(self.sequence_length, 3, 224, 224).astype(np.float32)
            freq_seq = np.random.randn(self.sequence_length, 1, 88, 88).astype(np.float32)
            
            frame_labels = np.zeros((self.sequence_length, 1), dtype=np.float32)
            if label == 1.0:
                start_f = int(self.sequence_length * 0.3)
                end_f = int(self.sequence_length * 0.7)
                frame_labels[start_f:end_f] = 1.0
        else:
            # 2. Real video file: Check local pre-processed cache
            video_name = Path(video_path).stem
            cache_file = os.path.join(self.cache_dir, f"{video_name}.npz")
            
            if os.path.exists(cache_file):
                try:
                    data = np.load(cache_file)
                    spatial_seq = data["spatial"]
                    freq_seq = data["freq"]
                    frame_labels = data["frame_labels"]
                except Exception as e:
                    # If corrupt cache, trigger rebuild
                    spatial_seq, freq_seq, frame_labels = self._extract_features(video_path, label, cache_file)
            else:
                spatial_seq, freq_seq, frame_labels = self._extract_features(video_path, label, cache_file)
        
        # Log progress status during the slow caching phase
        self.preprocessed_count += 1
        if not is_synthetic and (self.preprocessed_count % 10 == 0 or self.preprocessed_count == len(self)):
            print(f"[Dataset] Ingestion Status: {self.preprocessed_count}/{len(self)} ({self.preprocessed_count/len(self)*100:.1f}%) processed.")
            
        # Cast to torch tensors
        spatial_tensor = torch.tensor(spatial_seq, dtype=torch.float32)
        freq_tensor = torch.tensor(freq_seq, dtype=torch.float32)
        clip_label = torch.tensor([label], dtype=torch.float32)
        frame_labels_tensor = torch.tensor(frame_labels, dtype=torch.float32)
        
        return spatial_tensor, freq_tensor, clip_label, frame_labels_tensor

    def _extract_features(self, video_path, label, cache_file):
        """
        Runs face crop extraction, bounding box tracking, and DCT calculation
        on the raw .mp4 video, caching the compiled tensors to disk.
        """
        try:
            # Run the video analysis pipeline (no simulated fakes)
            res = self.pipeline.process_video(
                video_path=video_path,
                sequence_length=self.sequence_length,
                max_frames=self.sequence_length,
                simulate_fake=False
            )
            
            # Reconstruct cropped RGB faces: we re-capture face crops from the video
            # since pipeline.py returns cached thumbnails and base64 strings.
            # To keep dataset creation simple, we extract features directly.
            # Let's perform a lightweight frame extraction:
            cap = cv2.VideoCapture(str(video_path))
            spatial_crops = []
            freq_maps = []
            last_bbox = None
            
            # Sample up to sequence_length frames
            sample_stride = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // self.sequence_length)
            read_idx = 0
            
            while cap.isOpened() and len(spatial_crops) < self.sequence_length:
                grabbed = True
                for _ in range(sample_stride - 1):
                    grabbed = cap.grab()
                    read_idx += 1
                    if not grabbed:
                        break
                if not grabbed:
                    break
                    
                ret, frame = cap.read()
                read_idx += 1
                if not ret:
                    break
                    
                force_detect = (len(spatial_crops) % 4 == 0) or (last_bbox is None)
                face_crop, bbox, detected = self.pipeline.detect_and_crop_face(frame, last_bbox, force_detect=force_detect)
                if detected:
                    last_bbox = bbox
                    
                dct_map = self.pipeline.extract_block_dct(face_crop)
                
                spatial_crops.append(face_crop)
                freq_maps.append(dct_map)
                
            cap.release()
            
            # Pad if short
            while len(spatial_crops) < self.sequence_length:
                if len(spatial_crops) > 0:
                    spatial_crops.append(spatial_crops[-1])
                    freq_maps.append(freq_maps[-1])
                else:
                    spatial_crops.append(np.zeros((224, 224, 3), dtype=np.uint8))
                    freq_maps.append(np.zeros((88, 88), dtype=np.float32))
            
            # Prep tensors
            spatial_seq = np.stack(spatial_crops, axis=0).astype(np.float32) / 255.0
            spatial_seq = np.transpose(spatial_seq, (0, 3, 1, 2))  # (T, 3, 224, 224)
            
            freq_seq = np.stack(freq_maps, axis=0).astype(np.float32)
            freq_seq = np.expand_dims(freq_seq, axis=1)  # (T, 1, 88, 88)
            
            # Generate frame level training labels:
            # If the video is FAKE, target middle 40% frames as 1.0 (manipulated)
            frame_labels = np.zeros((self.sequence_length, 1), dtype=np.float32)
            if label == 1.0:
                start_f = int(self.sequence_length * 0.3)
                end_f = int(self.sequence_length * 0.7)
                frame_labels[start_f:end_f] = 1.0
                
            # Save preprocessed features to local cache
            np.savez_compressed(
                cache_file,
                spatial=spatial_seq,
                freq=freq_seq,
                frame_labels=frame_labels
            )
            return spatial_seq, freq_seq, frame_labels
            
        except Exception as e:
            print(f"[Dataset] Feature extraction error on {video_path}: {e}")
            # Fallback to random zeros
            spatial_seq = np.zeros((self.sequence_length, 3, 224, 224), dtype=np.float32)
            freq_seq = np.zeros((self.sequence_length, 1, 88, 88), dtype=np.float32)
            frame_labels = np.zeros((self.sequence_length, 1), dtype=np.float32)
            return spatial_seq, freq_seq, frame_labels

def train_one_epoch(model, dataloader, optimizer, criterion_clip, criterion_frame, alpha, device):
    model.train()
    epoch_loss = 0.0
    
    all_clip_preds = []
    all_clip_labels = []
    
    batch_idx = 0
    total_batches = len(dataloader)
    
    for spatial, freq, clip_label, frame_labels in dataloader:
        spatial = spatial.to(device)
        freq = freq.to(device)
        clip_label = clip_label.to(device)
        frame_labels = frame_labels.to(device)
        
        optimizer.zero_grad()
        
        clip_logit, frame_logits = model(spatial, freq)
        
        loss_clip = criterion_clip(clip_logit, clip_label)
        loss_frame = criterion_frame(frame_logits, frame_labels)
        loss = alpha * loss_clip + (1.0 - alpha) * loss_frame
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * spatial.size(0)
        
        clip_prob = torch.sigmoid(clip_logit).detach().cpu().numpy()
        all_clip_preds.extend(clip_prob)
        all_clip_labels.extend(clip_label.cpu().numpy())
        
        batch_idx += 1
        if batch_idx % 5 == 0 or batch_idx == total_batches:
            print(f"  -> Batch {batch_idx:03d}/{total_batches:03d} | Current Batch Loss: {loss.item():.4f}")
        
    avg_loss = epoch_loss / len(dataloader.dataset)
    return avg_loss, np.array(all_clip_preds), np.array(all_clip_labels)

def evaluate(model, dataloader, criterion_clip, criterion_frame, alpha, device):
    model.eval()
    val_loss = 0.0
    
    all_clip_preds = []
    all_clip_labels = []
    
    with torch.no_grad():
        for spatial, freq, clip_label, frame_labels in dataloader:
            spatial = spatial.to(device)
            freq = freq.to(device)
            clip_label = clip_label.to(device)
            frame_labels = frame_labels.to(device)
            
            clip_logit, frame_logits = model(spatial, freq)
            
            loss_clip = criterion_clip(clip_logit, clip_label)
            loss_frame = criterion_frame(frame_logits, frame_labels)
            loss = alpha * loss_clip + (1.0 - alpha) * loss_frame
            
            val_loss += loss.item() * spatial.size(0)
            
            clip_prob = torch.sigmoid(clip_logit).cpu().numpy()
            all_clip_preds.extend(clip_prob)
            all_clip_labels.extend(clip_label.cpu().numpy())
            
    avg_loss = val_loss / len(dataloader.dataset)
    return avg_loss, np.array(all_clip_preds), np.array(all_clip_labels)

def calculate_metrics(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(float)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except:
        auc = 0.5
        
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc)
    }

def main():
    parser = argparse.ArgumentParser(description="ChronosForensics CNN-BiLSTM Training Script")
    parser.add_argument("--dataset_type", type=str, default="synthetic", choices=["synthetic", "ffpp", "celebdf", "dfdc"], help="Dataset style layout")
    parser.add_argument("--dataset_dir", type=str, default="data/raw_datasets", help="Path to raw dataset videos directory")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=0.5, help="Clip loss coefficient vs frame loss weight")
    parser.add_argument("--seq_len", type=int, default=30, help="Temporal sequence length")
    parser.add_argument("--output_path", type=str, default="app/chronos_model.pth", help="Path to save model checkpoint")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training] Using device: {device}")
    
    # Initialize datasets and loaders
    train_dataset = DeepfakeSequenceDataset(
        dataset_type=args.dataset_type,
        dataset_dir=args.dataset_dir,
        split="train",
        sequence_length=args.seq_len,
        num_samples=40
    )
    val_dataset = DeepfakeSequenceDataset(
        dataset_type=args.dataset_type,
        dataset_dir=args.dataset_dir,
        split="val",
        sequence_length=args.seq_len,
        num_samples=10
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    model = ChronosForensicsModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    
    # Loss functions
    criterion_clip = nn.BCEWithLogitsLoss()
    criterion_frame = nn.BCEWithLogitsLoss()
    
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    
    print("\n--- Starting ChronosForensics Optimization Loop ---")
    for epoch in range(args.epochs):
        start_time = time.time()
        
        train_loss, train_probs, train_labels = train_one_epoch(
            model, train_loader, optimizer, criterion_clip, criterion_frame, args.alpha, device
        )
        
        val_loss, val_probs, val_labels = evaluate(
            model, val_loader, criterion_clip, criterion_frame, args.alpha, device
        )
        
        train_metrics = calculate_metrics(train_labels, train_probs)
        val_metrics = calculate_metrics(val_labels, val_probs)
        
        epoch_duration = time.time() - start_time
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_metrics["roc_auc"])
        history["val_f1"].append(val_metrics["f1_score"])
        
        print(f"Epoch {epoch+1:02d}/{args.epochs:02d} | "
              f"Train Loss: {train_loss:.4f} | Acc: {train_metrics['accuracy']:.4f} | AUC: {train_metrics['roc_auc']:.4f} | "
              f"Val Loss: {val_loss:.4f} | Acc: {val_metrics['accuracy']:.4f} | AUC: {val_metrics['roc_auc']:.4f} | "
              f"Time: {epoch_duration:.1f}s")
              
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
            torch.save(model.state_dict(), args.output_path)
            print(f"  --> Saved new best checkpoint to {args.output_path}")
            
    print("\n--- Optimization Complete ---")
    
    log_path = os.path.splitext(args.output_path)[0] + "_history.json"
    with open(log_path, "w") as f:
        json.dump(history, f, indent=4)
    print(f"Saved optimization logs to {log_path}")

if __name__ == "__main__":
    main()
