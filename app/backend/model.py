import torch
import torch.nn as nn
import torch.nn.functional as F

class FrequencyBranch(nn.Module):
    """
    CNN branch for processing block-wise DCT log-amplitude features.
    Input size: (batch_size, 1, 88, 88)
    Output size: (batch_size, 128)
    """
    def __init__(self, embedding_dim=128):
        super(FrequencyBranch, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, embedding_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # x: (B, 1, 88, 88)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # (B, 32, 44, 44)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # (B, 64, 22, 22)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # (B, 128, 11, 11)
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # (B, 256, 5, 5)
        
        x = self.avg_pool(x)  # (B, 256, 1, 1)
        x = torch.flatten(x, 1)  # (B, 256)
        x = self.dropout(self.fc(x))  # (B, embedding_dim)
        return x

class SpatialBranch(nn.Module):
    """
    CNN branch for processing macro-structural spatial features from RGB face crops.
    Input size: (batch_size, 3, 224, 224)
    Output size: (batch_size, 256)
    """
    def __init__(self, embedding_dim=256):
        super(SpatialBranch, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)  # 112x112
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1) # 56x56
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1) # 28x28
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1) # 14x14
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1) # 7x7
        self.bn5 = nn.BatchNorm2d(512)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embedding_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # x: (B, 3, 224, 224)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        
        x = self.avg_pool(x)  # (B, 512, 1, 1)
        x = torch.flatten(x, 1)  # (B, 512)
        x = self.dropout(self.fc(x))  # (B, embedding_dim)
        return x

class ChronosForensicsModel(nn.Module):
    """
    ChronosForensics: Hybrid Dual-Branch CNN-BiLSTM Network for Video Deepfake Localization.
    Combines block-DCT frequency embeddings and RGB spatial embeddings through a BiLSTM
    to generate frame-level and clip-level forgery predictions.
    """
    def __init__(self, freq_dim=128, spatial_dim=256, lstm_hidden=256, lstm_layers=2):
        super(ChronosForensicsModel, self).__init__()
        self.freq_branch = FrequencyBranch(embedding_dim=freq_dim)
        self.spatial_branch = SpatialBranch(embedding_dim=spatial_dim)
        
        fused_dim = freq_dim + spatial_dim
        self.layer_norm = nn.LayerNorm(fused_dim)
        
        self.bilstm = nn.LSTM(
            input_size=fused_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Classification Heads
        # The BiLSTM output at each step is of size (lstm_hidden * 2) due to bidirectionality.
        lstm_out_dim = lstm_hidden * 2
        
        self.frame_classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)  # Sigmoid is applied during loss or evaluation
        )
        
        self.clip_classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
        
    def forward(self, spatial_seq, freq_seq):
        """
        Args:
            spatial_seq (tensor): (batch_size, seq_len, 3, 224, 224) - RGB face crop sequence.
            freq_seq (tensor): (batch_size, seq_len, 1, 88, 88) - Block-wise DCT log-maps.
            
        Returns:
            clip_logit (tensor): (batch_size, 1) - Overall video anomaly logit.
            frame_logits (tensor): (batch_size, seq_len, 1) - Frame-by-frame anomaly logits.
        """
        batch_size, seq_len, _, _, _ = spatial_seq.shape
        
        # Reshape to process all frames across the batch at once through the CNNs
        spatial_flat = spatial_seq.view(batch_size * seq_len, 3, 224, 224)
        freq_flat = freq_seq.view(batch_size * seq_len, 1, 88, 88)
        
        # Feature extraction
        spatial_feats = self.spatial_branch(spatial_flat)  # (B*T, spatial_dim)
        freq_feats = self.freq_branch(freq_flat)           # (B*T, freq_dim)
        
        # Feature fusion (Concatenation)
        fused_feats = torch.cat([spatial_feats, freq_feats], dim=-1)  # (B*T, spatial_dim + freq_dim)
        fused_feats = self.layer_norm(fused_feats)
        
        # Reshape back to sequence format for BiLSTM
        lstm_in = fused_feats.view(batch_size, seq_len, -1)  # (B, T, fused_dim)
        
        # Temporal modeling
        lstm_out, _ = self.bilstm(lstm_in)  # (B, T, lstm_hidden * 2)
        
        # Frame-level classification
        frame_logits = self.frame_classifier(lstm_out)  # (B, T, 1)
        
        # Clip-level classification (Temporal Average Pooling over sequence)
        pooled_out = torch.mean(lstm_out, dim=1)  # (B, lstm_hidden * 2)
        clip_logit = self.clip_classifier(pooled_out)  # (B, 1)
        
        return clip_logit, frame_logits

if __name__ == "__main__":
    # Test tensor flow
    B, T = 2, 30
    spatial_data = torch.randn(B, T, 3, 224, 224)
    freq_data = torch.randn(B, T, 1, 88, 88)
    
    model = ChronosForensicsModel()
    clip_out, frame_out = model(spatial_data, freq_data)
    print("Clip output shape:", clip_out.shape)   # Expected: (2, 1)
    print("Frame output shape:", frame_out.shape) # Expected: (2, 30, 1)
