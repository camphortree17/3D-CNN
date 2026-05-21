# CDAEmbeddinger.py

from typing import Dict, Optional
import torch
import torch.nn as nn
from .config import CDAEmbeddingerConfig


class CDAEmbeddinger(nn.Module):
    """
    NPU-friendly Spatiotemporal Encoder
    """

    def __init__(self, config: CDAEmbeddingerConfig):
        super().__init__()

        self.config = config
        self.out_features = config.out_features

        padding = config.kernel_size // 2

        # ===============================
        # 1️⃣ Frame-wise Spatial Encoder
        # ===============================
        self.conv1 = nn.Conv2d(
            config.in_channels,
            config.num_filters,
            config.kernel_size,
            padding=padding,
        )
        self.bn1 = nn.BatchNorm2d(config.num_filters)

        self.conv2 = nn.Conv2d(
            config.num_filters,
            config.num_filters * 2,
            config.kernel_size,
            padding=padding,
        )
        self.bn2 = nn.BatchNorm2d(config.num_filters * 2)

        self.pool = nn.MaxPool2d(
            config.pool_size,
            config.pool_stride
        )

        self.activation = nn.ReLU(inplace=True)

        self.hidden_dim = config.num_filters * 2

        # ===============================
        # 2️⃣ Temporal Conv1D
        # ===============================
        self.temporal_conv = nn.Conv1d(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=3,
            padding=1,
        )

        # ===============================
        # 3️⃣ Projection
        # ===============================
        self.proj = nn.Linear(
            self.hidden_dim,
            self.out_features
        )

    # ---------------------------------
    def _encode_frame(self, x):
        x = self.pool(self.activation(self.bn1(self.conv1(x))))
        x = self.pool(self.activation(self.bn2(self.conv2(x))))
        x = x.mean(dim=[2, 3])  # GAP
        return x

    # ---------------------------------
    def forward(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        if images.dim() != 5:
            raise ValueError("输入必须为 [B,T,C,H,W]")

        B, T, C, H, W = images.shape
        device = images.device

        # ===============================
        # 1️⃣ 每帧编码
        # ===============================
        images = images.view(B * T, C, H, W)
        feats = self._encode_frame(images)  # [B*T, D]
        feats = feats.view(B, T, -1)        # [B,T,D]

        # ===============================
        # 2️⃣ 时间建模
        # ===============================
        x = feats.transpose(1, 2)           # [B,D,T]
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)               # [B,T,D]

        embeddings = self.proj(x)

        if mask is not None:
            if mask.dtype == torch.bool:
                attention_mask = (~mask).long()
            else:
                attention_mask = (1 - mask).long()
        else:
            attention_mask = torch.ones(
                B, T,
                dtype=torch.long,
                device=device
            )

        return {
            "embeddings": embeddings,
            "mask": attention_mask,
        }

    def get_output_shape(self):
        return self.out_features

    def get_output_dim(self):
        return self.out_features