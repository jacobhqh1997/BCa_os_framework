import math

import torch
import torch.nn as nn

try:
    from .model_utils import NystromTransformerLayer, PPEG
except ImportError:
    from model_utils import NystromTransformerLayer, PPEG

__all__ = ["TransMIL"]


class TransMIL(nn.Module):
    """Transformer-based Multiple Instance Learning (TransMIL) network."""

    def __init__(
        self,
        num_classes: int = 1,
        input_dim: int = 1024,
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if embed_dim <= 0 or embed_dim % 8 != 0:
            raise ValueError(f"embed_dim must be a positive multiple of 8, got {embed_dim}")

        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self._fc1 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.layer1 = NystromTransformerLayer(dim=embed_dim)
        self.pos_layer = PPEG(dim=embed_dim)
        self.layer2 = NystromTransformerLayer(dim=embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self._fc2 = nn.Linear(embed_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        elif x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}")

        if x.shape[1] == 0:
            raise ValueError("Input bag must contain at least one instance.")

        h = self._fc1(x)

        # Pad instance sequence to a square grid for 2D PPEG.
        seq_len = h.shape[1]
        grid_size = math.ceil(math.sqrt(seq_len))
        pad_len = grid_size * grid_size - seq_len
        if pad_len > 0:
            h = torch.cat([h, h[:, :pad_len, :]], dim=1)

        batch_size = h.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1).to(device=h.device, dtype=h.dtype)
        h = torch.cat((cls_tokens, h), dim=1)

        h = self.layer1(h)
        h = self.pos_layer(h, grid_size, grid_size)
        h = self.layer2(h)

        h = self.norm(h)[:, 0]
        return self._fc2(h)
