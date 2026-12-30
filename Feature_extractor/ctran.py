from typing import Any, Optional, Type

import timm
import torch
import torch.nn as nn

try:
    from timm.layers import to_2tuple
except ImportError:
    from timm.models.layers.helpers import to_2tuple

__all__ = ["ConvStem", "ctranspath"]


class ConvStem(nn.Module):
    """Convolutional stem for the CTransPath Swin Transformer backbone."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Type[nn.Module]] = None,
        flatten: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if patch_size != 4:
            raise ValueError(f"ConvStem expects patch_size=4, got {patch_size}")
        if embed_dim % 8 != 0:
            raise ValueError(f"embed_dim must be divisible by 8, got {embed_dim}")

        img_size_tuple = to_2tuple(img_size)
        patch_size_tuple = to_2tuple(patch_size)
        self.img_size = img_size_tuple
        self.patch_size = patch_size_tuple
        self.grid_size = (
            img_size_tuple[0] // patch_size_tuple[0],
            img_size_tuple[1] // patch_size_tuple[1],
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        stem = []
        input_dim, output_dim = in_chans, embed_dim // 8
        for _ in range(2):
            stem.append(
                nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=2, padding=1, bias=False)
            )
            stem.append(nn.BatchNorm2d(output_dim))
            stem.append(nn.ReLU(inplace=True))
            input_dim = output_dim
            output_dim *= 2
        stem.append(nn.Conv2d(input_dim, embed_dim, kernel_size=1))
        self.proj = nn.Sequential(*stem)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        if H != self.img_size[0] or W != self.img_size[1]:
            raise ValueError(
                f"Input image size ({H}x{W}) does not match expected size "
                f"({self.img_size[0]}x{self.img_size[1]})."
            )
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


def ctranspath() -> nn.Module:
    """Create the CTransPath backbone."""
    return timm.create_model(
        "swin_tiny_patch4_window7_224",
        embed_layer=ConvStem,
        pretrained=False,
    )
