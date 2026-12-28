"""Model definitions for BME1322 Assignment 5: SmallMLP, SmallCNN, and SmallViT.

All architectures are initialized from scratch without any pretrained weights.
"""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMLP(nn.Module):
    """No spatial prior: Flatten(2352) -> hidden -> BN -> ReLU -> hidden -> BN -> ReLU -> C."""

    def __init__(self, num_classes: int = 7, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    """Three-stage CNN (28 -> 14 -> 7) with GAP head and 7x7 final feature map."""

    def __init__(self, num_classes: int = 7, widths: Tuple[int, int, int] = (48, 96, 192)):
        super().__init__()
        w1, w2, w3 = widths

        def blk(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.stem = blk(3, w1)
        self.stage1 = nn.Sequential(blk(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(blk(w1, w2), blk(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(blk(w2, w3), blk(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class ViTBlock(nn.Module):
    """Pre-LN Transformer encoder block using MultiheadAttention."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self, x: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        # Keep average_attn_weights=False to match baselines.py exact path;
        # rollout averages over heads cleanly.
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w


class SmallViT(nn.Module):
    """Patch 4x4 -> 7x7 = 49 tokens (+1 CLS); 4 layers, 4 heads, dim=128."""

    def __init__(
        self,
        num_classes: int = 7,
        img_size: int = 28,
        patch: int = 4,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        freeze_pos_embed: bool = False,
    ):
        super().__init__()
        self.grid = img_size // patch
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([ViTBlock(dim, heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

        if freeze_pos_embed:
            nn.init.zeros_(self.pos_embed)
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1) + self.pos_embed
        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            t, w = blk(t, need_weights=return_attention)
            if return_attention and w is not None:
                attns.append(w)  # (B, heads, 50, 50)
        logits = self.head(self.norm(t)[:, 0])
        return (logits, attns) if return_attention else logits


def build_model(model_name: str, **kwargs) -> nn.Module:
    """Instantiate a model by name and architecture kwargs."""
    key = model_name.lower()
    if key == "mlp":
        return SmallMLP(**kwargs)
    if key == "cnn":
        return SmallCNN(**kwargs)
    if key == "vit":
        return SmallViT(**kwargs)
    raise ValueError(f"Unknown model_name: {model_name!r}")


def count_params(model: nn.Module) -> int:
    """Count total parameters in a model."""
    return sum(p.numel() for p in model.parameters())
