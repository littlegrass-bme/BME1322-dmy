"""Data loading, normalization, augmentation, and masking utilities for DermaMNIST."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES_ZH = {
    "akiec": "光化性角化病",  # 含原位鳞癌（Bowen 病）；图表横轴保留简称避免拥挤
    "bcc": "基底细胞癌",
    "bkl": "良性角化病",
    "df": "皮肤纤维瘤",
    "mel": "黑色素瘤",
    "nv": "黑色素细胞痣",
    "vasc": "血管性病变",
}

# Per-channel statistics computed on the 7007 training images only (0-1 scale).
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)


def resolve_data_path(path: Optional[str | os.PathLike] = None) -> Path:
    """Locate dermamnist_28.npz from an explicit path or standard repo locations."""
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    here = Path(__file__).resolve().parent
    candidates.extend([
        Path("assignment5-data/dermamnist_28.npz"),
        Path("dermamnist_28.npz"),
        here / "assignment5-data" / "dermamnist_28.npz",
        here.parent / "assignment5-data" / "dermamnist_28.npz",
        here.parent / "BME1322-Assignment-5-2026F" / "assignment5-data" / "dermamnist_28.npz",
        here.parent.parent / "hw5" / "BME1322-Assignment-5-2026F" / "assignment5-data" / "dermamnist_28.npz",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find dermamnist_28.npz. Searched:\n  - {searched}")


def resolve_baseline_scores_path(path: Optional[str | os.PathLike] = None) -> Path:
    """Locate baseline_scores.json next to the starter data."""
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    here = Path(__file__).resolve().parent
    candidates.extend([
        Path("assignment5-data/baseline_scores.json"),
        here / "assignment5-data" / "baseline_scores.json",
        here.parent / "assignment5-data" / "baseline_scores.json",
        here.parent / "BME1322-Assignment-5-2026F" / "assignment5-data" / "baseline_scores.json",
        here.parent.parent / "hw5" / "BME1322-Assignment-5-2026F" / "assignment5-data" / "baseline_scores.json",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find baseline_scores.json. Searched:\n  - {searched}")


def load_arrays(path: Optional[str | os.PathLike] = None) -> dict[str, np.ndarray]:
    """Load the official fixed train/val/test split from dermamnist_28.npz."""
    npz_path = resolve_data_path(path)
    with np.load(npz_path) as d:
        out = {}
        for split in ("train", "val", "test"):
            out[f"{split}_x"] = d[f"{split}_images"].astype(np.uint8)
            out[f"{split}_y"] = d[f"{split}_labels"].ravel().astype(np.int64)
    return out


def apply_spatial_mask(tensor: torch.Tensor, mask_mode: Optional[str]) -> torch.Tensor:
    """Apply post-augmentation mask in normalized space (0.0 = training channel mean).

    Masking after augmentation avoids interpolating mask zeros into kept regions;
    however, training-time RandomResizedCrop can still stretch inner lesion pixels
    into the outer 4-pixel border (val/test splits do not apply cropping).
    """
    if mask_mode is None or mask_mode == "none":
        return tensor
    out = tensor.clone()
    if mask_mode == "border_only":
        # Keep outer 4px border, zero center 20x20.
        out[:, 4:24, 4:24] = 0.0
    elif mask_mode == "center_only":
        # Keep center 20x20, zero outer 4px border.
        out[:, :4, :] = 0.0
        out[:, 24:, :] = 0.0
        out[:, :, :4] = 0.0
        out[:, :, 24:] = 0.0
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode!r}")
    return out


class DermaDataset(Dataset):
    """DermaMNIST dataset matching the exact transform order of baselines.py."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        train: bool = False,
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        mask_mode: Optional[str] = None,
    ):
        self.images = images
        self.labels = labels
        self.mask_mode = mask_mode
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(tuple(mean), tuple(std)),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(tuple(mean), tuple(std)),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        x = self.tf(Image.fromarray(self.images[i]))
        if self.mask_mode is not None and self.mask_mode != "none":
            x = apply_spatial_mask(x, self.mask_mode)
        return x, int(self.labels[i])


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_nested_subset_indices(n_total: int, frac: float, seed: int = 0) -> np.ndarray:
    """Return nested subset indices so 10% ⊂ 25% ⊂ 50% ⊂ 100% for fixed seed."""
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"subset fraction must be in (0, 1], got {frac}")
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)
    k = max(1, int(round(n_total * frac)))
    return np.sort(perm[:k])


def build_loaders(
    arrays: dict[str, np.ndarray],
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    subset_indices: Optional[np.ndarray] = None,
    mask_mode: Optional[str] = None,
    pin_memory: bool = True,
    mean: Sequence[float] = MEAN,
    std: Sequence[float] = STD,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val, and test DataLoaders matching baselines.py defaults."""
    train_x = arrays["train_x"]
    train_y = arrays["train_y"]
    if subset_indices is not None:
        train_x = train_x[subset_indices]
        train_y = train_y[subset_indices]

    effective_pin = bool(pin_memory and torch.cuda.is_available())
    drop_last = len(train_y) >= batch_size

    tr_ds = DermaDataset(train_x, train_y, train=True, mean=mean, std=std, mask_mode=mask_mode)
    va_ds = DermaDataset(arrays["val_x"], arrays["val_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)
    te_ds = DermaDataset(arrays["test_x"], arrays["test_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=effective_pin,
        persistent_workers=(num_workers > 0),
    )
    # Val/test have no random augmentation, so num_workers=0 avoids extra Windows
    # process spawns while producing bit-for-bit identical tensors.
    va_loader = DataLoader(va_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0)
    return tr_loader, va_loader, te_loader
