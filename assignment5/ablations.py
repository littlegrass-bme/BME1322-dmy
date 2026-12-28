"""Required ablations for BME1322 Assignment 5 (§4.2 wide MLP + §4.8 three ablations).

1. MLP-wide (hidden=512, ~1.47M params, seed 0)
2. Data scaling curve (nested subsets: 10%, 25%, 50%, 100%; seed 0; MLP/CNN/ViT)
3. ViT pos_embed zeroed & frozen (seed 0)
4. CNN input mask probe: border_only (outer 4px) and center_only (inner 20x20) (seed 0)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train import run_training


def _load_or_train(run_dir: Path, **kwargs) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.json"
    ckpt_path = run_dir / "best.pt"
    if metrics_path.is_file() and ckpt_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[SKIP] reusing finished run {run_dir.name} (macro_f1={data['macro_f1']:.4f})", flush=True)
        return data
    return run_training(run_dir=run_dir, **kwargs)


def run_all_ablations(
    runs_root: str | Path = BASE_DIR / "runs",
    data_path: Optional[str] = None,
    num_workers: int = 4,
    epochs: int = 40,
) -> dict[str, Any]:
    runs_root = Path(runs_root)
    results: dict[str, Any] = {}

    # 0. MLP-wide (hidden=512, seed 0)
    results["mlp_wide"] = _load_or_train(
        runs_root / "mlp_wide_s0",
        model_name="mlp",
        hidden=512,
        seed=0,
        epochs=epochs,
        num_workers=num_workers,
        data_path=data_path,
    )

    # 1. Data scaling curve (nested subsets 10%, 25%, 50%, 100%; seed 0)
    data_curve: dict[str, dict[str, Any]] = {"mlp": {}, "cnn": {}, "vit": {}}
    for model_name in ("mlp", "cnn", "vit"):
        for frac in (0.10, 0.25, 0.50):
            tag = f"{int(round(frac * 100))}pct"
            data_curve[model_name][tag] = _load_or_train(
                runs_root / f"ablate_data_{model_name}_{tag}_s0",
                model_name=model_name,
                seed=0,
                epochs=epochs,
                subset_frac=frac,
                subset_seed=0,
                num_workers=num_workers,
                data_path=data_path,
            )
        # 100% reuses main seed-0 run.
        full_dir = runs_root / f"{model_name}_s0"
        data_curve[model_name]["100pct"] = _load_or_train(
            full_dir,
            model_name=model_name,
            seed=0,
            epochs=epochs,
            subset_frac=1.0,
            num_workers=num_workers,
            data_path=data_path,
        )
    results["data_curve"] = data_curve

    # 2. ViT pos_embed zeroed & frozen (seed 0)
    results["vit_no_pos_embed"] = _load_or_train(
        runs_root / "ablate_vit_nopos_s0",
        model_name="vit",
        seed=0,
        epochs=epochs,
        freeze_pos_embed=True,
        num_workers=num_workers,
        data_path=data_path,
    )

    # 3. CNN input mask probes (border_only & center_only, seed 0)
    results["mask_probe"] = {
        "full": _load_or_train(
            runs_root / "cnn_s0",
            model_name="cnn",
            seed=0,
            epochs=epochs,
            num_workers=num_workers,
            data_path=data_path,
        ),
        "center_only": _load_or_train(
            runs_root / "ablate_cnn_center_only_s0",
            model_name="cnn",
            seed=0,
            epochs=epochs,
            mask_mode="center_only",
            num_workers=num_workers,
            data_path=data_path,
        ),
        "border_only": _load_or_train(
            runs_root / "ablate_cnn_border_only_s0",
            model_name="cnn",
            seed=0,
            epochs=epochs,
            mask_mode="border_only",
            num_workers=num_workers,
            data_path=data_path,
        ),
    }
    return results


if __name__ == "__main__":
    res = run_all_ablations()
    out_path = BASE_DIR / "runs" / "ablations_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved ablation summary to {out_path}")
