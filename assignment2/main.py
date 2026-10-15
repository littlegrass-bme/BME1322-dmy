"""Course entry point for the integrated final model and legacy comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Sequence

if __package__:
    from . import data_pipeline
    from . import final_evaluation
    from .experiments import run_all_stages, run_stage
    from .bayes_net import BayesNetClassifier
    from .evaluation import compute_classification_metrics
else:
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    import data_pipeline
    import final_evaluation
    from experiments import run_all_stages, run_stage
    from bayes_net import BayesNetClassifier
    from evaluation import compute_classification_metrics


def run_integrated_validation(data_dir: str | Path | None = None) -> dict:
    """Fit the final BN on the fixed train-only fit split and score validation.

    ``load_validation_data`` reads official training files only. This default
    course path never opens the official test split.
    """

    split = data_pipeline.load_validation_data(data_dir)
    model = BayesNetClassifier(alpha=1.0)
    fit_started = perf_counter()
    model.fit(split.X_fit, split.y_fit)
    fit_seconds = perf_counter() - fit_started
    predict_started = perf_counter()
    prediction = model.predict(split.X_validation)
    predict_seconds = perf_counter() - predict_started
    metrics = compute_classification_metrics(split.y_validation, prediction)
    return {
        "mode": "integrated-final-model",
        "model": model.metadata,
        "split": split.metadata,
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        "metrics": {
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
            "per_class": {
                name: values.tolist()
                for name, values in metrics["per_class"].items()
            },
        },
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Run train-only validation by default. Use --stage final-test "
                     "to explicitly evaluate the fixed 12-feature BN and pixel NB "
                     "on the official test split; use --legacy-six for historical models.")
    )
    parser.add_argument(
        "--legacy-six",
        action="store_true",
        help="run the old six-configuration experiment suite explicitly",
    )
    parser.add_argument(
        "--stage",
        choices=("validation", "final-test", "all"),
        default=None,
        help="run train-only validation or explicitly select the final official test evaluation",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="optional MNIST directory; relative paths resolve from the project root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="optional run output directory; defaults to assignment2/runs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.legacy_six:
        stage = args.stage or "validation"
        if stage == "all":
            summaries = run_all_stages(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
        else:
            summaries = [
                run_stage(
                    stage,
                    data_dir=args.data_dir,
                    output_dir=args.output_dir,
                )
            ]
    else:
        stage = args.stage or "validation"
        if stage == "final-test":
            summary = final_evaluation.run_final_evaluation(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if stage == "all":
            raise SystemExit("--stage all is available only with explicit --legacy-six")
        summaries = [run_integrated_validation(data_dir=args.data_dir)]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
