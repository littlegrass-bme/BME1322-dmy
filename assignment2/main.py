"""Command-line entry point for the frozen Assignment 2 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

if __package__:
    from .experiments import run_all_stages, run_stage
else:
    from experiments import run_all_stages, run_stage


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the six frozen MNIST configurations. The default validation "
            "stage does not load the official test split."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("validation", "final-test", "all"),
        default="validation",
        help="validation by default; final-test explicitly opens the official test set",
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
    if args.stage == "all":
        summaries = run_all_stages(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
    else:
        summaries = [
            run_stage(
                args.stage,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
        ]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
