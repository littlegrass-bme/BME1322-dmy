"""Python 3.6-compatible launcher for the modern UI package."""

import argparse
from pathlib import Path
import sys


def main(argv=None):
    if sys.version_info < (3, 11):
        print("现代手写数字界面需要 Python 3.11 或更高版本。", file=sys.stderr)
        return 2

    if not __package__:
        repository_root = Path(__file__).resolve().parents[2]
        root_text = str(repository_root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)

    parser = argparse.ArgumentParser(
        description="现代中文手写数字识别界面", add_help=False
    )
    parser._optionals.title = "可选参数"
    parser.add_argument(
        "-h", "--help", action="help", help="显示帮助信息并退出"
    )
    parser.add_argument(
        "--manual-dir",
        type=Path,
        default=None,
        help="真实数字样本保存目录（默认 assignment2/manual）",
    )
    args = parser.parse_args(argv)

    import tkinter as tk
    from assignment2.ui.app import ModernDigitDrawingApp

    root = tk.Tk()
    ModernDigitDrawingApp(root, manual_dir=args.manual_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
