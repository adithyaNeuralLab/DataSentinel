"""Command-line interface for DataSentinel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import SentinelConfig
from .sentinel import analyze


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datasentinel",
        description="Automated dataset reliability analyzer across data quality, shifts, outliers, duplicates, leakage, and inconsistencies.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    an = sub.add_parser("analyze", help="Run reliability analysis on a dataset file or directory.")
    an.add_argument("path", help="Path to dataset file (CSV, TSV, Parquet, JSON/JSONL, Excel, NPY/NPZ) or directory.")
    an.add_argument("--ref", "--reference", dest="reference", default=None, help="Optional reference/train dataset path.")
    an.add_argument("--target", default=None, help="Target/label column name.")
    an.add_argument("--time-col", default=None, help="Timestamp column name for temporal checks.")
    an.add_argument("--group-col", default=None, help="Group/entity ID column for group leakage checks.")
    an.add_argument(
        "--modality",
        default="auto",
        choices=["auto", "tabular", "timeseries", "text", "image", "multimodal"],
        help="Dataset modality (default: auto).",
    )
    an.add_argument(
        "--checks",
        nargs="+",
        default=None,
        choices=["quality", "shift", "outliers", "duplicates", "leakage", "inconsistencies"],
        help="Subset of analyzers to run.",
    )
    an.add_argument(
        "--format",
        dest="fmt",
        default="text",
        choices=["text", "json", "markdown", "html"],
        help="Output report format (default: text).",
    )
    an.add_argument("-o", "--output", default=None, help="Write formatted report to output file.")
    an.add_argument(
        "--fail-below",
        type=float,
        default=None,
        help="Exit with code 2 if overall reliability score is below this threshold or critical issues exist.",
    )
    an.add_argument("--max-rows", type=int, default=50000, help="Maximum rows sampled for analysis (default: 50000).")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "analyze":
        parser.print_help()
        return 0

    cfg = SentinelConfig(max_sample_rows=args.max_rows)
    try:
        report = analyze(
            data=Path(args.path),
            reference=Path(args.reference) if args.reference else None,
            target=args.target,
            time_col=args.time_col,
            group_col=args.group_col,
            modality=args.modality,
            checks=args.checks,
            config=cfg,
        )
    except Exception as exc:
        print(f"Error analyzing dataset: {exc}", file=sys.stderr)
        return 1

    if args.fmt == "json":
        out = report.to_json(path=args.output)
        if not args.output:
            print(out)
    elif args.fmt == "markdown":
        out = report.to_markdown(path=args.output)
        if not args.output:
            print(out)
    elif args.fmt == "html":
        out = report.to_html(path=args.output)
        if not args.output:
            print(out)
    else:
        if args.output:
            Path(args.output).write_text(report.summary(), encoding="utf-8")
        else:
            report.print_summary()

    if args.fail_below is not None and not report.is_reliable(threshold=args.fail_below):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
