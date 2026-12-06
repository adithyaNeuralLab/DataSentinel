"""Command-line interface for DataSentinel platform."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .cleaning import clean_dataset
from .config import SentinelConfig
from .profiling import profile_dataset
from .sentinel import analyze


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datasentinel",
        description="End-to-end Dataset Quality, Reliability, Validation, and Monitoring Platform.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    # analyze
    an = sub.add_parser("analyze", help="Run reliability analysis on a dataset file or directory.")
    an.add_argument("path", help="Path to dataset file or directory.")
    an.add_argument("--ref", "--reference", dest="reference", default=None, help="Optional reference/train dataset path.")
    an.add_argument("--target", default=None, help="Target/label column name.")
    an.add_argument("--time-col", default=None, help="Timestamp column name for temporal checks.")
    an.add_argument("--group-col", default=None, help="Group/entity ID column for group leakage checks.")
    an.add_argument(
        "--modality",
        default="auto",
        choices=["auto", "tabular", "timeseries", "text", "image", "audio", "video", "geospatial", "medical_image", "genomic", "multimodal"],
        help="Dataset modality (default: auto).",
    )
    an.add_argument(
        "--checks",
        nargs="+",
        default=None,
        choices=["quality", "shift", "outliers", "duplicates", "leakage", "inconsistencies", "timeseries", "privacy", "modality"],
        help="Subset of analyzers to run.",
    )
    an.add_argument(
        "--format",
        dest="fmt",
        default="text",
        choices=["text", "json", "markdown", "html", "interactive-html", "pdf", "excel"],
        help="Output report format (default: text).",
    )
    an.add_argument("-o", "--output", default=None, help="Write formatted report to output file.")
    an.add_argument("--fail-below", type=float, default=None, help="Exit with code 2 if score < threshold or critical issues exist.")
    an.add_argument("--parallel", action="store_true", help="Run analyzers concurrently.")
    an.add_argument("--max-rows", type=int, default=50000, help="Maximum rows sampled for analysis (default: 50000).")

    # profile
    pr = sub.add_parser("profile", help="Generate detailed statistical profile & data dictionary.")
    pr.add_argument("path", help="Dataset path.")
    pr.add_argument("--target", default=None, help="Target column.")
    pr.add_argument("--format", dest="fmt", default="markdown", choices=["markdown", "json"])
    pr.add_argument("-o", "--output", default=None, help="Output path.")

    # clean
    cl = sub.add_parser("clean", help="Run automated immutable data cleaning and save cleaned CSV.")
    cl.add_argument("path", help="Input dataset path.")
    cl.add_argument("-o", "--output", required=True, help="Output cleaned CSV file path.")
    cl.add_argument("--target", default=None, help="Target column to preserve untouched.")

    # serve
    sv = sub.add_parser("serve", help="Start DataSentinel REST API server.")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        prof = profile_dataset(Path(args.path), target=args.target)
        out = prof.to_markdown() if args.fmt == "markdown" else json.dumps(prof.to_dict(), indent=2, default=str)
        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
        else:
            print(out)
        return 0

    if args.command == "clean":
        res = clean_dataset(Path(args.path), target=args.target)
        res.cleaned_df.to_csv(args.output, index=False)
        print(json.dumps(res.summary(), indent=2))
        return 0

    if args.command == "serve":
        from .api import create_rest_server

        server = create_rest_server(host=args.host, port=args.port)
        print(f"DataSentinel REST API listening on http://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.server_close()
        return 0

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
            parallel=args.parallel,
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
    elif args.fmt == "interactive-html":
        out = report.to_interactive_html(path=args.output)
        if not args.output:
            print(out)
    elif args.fmt == "pdf":
        target_out = args.output or "datasentinel_report.pdf"
        report.to_pdf(target_out)
        print(f"Saved PDF report to {target_out}")
    elif args.fmt == "excel":
        target_out = args.output or "datasentinel_report.xlsx"
        report.to_excel(target_out)
        print(f"Saved Excel report to {target_out}")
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
