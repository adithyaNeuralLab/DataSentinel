"""Tests for report formatting (JSON, Markdown, HTML, text) and CLI execution."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasentinel import analyze
from datasentinel.cli import main as cli_main


class TestReportAndCLI(unittest.TestCase):
    def test_report_exports(self) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 1.0, 5.0] * 5,
                "y": [0, 1, 0, 0, 1] * 5,
            }
        )
        report = analyze(df, target="y")
        text = report.summary()
        self.assertIn("DataSentinel Reliability Report", text)

        parsed = json.loads(report.to_json())
        self.assertIn("overall_score", parsed)
        self.assertIn("categories", parsed)

        md = report.to_markdown()
        self.assertIn("# DataSentinel Reliability Report", md)

        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "report.html"
            html_str = report.to_html(path=html_path)
            self.assertTrue(html_path.exists())
            self.assertIn("<!DOCTYPE html>", html_str)
            self.assertIn("DataSentinel Reliability Report", html_str)

    def test_cli_analyze_and_fail_below(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "sample.csv"
            out_json = tmp_dir / "out.json"
            df = pd.DataFrame(
                {
                    "a": [1, 1, 1, 1, 1, 1, 1, 1],
                    "b": [None, None, None, None, None, None, 2, 3],
                    "target": [0, 0, 0, 0, 0, 0, 1, 1],
                }
            )
            df.to_csv(csv_path, index=False)

            rc_ok = cli_main(["analyze", str(csv_path), "--target", "target", "--format", "json", "-o", str(out_json)])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(out_json.exists())

            rc_fail = cli_main(["analyze", str(csv_path), "--target", "target", "--fail-below", "99.9"])
            self.assertEqual(rc_fail, 2)


if __name__ == "__main__":
    unittest.main()
