"""Automated dataset documentation generator: data cards, data dictionaries, and machine-readable metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .profiling import DatasetProfiler
from .report import ReliabilityReport


class DatasetDocGenerator:
    """Produces human-readable Markdown Data Cards and machine-readable JSON metadata."""

    def build_metadata(self, report: ReliabilityReport, description: str = "") -> Dict[str, Any]:
        profile = DatasetProfiler().profile(report.bundle)
        target_summary: Optional[Dict[str, Any]] = None
        if report.bundle.target_col and report.bundle.target_col in report.bundle.df.columns:
            tcol = report.bundle.target_col
            s = report.bundle.df[tcol].dropna()
            if s.nunique() <= 20:
                target_summary = {"type": "discrete", "distribution": s.astype(str).value_counts().to_dict()}
            else:
                target_summary = profile.columns[tcol].statistics

        return {
            "name": report.bundle.source_name,
            "description": description or f"Automated DataSentinel documentation for {report.bundle.source_name}.",
            "modality": report.bundle.modality.value,
            "shape": {"rows": report.bundle.n_rows, "columns": report.bundle.n_cols},
            "reliability_score": report.overall_score,
            "grade": report.grade,
            "quality_dimensions": report.quality_dimensions if hasattr(report, "quality_dimensions") else {},
            "target_column": report.bundle.target_col,
            "target_summary": target_summary,
            "data_dictionary": {
                col: {
                    "role": cp.role,
                    "dtype": cp.dtype,
                    "recommended_dtype": cp.recommended_dtype,
                    "missing_rate": round(cp.missing_rate, 4),
                    "n_unique": cp.n_unique,
                    "health_score": round(cp.health_score, 2),
                    "statistics": cp.statistics,
                    "notes": cp.insights,
                }
                for col, cp in profile.columns.items()
            },
        }

    def to_markdown(
        self,
        report: ReliabilityReport,
        description: str = "",
        path: Optional[Union[str, Path]] = None,
    ) -> str:
        meta = self.build_metadata(report, description=description)
        lines = [
            f"# Dataset Documentation Card: `{meta['name']}`",
            "",
            meta["description"],
            "",
            "## Overview",
            f"- **Modality:** `{meta['modality']}`",
            f"- **Rows:** {meta['shape']['rows']:,}",
            f"- **Columns:** {meta['shape']['columns']}",
            f"- **Reliability Score:** **{meta['reliability_score']:.1f}/100** (Grade **{meta['grade']}**)",
            "",
            "## Data Dictionary",
            "",
            "| Feature | Role | Dtype | Recommended | Missing | Unique | Health | Summary / Notes |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
        for col, info in meta["data_dictionary"].items():
            notes = "; ".join(info["notes"][:2]) if info["notes"] else "OK"
            lines.append(
                f"| `{col}` | {info['role']} | `{info['dtype']}` | `{info['recommended_dtype']}` | "
                f"{info['missing_rate']:.1%} | {info['n_unique']} | {info['health_score']:.1f} | {notes} |"
            )

        if meta["target_summary"]:
            lines.extend(
                [
                    "",
                    f"## Target Distribution (`{meta['target_column']}`)",
                    "",
                    "```json",
                    json.dumps(meta["target_summary"], indent=2),
                    "```",
                ]
            )

        md = "\n".join(lines)
        if path is not None:
            Path(path).write_text(md, encoding="utf-8")
        return md

    def to_json(
        self,
        report: ReliabilityReport,
        description: str = "",
        path: Optional[Union[str, Path]] = None,
    ) -> str:
        payload = json.dumps(self.build_metadata(report, description=description), indent=2, default=str)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload
