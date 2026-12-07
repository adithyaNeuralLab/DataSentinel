"""Reliability report generation: terminal summary, Rich display, JSON, Markdown, and HTML."""

from __future__ import annotations

import html
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from xml.sax.saxutils import escape as xml_escape

import pandas as pd

from .config import SentinelConfig
from .types import AnalyzerResult, DatasetBundle, Issue, Severity

CATEGORY_LABELS = {
    "quality": "Data Quality",
    "shift": "Distribution Shifts",
    "outliers": "Outliers",
    "duplicates": "Duplicate Records",
    "leakage": "Data Leakage",
    "inconsistencies": "Feature Inconsistencies",
    "timeseries": "Time-Series Reliability",
    "privacy": "Privacy & Security",
    "modality": "Modality-Specific Health",
    "rules": "Validation Rules",
}


def compute_quality_dimensions(
    bundle: DatasetBundle,
    results: Dict[str, AnalyzerResult],
    config: SentinelConfig,
) -> Dict[str, float]:
    """Compute 7-dimension quality scores: completeness, consistency, validity, uniqueness, accuracy, freshness, distribution_stability."""
    q_res = results.get("quality")
    miss_rate = float(q_res.summary_metrics.get("overall_missing_rate", 0.0)) if q_res else 0.0
    completeness = max(0.0, min(100.0, 100.0 * (1.0 - miss_rate * 2.0)))

    consistency = results["inconsistencies"].score if "inconsistencies" in results and not results["inconsistencies"].skipped else 100.0
    uniqueness = results["duplicates"].score if "duplicates" in results and not results["duplicates"].skipped else 100.0
    dist_stab = results["shift"].score if "shift" in results and not results["shift"].skipped else 100.0

    # Validity: penalize infinities, sentinels, corrupt files, and rule violations
    validity = 100.0
    for res in results.values():
        for iss in res.issues:
            if iss.code in ("INFINITE_VALUES", "SENTINEL_PLACEHOLDERS", "CORRUPT_IMAGES", "CORRUPT_AUDIO_FILES", "INVALID_GEOSPATIAL_COORDINATES") or iss.code.startswith("RULE_VIOLATION"):
                validity -= iss.severity.penalty
    validity = max(0.0, min(100.0, validity))

    # Accuracy proxy: outlier & label-conflict health
    out_s = results["outliers"].score if "outliers" in results and not results["outliers"].skipped else 100.0
    leak_s = results["leakage"].score if "leakage" in results and not results["leakage"].skipped else 100.0
    accuracy = round(0.6 * out_s + 0.4 * leak_s, 2)

    # Freshness: check max timestamp age if time_col present & freshness_max_age_days configured
    freshness = 100.0
    if bundle.time_col and bundle.time_col in bundle.df.columns:
        parsed_t = pd.to_datetime(bundle.df[bundle.time_col], errors="coerce", utc=True).dropna()
        if not parsed_t.empty and config.freshness_max_age_days is not None:
            age_days = (datetime.now(timezone.utc) - parsed_t.max().to_pydatetime()).total_seconds() / 86400.0
            if age_days > config.freshness_max_age_days:
                freshness = max(0.0, 100.0 - (age_days - config.freshness_max_age_days) * 2.0)

    return {
        "completeness": round(completeness, 2),
        "consistency": round(consistency, 2),
        "validity": round(validity, 2),
        "uniqueness": round(uniqueness, 2),
        "accuracy": round(accuracy, 2),
        "freshness": round(freshness, 2),
        "distribution_stability": round(dist_stab, 2),
    }


def compute_overall_score(
    results: Dict[str, AnalyzerResult], config: SentinelConfig
) -> float:
    """Compute weighted overall score (0-100) across active analyzers, calibrated on critical/high issues."""
    weights = config.category_weights
    weighted_sum = 0.0
    weight_total = 0.0
    has_critical = False
    high_count = 0

    for cat, res in results.items():
        for iss in res.issues:
            if iss.severity == Severity.CRITICAL:
                has_critical = True
            elif iss.severity == Severity.HIGH:
                high_count += 1
        if res.skipped:
            continue
        w = float(weights.get(cat, 1.0))
        weighted_sum += res.score * w
        weight_total += w

    if weight_total <= 0:
        return 100.0
    score = weighted_sum / weight_total
    if has_critical:
        score = min(score, 65.0)
    elif high_count >= 3:
        score = min(score, 78.0)
    elif high_count >= 1:
        score = min(score, 88.0)
    return round(float(max(0.0, min(100.0, score))), 2)


def score_to_grade(score: float) -> str:
    """Map numeric score (0-100) to letter grade."""
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 55.0:
        return "D"
    return "F"


@dataclass
class ReliabilityReport:
    """Complete dataset reliability evaluation report."""

    bundle: DatasetBundle
    results: Dict[str, AnalyzerResult]
    overall_score: float
    grade: str
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config: SentinelConfig = field(default_factory=SentinelConfig)
    quality_dimensions: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.quality_dimensions:
            self.quality_dimensions = compute_quality_dimensions(self.bundle, self.results, self.config)

    @property
    def issues(self) -> List[Issue]:
        """All detected issues sorted from highest severity to lowest."""
        all_issues: List[Issue] = []
        for res in self.results.values():
            all_issues.extend(res.issues)
        return sorted(all_issues, key=lambda i: i.severity.rank, reverse=True)

    @property
    def issue_counts(self) -> Dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for issue in self.issues:
            counts[issue.severity.value] += 1
        return counts

    def filter_issues(
        self, severity: Optional[Union[Severity, str]] = None, category: Optional[str] = None
    ) -> List[Issue]:
        """Filter issues by minimum or exact severity and/or category."""
        sev_val = Severity(severity) if isinstance(severity, str) else severity
        return [
            i
            for i in self.issues
            if (sev_val is None or i.severity == sev_val)
            and (category is None or i.category == category)
        ]

    def is_reliable(self, threshold: Optional[float] = None) -> bool:
        """Return True if overall score meets threshold and no CRITICAL issues exist."""
        min_score = self.config.reliable_score_threshold if threshold is None else threshold
        no_critical = all(i.severity != Severity.CRITICAL for i in self.issues)
        return self.overall_score >= min_score and no_critical

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "datasentinel_version": "0.2.0",
            "generated_at": self.generated_at,
            "dataset": {
                "source_name": self.bundle.source_name,
                "reference_name": self.bundle.reference_name,
                "modality": self.bundle.modality.value,
                "n_rows": self.bundle.n_rows,
                "n_cols": self.bundle.n_cols,
                "target_col": self.bundle.target_col,
                "time_col": self.bundle.time_col,
                "group_col": self.bundle.group_col,
                "metadata": self.bundle.metadata,
            },
            "overall_score": self.overall_score,
            "grade": self.grade,
            "is_reliable": self.is_reliable(),
            "quality_dimensions": self.quality_dimensions,
            "issue_counts": self.issue_counts,
            "schema": {name: cs.to_dict() for name, cs in self.bundle.schema.items()},
            "categories": {cat: res.to_dict() for cat, res in self.results.items()},
        }

    def to_json(self, path: Optional[Union[str, Path]] = None, indent: int = 2) -> str:
        """Render report as JSON string and optionally write to file."""
        payload = json.dumps(self.to_dict(), indent=indent, default=str)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    def summary(self) -> str:
        """Render a clean plain-text summary report."""
        lines = [
            "=" * 72,
            f"DataSentinel Reliability Report — {self.bundle.source_name}",
            "=" * 72,
            f"Modality      : {self.bundle.modality.value}",
            f"Shape         : {self.bundle.n_rows:,} rows x {self.bundle.n_cols} columns",
        ]
        if self.bundle.reference_df is not None:
            lines.append(
                f"Reference     : {self.bundle.reference_name or 'reference'} "
                f"({len(self.bundle.reference_df):,} rows x {len(self.bundle.reference_df.columns)} columns)"
            )
        if self.bundle.target_col:
            lines.append(f"Target Column : {self.bundle.target_col}")
        lines.extend(
            [
                f"Overall Score : {self.overall_score:.1f}/100 (Grade {self.grade}) | "
                f"Reliable: {'YES' if self.is_reliable() else 'NO'}",
                "-" * 72,
                "Category Scores:",
            ]
        )
        for cat, res in self.results.items():
            label = CATEGORY_LABELS.get(cat, cat)
            if res.skipped:
                lines.append(f"  - {label:<24}: SKIPPED ({res.skip_reason})")
            else:
                lines.append(f"  - {label:<24}: {res.score:5.1f}/100 ({len(res.issues)} issue(s))")

        lines.append("-" * 72)
        all_issues = self.issues
        if not all_issues:
            lines.append("No reliability issues detected.")
        else:
            lines.append(f"Detected Issues ({len(all_issues)}):")
            for idx, issue in enumerate(all_issues, start=1):
                cols_str = f" | cols={issue.affected_columns[:5]}" if issue.affected_columns else ""
                lines.append(
                    f"  {idx:2d}. [{issue.severity.value.upper()}] ({CATEGORY_LABELS.get(issue.category, issue.category)}) "
                    f"{issue.title}{cols_str}"
                )
                lines.append(f"      {issue.description}")
                if issue.recommendation:
                    lines.append(f"      -> Fix: {issue.recommendation}")
        lines.append("=" * 72)
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print report using Rich if installed, otherwise plain text."""
        try:
            from rich.console import Console  # type: ignore
            from rich.panel import Panel  # type: ignore
            from rich.table import Table  # type: ignore

            console = Console()
            status_color = "green" if self.is_reliable() else ("yellow" if self.overall_score >= 55 else "red")
            header = (
                f"[bold]Source:[/bold] {self.bundle.source_name}  |  "
                f"[bold]Modality:[/bold] {self.bundle.modality.value}  |  "
                f"[bold]Shape:[/bold] {self.bundle.n_rows:,} x {self.bundle.n_cols}\n"
                f"[bold]Overall Score:[/bold] [{status_color}]{self.overall_score:.1f}/100 "
                f"(Grade {self.grade})[/{status_color}]  |  "
                f"[bold]Reliable:[/bold] {'YES' if self.is_reliable() else 'NO'}"
            )
            console.print(Panel(header, title="DataSentinel Reliability Report", border_style=status_color))

            cat_table = Table(title="Pillar Breakdown")
            cat_table.add_column("Dimension", style="bold")
            cat_table.add_column("Score", justify="right")
            cat_table.add_column("Issues", justify="right")
            cat_table.add_column("Status")
            for cat, res in self.results.items():
                label = CATEGORY_LABELS.get(cat, cat)
                if res.skipped:
                    cat_table.add_row(label, "-", "0", f"SKIPPED: {res.skip_reason}")
                else:
                    sc_color = "green" if res.score >= 85 else ("yellow" if res.score >= 65 else "red")
                    cat_table.add_row(
                        label,
                        f"[{sc_color}]{res.score:.1f}[/{sc_color}]",
                        str(len(res.issues)),
                        "OK" if not res.issues else "Findings",
                    )
            console.print(cat_table)

            if self.issues:
                iss_table = Table(title=f"Findings ({len(self.issues)})")
                iss_table.add_column("Severity", style="bold")
                iss_table.add_column("Category")
                iss_table.add_column("Issue")
                iss_table.add_column("Recommendation")
                sev_colors = {
                    Severity.CRITICAL: "bold red",
                    Severity.HIGH: "red",
                    Severity.MEDIUM: "yellow",
                    Severity.LOW: "cyan",
                    Severity.INFO: "dim",
                }
                for issue in self.issues:
                    c = sev_colors[issue.severity]
                    cols_note = f"\nCols: {', '.join(issue.affected_columns[:5])}" if issue.affected_columns else ""
                    iss_table.add_row(
                        f"[{c}]{issue.severity.value.upper()}[/{c}]",
                        CATEGORY_LABELS.get(issue.category, issue.category),
                        f"[bold]{issue.title}[/bold]\n{issue.description}{cols_note}",
                        issue.recommendation,
                    )
                console.print(iss_table)
        except ImportError:
            print(self.summary())

    def to_markdown(self, path: Optional[Union[str, Path]] = None) -> str:
        """Render report as GitHub-flavored Markdown and optionally write to file."""
        lines = [
            f"# DataSentinel Reliability Report: `{self.bundle.source_name}`",
            "",
            f"- **Modality:** `{self.bundle.modality.value}`",
            f"- **Dimensions:** {self.bundle.n_rows:,} rows x {self.bundle.n_cols} columns",
            f"- **Overall Score:** **{self.overall_score:.1f}/100** (Grade **{self.grade}**)",
            f"- **Reliable:** {'Yes' if self.is_reliable() else 'No'}",
            "",
            "## Category Scores",
            "",
            "| Dimension | Score | Issues | Status |",
            "|---|---:|---:|---|",
        ]
        for cat, res in self.results.items():
            label = CATEGORY_LABELS.get(cat, cat)
            if res.skipped:
                lines.append(f"| {label} | - | 0 | Skipped ({res.skip_reason}) |")
            else:
                lines.append(f"| {label} | {res.score:.1f}/100 | {len(res.issues)} | {'Clean' if not res.issues else 'Issues found'} |")

        lines.extend(["", "## Detected Issues", ""])
        if not self.issues:
            lines.append("_No reliability issues detected._")
        else:
            for issue in self.issues:
                cols = f" (Columns: `{', '.join(issue.affected_columns[:8])}`)" if issue.affected_columns else ""
                lines.append(
                    f"### [{issue.severity.value.upper()}] {issue.title}{cols}"
                )
                lines.append(f"- **Category:** {CATEGORY_LABELS.get(issue.category, issue.category)}")
                lines.append(f"- **Details:** {issue.description}")
                if issue.recommendation:
                    lines.append(f"- **Recommendation:** {issue.recommendation}")
                lines.append("")

        md = "\n".join(lines)
        if path is not None:
            Path(path).write_text(md, encoding="utf-8")
        return md

    def to_html(self, path: Optional[Union[str, Path]] = None) -> str:
        """Render a self-contained HTML dashboard report and optionally write to file."""
        e = html.escape
        score_color = "#16a34a" if self.overall_score >= 80 else ("#d97706" if self.overall_score >= 60 else "#dc2626")

        cat_cards = []
        for cat, res in self.results.items():
            label = e(CATEGORY_LABELS.get(cat, cat))
            if res.skipped:
                cat_cards.append(
                    f'<div class="card"><h3>{label}</h3><div class="score muted">SKIPPED</div>'
                    f'<p class="muted">{e(res.skip_reason or "")}</p></div>'
                )
            else:
                c = "#16a34a" if res.score >= 85 else ("#d97706" if res.score >= 65 else "#dc2626")
                cat_cards.append(
                    f'<div class="card"><h3>{label}</h3>'
                    f'<div class="score" style="color:{c}">{res.score:.1f}<span>/100</span></div>'
                    f'<div class="bar"><div class="fill" style="width:{res.score:.1f}%;background:{c}"></div></div>'
                    f'<p>{len(res.issues)} issue(s)</p></div>'
                )

        issue_rows = []
        sev_badge = {
            "critical": "#991b1b",
            "high": "#dc2626",
            "medium": "#d97706",
            "low": "#0284c7",
            "info": "#475569",
        }
        for issue in self.issues:
            bg = sev_badge.get(issue.severity.value, "#475569")
            cols_html = (
                "<br><small>Columns: " + ", ".join(f"<code>{e(c)}</code>" for c in issue.affected_columns[:8]) + "</small>"
                if issue.affected_columns
                else ""
            )
            issue_rows.append(
                f"<tr>"
                f'<td><span class="badge" style="background:{bg}">{e(issue.severity.value.upper())}</span></td>'
                f"<td>{e(CATEGORY_LABELS.get(issue.category, issue.category))}</td>"
                f"<td><strong>{e(issue.title)}</strong><br>{e(issue.description)}{cols_html}</td>"
                f"<td>{e(issue.recommendation)}</td>"
                f"</tr>"
            )

        schema_rows = []
        for name, cs in list(self.bundle.schema.items())[:100]:
            schema_rows.append(
                f"<tr><td><code>{e(name)}</code></td><td>{e(cs.role.value)}</td>"
                f"<td><code>{e(cs.dtype)}</code></td><td>{cs.n_unique}</td>"
                f"<td>{cs.missing_rate:.2%}</td></tr>"
            )

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DataSentinel Report — {e(self.bundle.source_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  .header {{ background: #0f172a; color: #fff; padding: 24px; border-radius: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }}
  .hero-score {{ font-size: 42px; font-weight: 700; color: {score_color}; background: #fff; padding: 12px 24px; border-radius: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 20px 0; }}
  .card {{ background: #fff; padding: 16px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .card h3 {{ margin: 0 0 8px 0; font-size: 14px; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .score {{ font-size: 28px; font-weight: 700; }}
  .score span {{ font-size: 14px; color: #64748b; font-weight: 400; }}
  .bar {{ height: 6px; background: #e2e8f0; border-radius: 4px; margin: 8px 0; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 4px; }}
  .muted {{ color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 24px; }}
  th, td {{ padding: 12px 14px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; font-size: 14px; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; color: #fff; font-size: 11px; font-weight: 700; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1 style="margin:0 0 6px 0;">DataSentinel Reliability Report</h1>
      <div>Source: <strong>{e(self.bundle.source_name)}</strong> | Modality: <strong>{e(self.bundle.modality.value)}</strong> | Shape: <strong>{self.bundle.n_rows:,} x {self.bundle.n_cols}</strong></div>
      <div style="font-size:12px;color:#94a3b8;margin-top:4px;">Generated {e(self.generated_at)}</div>
    </div>
    <div class="hero-score">{self.overall_score:.1f}/100 ({e(self.grade)})</div>
  </div>

  <div class="grid">{''.join(cat_cards)}</div>

  <h2>Detected Issues ({len(self.issues)})</h2>
  <table>
    <thead><tr><th>Severity</th><th>Category</th><th>Finding</th><th>Recommendation</th></tr></thead>
    <tbody>{''.join(issue_rows) if issue_rows else '<tr><td colspan="4" class="muted">No reliability issues detected.</td></tr>'}</tbody>
  </table>

  <h2>Inferred Schema ({len(self.bundle.schema)} columns)</h2>
  <table>
    <thead><tr><th>Column</th><th>Inferred Role</th><th>Dtype</th><th>Unique</th><th>Missing Rate</th></tr></thead>
    <tbody>{''.join(schema_rows)}</tbody>
  </table>
</div>
</body>
</html>"""
        if path is not None:
            Path(path).write_text(doc, encoding="utf-8")
        return doc

    def _repr_html_(self) -> str:
        """Automatic rich rendering inside Jupyter and Kaggle notebooks."""
        return self.to_html()

    def to_interactive_html(self, path: Optional[Union[str, Path]] = None) -> str:
        """Render full interactive HTML/SVG explorer dashboard with heatmaps and charts."""
        from .dashboard import render_interactive_dashboard_html

        return render_interactive_dashboard_html(self, path=path)

    def to_excel(self, path: Union[str, Path]) -> Path:
        """Export multi-sheet Excel (.xlsx) report (uses openpyxl if installed, else zero-dep OpenXML)."""
        out_path = Path(path)
        summary_rows = [
            ["Source", self.bundle.source_name],
            ["Modality", self.bundle.modality.value],
            ["Rows", self.bundle.n_rows],
            ["Columns", self.bundle.n_cols],
            ["Overall Score", self.overall_score],
            ["Grade", self.grade],
            ["Reliable", str(self.is_reliable())],
        ] + [[f"Dimension: {k}", v] for k, v in self.quality_dimensions.items()]
        issues_rows = [["Severity", "Category", "Code", "Title", "Description", "Columns", "Root Cause", "Modeling Impact", "Recommendation", "Confidence"]]
        for iss in self.issues:
            issues_rows.append([
                iss.severity.value.upper(),
                iss.category,
                iss.code,
                iss.title,
                iss.description,
                ", ".join(iss.affected_columns),
                iss.root_cause,
                iss.modeling_impact,
                iss.recommendation,
                iss.confidence,
            ])
        schema_rows = [["Column", "Role", "Dtype", "Unique", "Missing Count", "Missing Rate"]]
        for name, cs in self.bundle.schema.items():
            schema_rows.append([name, cs.role.value, cs.dtype, cs.n_unique, cs.missing_count, round(cs.missing_rate, 4)])

        try:
            import openpyxl  # type: ignore  # noqa: F401

            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                pd.DataFrame(summary_rows, columns=["Metric", "Value"]).to_excel(writer, sheet_name="Summary", index=False)
                pd.DataFrame(issues_rows[1:], columns=issues_rows[0]).to_excel(writer, sheet_name="Issues", index=False)
                pd.DataFrame(schema_rows[1:], columns=schema_rows[0]).to_excel(writer, sheet_name="Schema", index=False)
        except ImportError:
            _write_minimal_xlsx(
                out_path,
                {
                    "Summary": [["Metric", "Value"]] + summary_rows,
                    "Issues": issues_rows,
                    "Schema": schema_rows,
                },
            )
        return out_path

    def to_pdf(self, path: Union[str, Path]) -> Path:
        """Export summary reliability report as a PDF document."""
        out_path = Path(path)
        text = self.summary()
        try:
            import matplotlib.pyplot as plt  # type: ignore
            from matplotlib.backends.backend_pdf import PdfPages  # type: ignore

            lines = text.splitlines()
            lines_per_page = 48
            with PdfPages(out_path) as pdf:
                for start in range(0, max(1, len(lines)), lines_per_page):
                    chunk = "\n".join(lines[start : start + lines_per_page])
                    fig = plt.figure(figsize=(8.5, 11))
                    fig.text(0.05, 0.96, chunk, family="monospace", fontsize=8.0, va="top")
                    pdf.savefig(fig)
                    plt.close(fig)
        except ImportError:
            _write_minimal_pdf(out_path, text)
        return out_path


def _write_minimal_xlsx(path: Path, sheets: Dict[str, List[List[Any]]]) -> None:
    """Zero-dependency OpenXML .xlsx writer using stdlib zipfile."""
    sheet_names = list(sheets.keys())
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        wb_sheets = "".join(
            f'<sheet name="{xml_escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(sheet_names, start=1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets></workbook>",
        )
        wb_rels = "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{wb_rels}</Relationships>',
        )
        for idx, name in enumerate(sheet_names, start=1):
            rows_xml: List[str] = []
            for r_idx, row in enumerate(sheets[name], start=1):
                cells: List[str] = []
                for c_idx, val in enumerate(row, start=1):
                    col_ref = ""
                    n = c_idx
                    while n > 0:
                        n, rem = divmod(n - 1, 26)
                        col_ref = chr(65 + rem) + col_ref
                    ref = f"{col_ref}{r_idx}"
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and pd.notna(val):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        txt = xml_escape("" if val is None else str(val))
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{txt}</t></is></c>')
                rows_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{idx}.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(rows_xml)}</sheetData></worksheet>',
            )


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Zero-dependency valid single-page PDF fallback."""
    lines = text.splitlines()[:55]
    esc_lines = [l.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for l in lines]
    stream_cmds = ["BT /F1 9 Tf 36 760 Td 13 TL"]
    for line in esc_lines:
        stream_cmds.append(f"({line}) Tj T*")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("ascii") + stream_bytes + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Courier >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for o in objs:
        offsets.append(len(buf))
        buf.extend(o)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    path.write_bytes(bytes(buf))
