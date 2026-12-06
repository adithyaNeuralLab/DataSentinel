"""Reliability report generation: terminal summary, Rich display, JSON, Markdown, and HTML."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .config import SentinelConfig
from .types import AnalyzerResult, DatasetBundle, Issue, Severity

CATEGORY_LABELS = {
    "quality": "Data Quality",
    "shift": "Distribution Shifts",
    "outliers": "Outliers",
    "duplicates": "Duplicate Records",
    "leakage": "Data Leakage",
    "inconsistencies": "Feature Inconsistencies",
}


def compute_overall_score(
    results: Dict[str, AnalyzerResult], config: SentinelConfig
) -> float:
    """Compute weighted overall score (0-100) across active analyzers, capped on critical issues."""
    weights = config.category_weights
    weighted_sum = 0.0
    weight_total = 0.0
    has_critical = False

    for cat, res in results.items():
        if any(i.severity == Severity.CRITICAL for i in res.issues):
            has_critical = True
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
            "datasentinel_version": "0.1.0",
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
