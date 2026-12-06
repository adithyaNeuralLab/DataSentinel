"""Interactive HTML/SVG visualization dashboard and optional Streamlit UI launcher."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .types import ColumnRole

if TYPE_CHECKING:
    from .report import ReliabilityReport


def _svg_missing_heatmap(df: pd.DataFrame, max_cols: int = 20, max_rows: int = 40) -> str:
    """Render a compact SVG missing-value matrix heatmap."""
    if df.empty or len(df.columns) == 0:
        return "<p>No data available for missingness heatmap.</p>"
    cols = list(df.columns[:max_cols])
    step = max(1, len(df) // max_rows)
    sub = df[cols].iloc[::step].head(max_rows)
    cell_w, cell_h = 26, 8
    label_h = 85
    width = max(320, len(cols) * cell_w + 40)
    height = label_h + len(sub) * cell_h + 20

    rects: List[str] = []
    labels: List[str] = []
    for c_idx, col in enumerate(cols):
        x = 20 + c_idx * cell_w
        short = html.escape(str(col)[:12])
        labels.append(
            f'<text x="{x + 6}" y="{label_h - 6}" font-size="10" fill="#334155" '
            f'transform="rotate(-45 {x + 6},{label_h - 6})">{short}</text>'
        )
        miss = sub[col].isna().to_numpy()
        for r_idx, is_m in enumerate(miss):
            y = label_h + r_idx * cell_h
            color = "#ef4444" if is_m else "#cbd5e1"
            rects.append(f'<rect x="{x}" y="{y}" width="{cell_w - 2}" height="{cell_h - 1}" fill="{color}"/>')

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-height:360px;background:#fff;border-radius:8px;">'
        + "".join(labels)
        + "".join(rects)
        + "</svg>"
    )


def _svg_correlation_matrix(df: pd.DataFrame, num_cols: List[str], max_cols: int = 12) -> str:
    """Render an SVG numeric correlation matrix heatmap."""
    cols = num_cols[:max_cols]
    if len(cols) < 2:
        return "<p class='muted'>At least 2 numeric columns required for correlation heatmap.</p>"
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
    cell = 34
    pad_left = 110
    pad_top = 90
    width = pad_left + len(cols) * cell + 20
    height = pad_top + len(cols) * cell + 20

    items: List[str] = []
    for i, c1 in enumerate(cols):
        y = pad_top + i * cell
        items.append(f'<text x="{pad_left - 6}" y="{y + 21}" text-anchor="end" font-size="10" fill="#334155">{html.escape(c1[:14])}</text>')
        items.append(
            f'<text x="{pad_left + i * cell + 14}" y="{pad_top - 6}" font-size="10" fill="#334155" '
            f'transform="rotate(-45 {pad_left + i * cell + 14},{pad_top - 6})">{html.escape(c1[:14])}</text>'
        )
        for j, _ in enumerate(cols):
            val = float(corr.iloc[i, j])
            x = pad_left + j * cell
            if val >= 0:
                alpha = min(1.0, abs(val))
                bg = f"rgba(37, 99, 235, {0.1 + 0.85 * alpha:.2f})"
            else:
                alpha = min(1.0, abs(val))
                bg = f"rgba(220, 38, 38, {0.1 + 0.85 * alpha:.2f})"
            txt_col = "#fff" if abs(val) > 0.55 else "#0f172a"
            items.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="{bg}"/>')
            items.append(
                f'<text x="{x + cell // 2 - 1}" y="{y + 21}" text-anchor="middle" font-size="9" fill="{txt_col}">{val:.2f}</text>'
            )

    return f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-height:420px;background:#fff;border-radius:8px;">{"".join(items)}</svg>'


def _svg_histogram(series: pd.Series, title: str, bins: int = 12) -> str:
    """Render a compact SVG distribution histogram for one numeric column."""
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
    if len(vals) < 2:
        return ""
    counts, _ = np.histogram(vals, bins=bins)
    max_c = max(int(counts.max()), 1)
    w, h = 240, 110
    bar_w = (w - 20) / bins
    bars = []
    for idx, c in enumerate(counts):
        bh = (c / max_c) * (h - 32)
        x = 10 + idx * bar_w
        y = h - 14 - bh
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="#3b82f6" rx="2"/>')
    return (
        f'<div class="card"><strong>{html.escape(title)}</strong>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:110px;">'
        + "".join(bars)
        + f'<text x="10" y="{h - 2}" font-size="9" fill="#64748b">min={vals.min():.2g}</text>'
        + f'<text x="{w - 10}" y="{h - 2}" text-anchor="end" font-size="9" fill="#64748b">max={vals.max():.2g}</text>'
        + "</svg></div>"
    )


def render_interactive_dashboard_html(
    report: "ReliabilityReport", path: Optional[Union[str, Path]] = None
) -> str:
    """Render an interactive standalone HTML dashboard with SVG visualizations & client-side filtering."""
    e = html.escape
    df = report.bundle.df
    num_cols = report.bundle.columns_by_role(ColumnRole.NUMERIC, include_target=True)

    heatmap_svg = _svg_missing_heatmap(df)
    corr_svg = _svg_correlation_matrix(df, num_cols)
    hist_cards = "".join(_svg_histogram(df[c], c) for c in num_cols[:6])

    dims = getattr(report, "quality_dimensions", {})
    dim_cards = "".join(
        f'<div class="card"><h3>{e(k.replace("_", " ").title())}</h3>'
        f'<div class="score">{v:.1f}<span>/100</span></div>'
        f'<div class="bar"><div class="fill" style="width:{v:.1f}%;background:{"#16a34a" if v >= 80 else ("#d97706" if v >= 60 else "#dc2626")}"></div></div></div>'
        for k, v in dims.items()
    )

    cat_cards = "".join(
        f'<div class="card"><h3>{e(cat.title())}</h3>'
        f'<div class="score">{res.score:.1f}<span>/100</span></div>'
        f'<p>{len(res.issues)} issue(s)</p></div>'
        for cat, res in report.results.items()
        if not res.skipped
    )

    sev_colors = {"critical": "#991b1b", "high": "#dc2626", "medium": "#d97706", "low": "#0284c7", "info": "#475569"}
    issue_rows = []
    for iss in report.issues:
        bg = sev_colors.get(iss.severity.value, "#475569")
        issue_rows.append(
            f'<tr class="issue-row" data-sev="{e(iss.severity.value)}" data-cat="{e(iss.category)}">'
            f'<td><span class="badge" style="background:{bg}">{e(iss.severity.value.upper())}</span></td>'
            f'<td>{e(iss.category)}</td>'
            f'<td><strong>{e(iss.title)}</strong><br>{e(iss.description)}'
            f'{("<br><small><b>Why:</b> " + e(iss.root_cause) + "</small>") if iss.root_cause else ""}'
            f'{("<br><small><b>Impact:</b> " + e(iss.modeling_impact) + "</small>") if iss.modeling_impact else ""}</td>'
            f'<td>{e(iss.recommendation)}</td>'
            f'</tr>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DataSentinel Interactive Dashboard — {e(report.bundle.source_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 24px; background: #f1f5f9; color: #0f172a; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #0f172a, #1e293b); color: #fff; padding: 24px; border-radius: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }}
  .hero-score {{ background: #fff; color: #0f172a; padding: 12px 22px; border-radius: 10px; font-size: 32px; font-weight: 800; }}
  .tabs {{ display: flex; gap: 8px; margin: 20px 0 12px; flex-wrap: wrap; }}
  .tab-btn {{ padding: 10px 16px; border: none; border-radius: 8px; background: #e2e8f0; cursor: pointer; font-weight: 600; }}
  .tab-btn.active {{ background: #0f172a; color: #fff; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 14px 0; }}
  .card {{ background: #fff; padding: 14px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .card h3 {{ margin: 0 0 6px; font-size: 12px; color: #475569; text-transform: uppercase; }}
  .score {{ font-size: 24px; font-weight: 700; }}
  .score span {{ font-size: 13px; color: #64748b; }}
  .bar {{ height: 6px; background: #e2e8f0; border-radius: 4px; margin-top: 8px; overflow: hidden; }}
  .fill {{ height: 100%; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; font-size: 13px; vertical-align: top; }}
  th {{ background: #f8fafc; }}
  .badge {{ color: #fff; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; }}
  .controls {{ margin-bottom: 12px; display: flex; gap: 12px; align-items: center; }}
  select {{ padding: 6px 10px; border-radius: 6px; border: 1px solid #cbd5e1; }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <div>
      <h1 style="margin:0 0 4px">DataSentinel Platform Dashboard</h1>
      <div>Dataset: <strong>{e(report.bundle.source_name)}</strong> | Modality: <strong>{e(report.bundle.modality.value)}</strong> | Shape: <strong>{report.bundle.n_rows:,} x {report.bundle.n_cols}</strong></div>
    </div>
    <div class="hero-score">{report.overall_score:.1f}/100 ({e(report.grade)})</div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">Overview & Quality Dimensions</button>
    <button class="tab-btn" onclick="showTab('issues', this)">Explainable Issues ({len(report.issues)})</button>
    <button class="tab-btn" onclick="showTab('visuals', this)">Heatmaps & Distributions</button>
  </div>

  <div id="overview" class="panel active">
    <h3>7-Dimension Quality Breakdown</h3>
    <div class="grid">{dim_cards}</div>
    <h3>Analyzer Pillars</h3>
    <div class="grid">{cat_cards}</div>
  </div>

  <div id="issues" class="panel">
    <div class="controls">
      <label>Filter Severity:
        <select id="sevFilter" onchange="filterIssues()">
          <option value="all">All</option>
          <option value="critical">Critical</option>
          <option value="high">High</option>
          <option value="medium">Medium</option>
          <option value="low">Low</option>
          <option value="info">Info</option>
        </select>
      </label>
    </div>
    <table>
      <thead><tr><th>Severity</th><th>Category</th><th>Finding & Explanation</th><th>Recommended Fix</th></tr></thead>
      <tbody>{"".join(issue_rows) if issue_rows else "<tr><td colspan='4'>No issues detected.</td></tr>"}</tbody>
    </table>
  </div>

  <div id="visuals" class="panel">
    <div class="card" style="margin-bottom:16px"><h3>Missing-Value Heatmap (Red = Missing)</h3>{heatmap_svg}</div>
    <div class="card" style="margin-bottom:16px"><h3>Numeric Correlation Matrix</h3>{corr_svg}</div>
    <h3>Numeric Feature Distributions</h3>
    <div class="grid">{hist_cards or "<p>No numeric columns to plot.</p>"}</div>
  </div>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function filterIssues() {{
  const sev = document.getElementById('sevFilter').value;
  document.querySelectorAll('.issue-row').forEach(r => {{
    r.style.display = (sev === 'all' || r.dataset.sev === sev) ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""
    if path is not None:
        Path(path).write_text(doc, encoding="utf-8")
    return doc


def run_streamlit_dashboard() -> None:
    """Entry point for `streamlit run` interactive upload & visualization UI."""
    import streamlit as st  # type: ignore
    from .sentinel import analyze

    st.set_page_config(page_title="DataSentinel Dashboard", layout="wide")
    st.title("DataSentinel — Dataset Reliability Platform")
    uploaded = st.file_uploader("Upload CSV, Parquet, or JSONL dataset", type=["csv", "parquet", "jsonl"])
    ref_up = st.file_uploader("Optional Reference / Train Split", type=["csv", "parquet", "jsonl"])
    target = st.text_input("Target column (optional)")

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()
        df = pd.read_csv(uploaded) if suffix == ".csv" else (pd.read_parquet(uploaded) if suffix == ".parquet" else pd.read_json(uploaded, lines=True))
        ref_df = None
        if ref_up is not None:
            r_suf = Path(ref_up.name).suffix.lower()
            ref_df = pd.read_csv(ref_up) if r_suf == ".csv" else (pd.read_parquet(ref_up) if r_suf == ".parquet" else pd.read_json(ref_up, lines=True))

        report = analyze(df, reference=ref_df, target=target or None)
        st.metric("Overall Reliability Score", f"{report.overall_score:.1f}/100 ({report.grade})")
        st.components.v1.html(render_interactive_dashboard_html(report), height=820, scrolling=True)
