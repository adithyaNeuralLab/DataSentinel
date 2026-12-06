"""Advanced time-series reliability analyzer: gaps, seasonality, trend shifts, ACF, concept drift, and lookahead leakage."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .analyzers.base import BaseAnalyzer, compute_category_score, safe_numeric_series
from .types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Modality, Severity


def _acf_series(arr: np.ndarray, max_lag: int) -> List[float]:
    """Compute sample autocorrelation function for lags 1..max_lag."""
    n = len(arr)
    if n < 5 or np.std(arr) <= 1e-12:
        return []
    centered = arr - np.mean(arr)
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return []
    out: List[float] = []
    for lag in range(1, min(max_lag + 1, n // 2)):
        num = float(np.dot(centered[:-lag], centered[lag:]))
        out.append(num / denom)
    return out


class TimeSeriesAnalyzer(BaseAnalyzer):
    """Evaluates temporal continuity, trend breaks, seasonality, concept drift, and lookahead leakage."""

    category = "timeseries"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df) < 10:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="At least 10 rows are required for time-series analysis.",
            )

        time_col = bundle.time_col
        if time_col is None:
            dt_cols = bundle.columns_by_role(ColumnRole.DATETIME, include_target=False)
            if dt_cols:
                time_col = dt_cols[0]

        if time_col is None and not isinstance(df.index, pd.DatetimeIndex):
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="No timestamp column or DatetimeIndex found.",
            )

        tcfg = self.config.timeseries
        issues: List[Issue] = []

        if time_col is not None:
            ts = pd.to_datetime(df[time_col], errors="coerce")
            ordered = df.loc[ts.dropna().sort_values().index].copy()
            ts_sorted = ts.loc[ordered.index]
        else:
            ordered = df.sort_index()
            ts_sorted = pd.Series(ordered.index, index=ordered.index)

        # 1. Missing time intervals / gaps
        diffs = ts_sorted.diff().dropna().dt.total_seconds()
        pos_diffs = diffs[diffs > 0]
        gap_count = 0
        if len(pos_diffs) >= 5:
            med_dt = float(pos_diffs.median())
            if med_dt > 0:
                gaps = pos_diffs[pos_diffs > tcfg.gap_multiplier * med_dt]
                gap_count = int(len(gaps))
                if gap_count > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="MISSING_TIME_INTERVALS",
                            severity=Severity.MEDIUM if gap_count / len(pos_diffs) > 0.05 else Severity.LOW,
                            title="Missing time intervals / temporal gaps detected",
                            description=(
                                f"Detected {gap_count} temporal gap(s) exceeding {tcfg.gap_multiplier}x "
                                f"the median sampling interval ({med_dt:.1f}s)."
                            ),
                            affected_columns=[time_col] if time_col else [],
                            metrics={"gap_count": gap_count, "median_interval_sec": round(med_dt, 2)},
                            recommendation="Reindex onto a regular frequency and explicitly impute or mask missing intervals.",
                        )
                    )

        # 2. Trend, Seasonality, and Autocorrelation on numeric columns (prefer target first)
        num_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=True)
        seasonal_cols: Dict[str, Dict[str, Any]] = {}
        strong_trend_cols: Dict[str, float] = {}
        high_acf_cols: Dict[str, float] = {}

        for col in num_cols[:10]:
            s = safe_numeric_series(ordered[col])
            if len(s) < 20 or s.std() <= 1e-12:
                continue
            arr = s.to_numpy(dtype=np.float64)

            # Monotonic trend check
            t_idx = np.arange(len(arr), dtype=np.float64)
            rho, p_val = stats.spearmanr(t_idx, arr)
            if p_val < 0.01 and abs(rho) >= tcfg.trend_corr_threshold:
                strong_trend_cols[col] = round(float(rho), 4)

            # Autocorrelation & periodicity/seasonality
            acf_vals = _acf_series(arr, max_lag=tcfg.max_acf_lag)
            if acf_vals:
                if abs(acf_vals[0]) >= 0.85:
                    high_acf_cols[col] = round(float(acf_vals[0]), 4)
                if len(acf_vals) >= 4:
                    # Look for periodic peaks at lag >= 2
                    sub_acf = acf_vals[1:]
                    peak_idx = int(np.argmax(sub_acf))
                    peak_val = float(sub_acf[peak_idx])
                    if peak_val >= tcfg.seasonality_strength_threshold:
                        seasonal_cols[col] = {"dominant_period_lag": peak_idx + 2, "acf_peak": round(peak_val, 4)}

        if strong_trend_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="NON_STATIONARY_TREND",
                    severity=Severity.INFO,
                    title="Strong monotonic temporal trend detected",
                    description=f"{len(strong_trend_cols)} series exhibit strong monotonic drift over time (|Spearman rho| >= {tcfg.trend_corr_threshold}).",
                    affected_columns=list(strong_trend_cols.keys()),
                    metrics=strong_trend_cols,
                    recommendation="Difference the series, detrend, or use tree/lag features resilient to extrapolation.",
                )
            )

        if high_acf_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="HIGH_AUTOCORRELATION",
                    severity=Severity.INFO,
                    title="High lag-1 autocorrelation (non-i.i.d. persistence)",
                    description=f"{len(high_acf_cols)} series have lag-1 ACF >= 0.85.",
                    affected_columns=list(high_acf_cols.keys()),
                    metrics=high_acf_cols,
                    recommendation="Avoid standard random k-fold CV; use TimeSeriesSplit / blocked CV with purge gaps.",
                )
            )

        if seasonal_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="SEASONALITY_DETECTED",
                    severity=Severity.INFO,
                    title="Periodic / seasonal pattern detected",
                    description=f"Detected recurring seasonal cycles in {len(seasonal_cols)} series.",
                    affected_columns=list(seasonal_cols.keys()),
                    metrics=seasonal_cols,
                    recommendation="Include seasonal lags or cyclical calendar features (sin/cos encodings).",
                )
            )

        # 3. Temporal concept drift across target windows
        if bundle.target_col and bundle.target_col in ordered.columns and len(ordered) >= 40:
            tcol = bundle.target_col
            t_vals = safe_numeric_series(ordered[tcol]).to_numpy()
            if len(t_vals) >= 40:
                early, late = t_vals[: len(t_vals) // 3], t_vals[-len(t_vals) // 3 :]
                _, p_val = stats.ks_2samp(early, late)
                if p_val < 0.005:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="TEMPORAL_TARGET_CONCEPT_DRIFT",
                            severity=Severity.MEDIUM,
                            title="Target distribution shifted across time windows",
                            description=(
                                f"Target '{tcol}' distribution differs significantly between earliest and latest "
                                f"time windows (KS p={p_val:.2e})."
                            ),
                            affected_columns=[tcol],
                            metrics={"ks_pvalue": float(f"{p_val:.3e}")},
                            recommendation="Use rolling/expanding window validation and monitor recent calibration.",
                        )
                    )

        # 4. Forecasting future lookahead leakage (feature correlates suspiciously with future target y(t+1))
        if bundle.target_col and bundle.target_col in ordered.columns and len(ordered) >= 25:
            tcol = bundle.target_col
            y_series = pd.to_numeric(ordered[tcol], errors="coerce")
            y_future = y_series.shift(-1)
            lookahead_cols: Dict[str, float] = {}
            for col in bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False):
                x_s = pd.to_numeric(ordered[col], errors="coerce")
                both_cur = pd.concat([x_s, y_series], axis=1).dropna()
                both_fut = pd.concat([x_s, y_future], axis=1).dropna()
                if len(both_fut) >= 20 and both_fut.iloc[:, 0].std() > 0 and both_fut.iloc[:, 1].std() > 0:
                    r_fut = float(abs(both_fut.iloc[:, 0].corr(both_fut.iloc[:, 1])))
                    r_cur = (
                        float(abs(both_cur.iloc[:, 0].corr(both_cur.iloc[:, 1])))
                        if len(both_cur) >= 20 and both_cur.iloc[:, 0].std() > 0 and both_cur.iloc[:, 1].std() > 0
                        else 0.0
                    )
                    if r_fut >= 0.96 and r_fut > r_cur + 0.03:
                        lookahead_cols[col] = round(r_fut, 4)
            if lookahead_cols:
                issues.append(
                    Issue(
                        category=self.category,
                        code="FORECASTING_LOOKAHEAD_LEAKAGE",
                        severity=Severity.CRITICAL,
                        title="Potential future lookahead leakage in forecasting features",
                        description=(
                            f"{len(lookahead_cols)} feature(s) align more strongly with future target y(t+1) "
                            f"than current y(t)."
                        ),
                        affected_columns=list(lookahead_cols.keys()),
                        metrics=lookahead_cols,
                        recommendation="Verify lag alignment (shift features by +1 or more) so future targets never leak.",
                    )
                )

        score = compute_category_score(issues)
        return AnalyzerResult(
            category=self.category,
            score=score,
            issues=issues,
            summary_metrics={
                "time_column": time_col or "DatetimeIndex",
                "gap_count": gap_count,
                "seasonal_series": len(seasonal_cols),
                "trending_series": len(strong_trend_cols),
            },
        )
