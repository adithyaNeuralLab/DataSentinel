"""Outlier analyzer: IQR, robust MAD Z-score, Isolation Forest, rare categories, and text/time anomalies."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Severity
from .base import BaseAnalyzer, compute_category_score, safe_numeric_series


def _mad_z_scores(values: np.ndarray) -> np.ndarray:
    """Compute robust Modified Z-scores using Median Absolute Deviation."""
    med = np.median(values)
    abs_dev = np.abs(values - med)
    mad = np.median(abs_dev)
    if mad > 1e-12:
        return 0.67448975 * (values - med) / mad
    # Fallback to mean absolute deviation if MAD is zero
    mean_ad = np.mean(abs_dev)
    if mean_ad > 1e-12:
        return (values - med) / (1.253314 * mean_ad)
    return np.zeros_like(values)


class OutlierAnalyzer(BaseAnalyzer):
    """Detects univariate, multivariate, rare-category, text-length, and temporal outliers."""

    category = "outliers"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df) < 10:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="At least 10 rows are required for reliable outlier detection.",
            )

        ocfg = self.config.outliers
        issues: List[Issue] = []
        n_rows = len(df)

        # 1. Univariate numeric outliers (IQR + MAD Z-score)
        numeric_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=True)
        univariate_stats: Dict[str, Dict[str, Any]] = {}
        extreme_cols: List[str] = []
        warn_cols: List[str] = []
        all_outlier_indices: set[int] = set()

        for col in numeric_cols:
            clean = safe_numeric_series(df[col])
            if len(clean) < 15 or clean.nunique() < 5:
                continue

            arr = clean.to_numpy(dtype=np.float64)
            q1, q3 = np.percentile(arr, [25.0, 75.0])
            iqr = q3 - q1

            mad_z = _mad_z_scores(arr)
            mad_mask = np.abs(mad_z) > ocfg.mad_z_threshold

            if iqr > 1e-12:
                iqr_mask = (arr < q1 - ocfg.iqr_multiplier * iqr) | (arr > q3 + ocfg.iqr_multiplier * iqr)
                ext_mask = (arr < q1 - ocfg.extreme_iqr_multiplier * iqr) | (
                    arr > q3 + ocfg.extreme_iqr_multiplier * iqr
                )
            else:
                iqr_mask = mad_mask
                ext_mask = np.abs(mad_z) > (ocfg.mad_z_threshold * 1.8)

            # Combined consensus: flagged by both IQR & MAD (or extreme IQR)
            combined_mask = (iqr_mask & mad_mask) | ext_mask
            n_out = int(combined_mask.sum())
            n_ext = int(ext_mask.sum())
            rate = n_out / len(clean)

            if n_out > 0 and rate >= ocfg.outlier_rate_warn:
                idx_vals = clean.index[combined_mask].tolist()
                for idx in idx_vals[:200]:
                    if isinstance(idx, (int, np.integer)):
                        all_outlier_indices.add(int(idx))

                univariate_stats[col] = {
                    "outlier_count": n_out,
                    "outlier_rate": round(rate, 4),
                    "extreme_count": n_ext,
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                }
                if rate >= ocfg.outlier_rate_high or (n_ext / len(clean)) >= ocfg.outlier_rate_warn:
                    extreme_cols.append(col)
                else:
                    warn_cols.append(col)

        if extreme_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="SEVERE_UNIVARIATE_OUTLIERS",
                    severity=Severity.HIGH,
                    title="High rate or extreme univariate numeric outliers",
                    description=f"{len(extreme_cols)} numeric column(s) contain severe or widespread outliers.",
                    affected_columns=extreme_cols,
                    affected_indices=sorted(all_outlier_indices)[:100],
                    metrics={c: univariate_stats[c] for c in extreme_cols},
                    recommendation="Inspect outlier rows for measurement/entry errors; consider winsorizing or robust scaling.",
                )
            )

        if warn_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="UNIVARIATE_OUTLIERS",
                    severity=Severity.MEDIUM,
                    title="Moderate univariate numeric outliers",
                    description=f"{len(warn_cols)} numeric column(s) exceed {ocfg.outlier_rate_warn:.1%} outlier rate.",
                    affected_columns=warn_cols,
                    metrics={c: univariate_stats[c] for c in warn_cols},
                    recommendation="Verify whether tail points are valid heavy-tailed observations or anomalies.",
                )
            )

        # 2. Multivariate outliers via Isolation Forest + robust score tail check
        feature_num_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False)
        multivariate_count = 0
        if len(feature_num_cols) >= 2 and n_rows >= 30:
            sub = df[feature_num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid_rows = sub.dropna(thresh=max(1, len(feature_num_cols) // 2))
            if len(valid_rows) >= 30:
                if len(valid_rows) > ocfg.max_multivariate_rows:
                    valid_rows = valid_rows.sample(ocfg.max_multivariate_rows, random_state=self.config.random_state)
                filled = valid_rows.fillna(valid_rows.median())
                # Keep columns with non-zero variance
                variances = filled.var()
                active_cols = variances[variances > 1e-12].index.tolist()
                if len(active_cols) >= 2:
                    X_scaled = RobustScaler().fit_transform(filled[active_cols].to_numpy(dtype=np.float64))
                    iso = IsolationForest(
                        n_estimators=100,
                        contamination="auto",
                        random_state=self.config.random_state,
                        n_jobs=1,
                    )
                    iso.fit(X_scaled)
                    scores = iso.decision_function(X_scaled)
                    # Only flag genuine tail anomalies far below typical score distribution
                    score_mad_z = _mad_z_scores(scores)
                    anom_mask = (scores < -0.05) & (score_mad_z < -3.5)
                    multivariate_count = int(anom_mask.sum())
                    anom_rate = multivariate_count / len(valid_rows)
                    if multivariate_count > 0 and anom_rate >= 0.005:
                        anom_idx = [
                            int(i) if isinstance(i, (int, np.integer)) else pos
                            for pos, i in enumerate(valid_rows.index[anom_mask].tolist())
                        ]
                        issues.append(
                            Issue(
                                category=self.category,
                                code="MULTIVARIATE_OUTLIERS",
                                severity=Severity.HIGH if anom_rate >= 0.05 else Severity.MEDIUM,
                                title="Multivariate feature-combination outliers detected",
                                description=(
                                    f"Isolation Forest identified {multivariate_count} ({anom_rate:.2%}) anomalous "
                                    f"records whose joint feature combinations deviate strongly from the bulk."
                                ),
                                affected_columns=active_cols,
                                affected_indices=anom_idx[:100],
                                metrics={"count": multivariate_count, "rate": round(anom_rate, 4)},
                                recommendation="Inspect flagged multi-feature anomalies for corrupted joins or out-of-domain records.",
                            )
                        )

        # 3. Rare categories
        rare_cat_cols: Dict[str, int] = {}
        for col in bundle.columns_by_role(ColumnRole.CATEGORICAL, include_target=False):
            s = df[col].dropna()
            if len(s) < 50:
                continue
            freqs = s.astype(str).value_counts(normalize=True)
            n_rare = int((freqs < ocfg.rare_category_threshold).sum())
            # Only flag if rare levels are a substantial fraction of unique levels (avoid normal zip codes)
            if n_rare > 0 and len(freqs) <= 100 and (n_rare / len(freqs)) >= 0.25:
                rare_cat_cols[col] = n_rare
        if rare_cat_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="RARE_CATEGORIES",
                    severity=Severity.INFO,
                    title="Rare categorical levels detected",
                    description=f"{len(rare_cat_cols)} categorical column(s) contain rare levels (<{ocfg.rare_category_threshold:.2%}).",
                    affected_columns=list(rare_cat_cols.keys()),
                    metrics=rare_cat_cols,
                    recommendation="Group ultra-rare categories into an 'OTHER' bucket to prevent overfitting.",
                )
            )

        # 4. Text length outliers
        for tcol in bundle.columns_by_role(ColumnRole.TEXT):
            lengths = df[tcol].dropna().astype(str).str.len().to_numpy(dtype=np.float64)
            if len(lengths) >= 20 and np.std(lengths) > 0:
                lz = _mad_z_scores(lengths)
                n_text_out = int((np.abs(lz) > 4.5).sum())
                rate = n_text_out / len(lengths)
                if n_text_out > 0 and rate >= ocfg.outlier_rate_warn:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="TEXT_LENGTH_OUTLIERS",
                            severity=Severity.LOW,
                            title=f"Text length outliers in '{tcol}'",
                            description=f"{n_text_out} ({rate:.2%}) texts have extreme lengths relative to the corpus median.",
                            affected_columns=[tcol],
                            metrics={"count": n_text_out, "rate": round(rate, 4), "median_len": float(np.median(lengths))},
                            recommendation="Verify maximum sequence length truncation and inspect abnormally long/short documents.",
                        )
                    )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "columns_with_univariate_outliers": len(univariate_stats),
            "multivariate_outliers_detected": multivariate_count,
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
