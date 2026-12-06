"""Advanced statistical validation: normality tests, confidence intervals, correlations, entropy, and hypothesis tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .analyzers.base import safe_numeric_series
from .ingest import build_bundle
from .types import ColumnRole, DatasetBundle


@dataclass
class StatisticalValidationReport:
    """Results of parametric/non-parametric statistical validation tests."""

    normality_tests: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    confidence_intervals: Dict[str, Dict[str, float]] = field(default_factory=dict)
    entropy_bits: Dict[str, float] = field(default_factory=dict)
    target_hypothesis_tests: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    significant_correlations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "normality_tests": self.normality_tests,
            "confidence_intervals": self.confidence_intervals,
            "entropy_bits": self.entropy_bits,
            "target_hypothesis_tests": self.target_hypothesis_tests,
            "significant_correlations": self.significant_correlations,
        }


class StatisticalValidator:
    """Performs normality, CI, correlation significance, entropy, and target-group hypothesis tests."""

    def __init__(self, alpha: float = 0.05, confidence: float = 0.95, random_state: int = 42) -> None:
        self.alpha = alpha
        self.confidence = confidence
        self.random_state = random_state

    def validate(self, data: Any, target: Optional[str] = None) -> StatisticalValidationReport:
        bundle = data if isinstance(data, DatasetBundle) else build_bundle(data, target=target)
        df = bundle.df
        report = StatisticalValidationReport()

        num_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=True)
        for col in num_cols:
            clean = safe_numeric_series(df[col])
            if len(clean) < 8 or clean.std() <= 1e-12:
                continue
            arr = clean.to_numpy(dtype=np.float64)

            # Normality test: Shapiro-Wilk for <=5000, D'Agostino-Pearson for larger samples
            if len(arr) <= 5000:
                stat, p_val = stats.shapiro(arr)
                test_name = "shapiro_wilk"
            else:
                stat, p_val = stats.normaltest(arr)
                test_name = "dagostino_pearson"
            report.normality_tests[col] = {
                "test": test_name,
                "statistic": round(float(stat), 4),
                "p_value": float(f"{p_val:.4e}"),
                "is_normal": bool(p_val >= self.alpha),
            }

            # Confidence interval for the mean (t-interval)
            mean_v = float(np.mean(arr))
            se = float(stats.sem(arr))
            ci_low, ci_high = stats.t.interval(self.confidence, df=len(arr) - 1, loc=mean_v, scale=se)
            report.confidence_intervals[col] = {
                "mean": round(mean_v, 4),
                "ci_low": round(float(ci_low), 4),
                "ci_high": round(float(ci_high), 4),
                "confidence": self.confidence,
            }

        # Entropy for discrete/categorical & discretized numeric columns
        for col, cs in bundle.schema.items():
            if cs.role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN):
                vc = df[col].dropna().astype(str).value_counts(normalize=True).to_numpy()
                if len(vc) > 0:
                    ent = float(-np.sum(vc * np.log2(np.clip(vc, 1e-12, None))))
                    report.entropy_bits[col] = round(ent, 4)

        # Pairwise significant correlations among numeric columns
        active_num = [c for c in num_cols[:25] if len(safe_numeric_series(df[c])) >= 10]
        for i in range(len(active_num)):
            for j in range(i + 1, len(active_num)):
                c1, c2 = active_num[i], active_num[j]
                both = pd.concat(
                    [pd.to_numeric(df[c1], errors="coerce"), pd.to_numeric(df[c2], errors="coerce")], axis=1
                ).dropna()
                if len(both) < 10 or both.iloc[:, 0].std() == 0 or both.iloc[:, 1].std() == 0:
                    continue
                pr, pp = stats.pearsonr(both.iloc[:, 0], both.iloc[:, 1])
                sr, sp = stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])
                if pp < self.alpha or sp < self.alpha:
                    report.significant_correlations.append(
                        {
                            "col_a": c1,
                            "col_b": c2,
                            "pearson_r": round(float(pr), 4),
                            "pearson_p": float(f"{pp:.3e}"),
                            "spearman_r": round(float(sr), 4),
                            "spearman_p": float(f"{sp:.3e}"),
                        }
                    )

        # Target-group hypothesis tests (for categorical/binary target vs numeric features)
        tcol = target or bundle.target_col
        if tcol and tcol in df.columns:
            y = df[tcol]
            n_classes = y.dropna().nunique()
            if 2 <= n_classes <= 10:
                for col in bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False):
                    sub = pd.DataFrame(
                        {"x": pd.to_numeric(df[col], errors="coerce"), "y": y}
                    ).dropna()
                    groups = [g["x"].to_numpy(dtype=np.float64) for _, g in sub.groupby("y") if len(g) >= 5]
                    if len(groups) < 2:
                        continue
                    try:
                        if len(groups) == 2:
                            stat, p_val = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
                            t_name = "mann_whitney_u"
                        else:
                            stat, p_val = stats.kruskal(*groups)
                            t_name = "kruskal_wallis"
                        report.target_hypothesis_tests[col] = {
                            "test": t_name,
                            "statistic": round(float(stat), 4),
                            "p_value": float(f"{p_val:.4e}"),
                            "significant_at_alpha": bool(p_val < self.alpha),
                        }
                    except Exception:
                        pass

        return report


def validate_statistics(data: Any, target: Optional[str] = None, **kwargs: Any) -> StatisticalValidationReport:
    """Convenience wrapper for statistical validation."""
    return StatisticalValidator(**kwargs).validate(data, target=target)
