"""Automated dataset profiling system: statistical summaries, column health scores, dtype recommendations, and insights."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .analyzers.base import safe_numeric_series
from .ingest import build_bundle
from .types import ColumnRole, DatasetBundle


@dataclass
class ColumnProfile:
    """Comprehensive statistical and health profile for a single column."""

    name: str
    role: str
    dtype: str
    count: int
    missing_count: int
    missing_rate: float
    n_unique: int
    unique_rate: float
    health_score: float
    recommended_dtype: str
    statistics: Dict[str, Any] = field(default_factory=dict)
    top_values: List[Dict[str, Any]] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "count": self.count,
            "missing_count": self.missing_count,
            "missing_rate": round(self.missing_rate, 4),
            "n_unique": self.n_unique,
            "unique_rate": round(self.unique_rate, 4),
            "health_score": round(self.health_score, 2),
            "recommended_dtype": self.recommended_dtype,
            "statistics": self.statistics,
            "top_values": self.top_values,
            "insights": self.insights,
        }


@dataclass
class DatasetProfile:
    """Complete dataset-level and column-level profile."""

    source_name: str
    modality: str
    n_rows: int
    n_cols: int
    memory_mb: float
    overall_health_score: float
    columns: Dict[str, ColumnProfile]
    dataset_insights: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_name": self.source_name,
            "modality": self.modality,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "memory_mb": round(self.memory_mb, 3),
            "overall_health_score": round(self.overall_health_score, 2),
            "dataset_insights": self.dataset_insights,
            "columns": {k: v.to_dict() for k, v in self.columns.items()},
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Dataset Profile: `{self.source_name}`",
            "",
            f"- **Modality:** `{self.modality}`",
            f"- **Shape:** {self.n_rows:,} rows x {self.n_cols} columns ({self.memory_mb:.2f} MB)",
            f"- **Overall Feature Health:** **{self.overall_health_score:.1f}/100**",
            "",
            "## Column Profiles",
            "",
            "| Column | Role | Dtype | Recommended | Missing | Unique | Health | Key Insights |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
        for col, cp in self.columns.items():
            ins = "; ".join(cp.insights[:2]) if cp.insights else "Healthy"
            lines.append(
                f"| `{col}` | {cp.role} | `{cp.dtype}` | `{cp.recommended_dtype}` | "
                f"{cp.missing_rate:.1%} | {cp.n_unique} | {cp.health_score:.1f} | {ins} |"
            )
        return "\n".join(lines)


def _shannon_entropy(series: pd.Series) -> float:
    vc = series.dropna().value_counts(normalize=True)
    if vc.empty:
        return 0.0
    probs = vc.to_numpy(dtype=np.float64)
    return float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, None))))


class DatasetProfiler:
    """Generates automated statistical summaries, column health scores, and recommendations."""

    def profile(self, data: Any, target: Optional[str] = None, time_col: Optional[str] = None) -> DatasetProfile:
        bundle = data if isinstance(data, DatasetBundle) else build_bundle(data, target=target, time_col=time_col)
        df = bundle.df
        n_rows = len(df)
        mem_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024)) if not df.empty else 0.0

        col_profiles: Dict[str, ColumnProfile] = {}
        dataset_insights: List[str] = []

        for col_name, cs in bundle.schema.items():
            series = df[col_name]
            non_null = series.dropna()
            valid_count = len(non_null)
            unique_rate = cs.n_unique / max(valid_count, 1)
            health = 100.0
            insights: List[str] = []
            stats_dict: Dict[str, Any] = {}
            top_vals: List[Dict[str, Any]] = []
            rec_dtype = cs.dtype

            if cs.missing_rate > 0:
                health -= min(45.0, cs.missing_rate * 80.0)
                if cs.missing_rate >= 0.30:
                    insights.append(f"High missingness ({cs.missing_rate:.1%}); consider dropping or missingness indicator.")
                elif cs.missing_rate >= 0.05:
                    insights.append(f"Moderate missingness ({cs.missing_rate:.1%}); impute before linear/NN modeling.")

            if cs.role == ColumnRole.CONSTANT:
                health -= 35.0
                insights.append("Zero-variance constant column; drop prior to modeling.")

            if cs.role == ColumnRole.NUMERIC:
                clean = safe_numeric_series(series)
                if not clean.empty:
                    arr = clean.to_numpy(dtype=np.float64)
                    q5, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
                    iqr = q75 - q25
                    mean_v = float(np.mean(arr))
                    std_v = float(np.std(arr))
                    skew_v = float(clean.skew()) if len(clean) >= 3 and std_v > 0 else 0.0
                    kurt_v = float(clean.kurt()) if len(clean) >= 4 and std_v > 0 else 0.0
                    zero_rate = float((arr == 0).mean())
                    n_inf = int(np.isinf(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)).sum())

                    stats_dict = {
                        "mean": round(mean_v, 4),
                        "std": round(std_v, 4),
                        "min": round(float(np.min(arr)), 4),
                        "p5": round(float(q5), 4),
                        "p25": round(float(q25), 4),
                        "median": round(float(q50), 4),
                        "p75": round(float(q75), 4),
                        "p95": round(float(q95), 4),
                        "max": round(float(np.max(arr)), 4),
                        "iqr": round(float(iqr), 4),
                        "skewness": round(skew_v, 4),
                        "kurtosis": round(kurt_v, 4),
                        "zero_rate": round(zero_rate, 4),
                        "inf_count": n_inf,
                    }
                    if n_inf > 0:
                        health -= 20.0
                        insights.append(f"Contains {n_inf} infinite values; replace with NaN or clip.")
                    if abs(skew_v) >= 2.0:
                        health -= 5.0
                        insights.append(f"Skewed distribution (skew={skew_v:.2f}); consider log1p or quantile transform.")
                    if zero_rate >= 0.80:
                        insights.append(f"Zero-inflated ({zero_rate:.1%} zeros).")
                    if pd.api.types.is_float_dtype(series) and np.all(np.mod(arr, 1) == 0):
                        rec_dtype = "Int64" if cs.missing_count > 0 else "int64"
                        insights.append("Float column stores integer-only values; downcast to integer dtype.")
                    elif pd.api.types.is_float_dtype(series) and series.dtype == np.float64:
                        rec_dtype = "float32 (memory-opt)"

            elif cs.role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN):
                ent = _shannon_entropy(series) if cs.role != ColumnRole.ARRAY else 0.0
                stats_dict = {"entropy_bits": round(ent, 4)}
                try:
                    vc = non_null.astype(str).value_counts().head(5)
                    top_vals = [
                        {"value": str(k), "count": int(v), "rate": round(float(v / max(valid_count, 1)), 4)}
                        for k, v in vc.items()
                    ]
                    str_s = non_null.astype(str)
                    if str_s.str.strip().str.lower().nunique() < str_s.nunique():
                        health -= 12.0
                        insights.append("Casing or whitespace variants collapse categories; normalize strings.")
                except TypeError:
                    pass
                if cs.role == ColumnRole.CATEGORICAL and cs.n_unique < 50 and cs.dtype == "object":
                    rec_dtype = "category"
                elif cs.role == ColumnRole.BOOLEAN:
                    rec_dtype = "bool"

            elif cs.role == ColumnRole.TEXT:
                s_str = non_null.astype(str)
                lengths = s_str.str.len()
                words = s_str.str.split().str.len()
                stats_dict = {
                    "avg_char_len": round(float(lengths.mean()), 2) if not lengths.empty else 0.0,
                    "max_char_len": int(lengths.max()) if not lengths.empty else 0,
                    "avg_word_count": round(float(words.mean()), 2) if not words.empty else 0.0,
                }
                rec_dtype = "string"
                if not lengths.empty and float((lengths < 3).mean()) > 0.05:
                    health -= 10.0
                    insights.append("Contains >5% very short/blank strings.")

            elif cs.role == ColumnRole.DATETIME:
                parsed = pd.to_datetime(non_null, errors="coerce").dropna()
                if not parsed.empty:
                    stats_dict = {
                        "min_date": str(parsed.min()),
                        "max_date": str(parsed.max()),
                        "span_days": round(float((parsed.max() - parsed.min()).total_seconds() / 86400.0), 2),
                    }
                if cs.dtype == "object":
                    rec_dtype = "datetime64[ns]"
                    insights.append("Timestamp stored as object string; parse to datetime64[ns].")

            elif cs.role == ColumnRole.IDENTIFIER:
                insights.append("Identifier-like column; exclude from model features to prevent memorization.")

            health = max(0.0, min(100.0, health))
            col_profiles[col_name] = ColumnProfile(
                name=col_name,
                role=cs.role.value,
                dtype=cs.dtype,
                count=valid_count,
                missing_count=cs.missing_count,
                missing_rate=cs.missing_rate,
                n_unique=cs.n_unique,
                unique_rate=unique_rate,
                health_score=health,
                recommended_dtype=rec_dtype,
                statistics=stats_dict,
                top_values=top_vals,
                insights=insights,
            )

        overall_health = (
            float(np.mean([cp.health_score for cp in col_profiles.values()])) if col_profiles else 0.0
        )

        # Dataset-level insights
        dup_rate = float(df.duplicated().mean()) if n_rows > 0 and all(cs.role != ColumnRole.ARRAY for cs in bundle.schema.values()) else 0.0
        if dup_rate > 0.01:
            dataset_insights.append(f"{dup_rate:.1%} exact duplicate rows present.")
        n_const = sum(1 for cp in col_profiles.values() if cp.role == ColumnRole.CONSTANT.value)
        if n_const > 0:
            dataset_insights.append(f"{n_const} zero-variance constant column(s) can be safely dropped.")
        if mem_mb > 100:
            dataset_insights.append(f"Memory footprint is {mem_mb:.1f} MB; consider chunked/Polars processing or downcasting.")

        return DatasetProfile(
            source_name=bundle.source_name,
            modality=bundle.modality.value,
            n_rows=n_rows,
            n_cols=len(df.columns),
            memory_mb=mem_mb,
            overall_health_score=overall_health,
            columns=col_profiles,
            dataset_insights=dataset_insights,
        )


def profile_dataset(
    data: Any, target: Optional[str] = None, time_col: Optional[str] = None
) -> DatasetProfile:
    """Convenience function to profile any supported dataset."""
    return DatasetProfiler().profile(data, target=target, time_col=time_col)
