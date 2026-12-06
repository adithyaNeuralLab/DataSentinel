"""Integrations with Scikit-learn, PyTorch, TensorFlow, HuggingFace, MLflow, Jupyter, Kaggle, Great Expectations, Pandera, Evidently, and whylogs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import SentinelConfig
from .report import ReliabilityReport
from .rules import RuleSuite
from .sentinel import analyze
from .types import ColumnRole


class DataSentinelSklearnValidator(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that validates feature matrices inside Pipelines."""

    def __init__(
        self,
        min_score: float = 70.0,
        raise_on_fail: bool = False,
        target_name: str = "target",
    ) -> None:
        self.min_score = min_score
        self.raise_on_fail = raise_on_fail
        self.target_name = target_name
        self.last_report_: Optional[ReliabilityReport] = None

    def fit(self, X: Any, y: Any = None) -> "DataSentinelSklearnValidator":
        data = (X, y) if y is not None else X
        target = self.target_name if y is not None else None
        self.last_report_ = analyze(data, target=target)
        if self.raise_on_fail and not self.last_report_.is_reliable(threshold=self.min_score):
            raise ValueError(
                f"Dataset failed DataSentinel check: score={self.last_report_.overall_score:.1f} < {self.min_score}"
            )
        return self

    def transform(self, X: Any) -> Any:
        return X


def validate_pytorch_dataset(dataset: Any, **kwargs: Any) -> ReliabilityReport:
    """Validate a PyTorch Dataset or DataLoader."""
    return analyze(dataset, **kwargs)


def validate_tensorflow_dataset(tf_dataset: Any, max_batches: int = 500, **kwargs: Any) -> ReliabilityReport:
    """Validate a tf.data.Dataset by materializing up to `max_batches` records."""
    rows: List[Any] = []
    for idx, item in enumerate(tf_dataset):
        if idx >= max_batches:
            break
        if isinstance(item, tuple) and len(item) == 2:
            x_val = item[0].numpy() if hasattr(item[0], "numpy") else np.asarray(item[0])
            y_val = item[1].numpy() if hasattr(item[1], "numpy") else np.asarray(item[1])
            rows.append((x_val, y_val))
        else:
            rows.append(item.numpy() if hasattr(item, "numpy") else item)
    if rows and isinstance(rows[0], tuple):
        xs = np.concatenate([np.atleast_2d(r[0]) for r in rows], axis=0)
        ys = np.concatenate([np.atleast_1d(r[1]) for r in rows], axis=0)
        return analyze((xs, ys), target="target", **kwargs)
    return analyze(rows, **kwargs)


def validate_hf_dataset(hf_dataset: Any, **kwargs: Any) -> ReliabilityReport:
    """Validate a HuggingFace Dataset or DatasetDict."""
    return analyze(hf_dataset, **kwargs)


def log_report_to_mlflow(
    report: ReliabilityReport, prefix: str = "datasentinel"
) -> Dict[str, Any]:
    """Log reliability scores and artifacts to MLflow if active/installed; returns logged payload."""
    metrics: Dict[str, float] = {
        f"{prefix}_overall_score": float(report.overall_score),
        f"{prefix}_issue_count": float(len(report.issues)),
    }
    for cat, res in report.results.items():
        if not res.skipped:
            metrics[f"{prefix}_{cat}_score"] = float(res.score)
    for dim, val in getattr(report, "quality_dimensions", {}).items():
        metrics[f"{prefix}_dim_{dim}"] = float(val)

    try:
        import mlflow  # type: ignore

        mlflow.log_metrics(metrics)
        mlflow.log_dict(report.to_dict(), f"{prefix}_report.json")
        logged = True
    except Exception:
        logged = False

    return {"mlflow_logged": logged, "metrics": metrics}


def display_in_notebook(report: ReliabilityReport) -> Any:
    """Render report as interactive HTML inside Jupyter / Kaggle notebooks."""
    try:
        from IPython.display import HTML, display  # type: ignore

        html_obj = HTML(report.to_html())
        display(html_obj)
        return html_obj
    except ImportError:
        return report.summary()


# ---------------------------------------------------------------------------
# Ecosystem Interoperability: Great Expectations, Pandera, Evidently, whylogs
# ---------------------------------------------------------------------------


def to_great_expectations_suite(report: ReliabilityReport, suite_name: str = "datasentinel_suite") -> Dict[str, Any]:
    """Export an inferred Great Expectations expectation suite JSON dictionary."""
    expectations: List[Dict[str, Any]] = []
    df = report.bundle.df
    for col, cs in report.bundle.schema.items():
        expectations.append(
            {"expectation_type": "expect_column_to_exist", "kwargs": {"column": col}}
        )
        if cs.missing_rate == 0.0:
            expectations.append(
                {"expectation_type": "expect_column_values_to_not_be_null", "kwargs": {"column": col}}
            )
        if cs.role == ColumnRole.NUMERIC and col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if not s.empty:
                expectations.append(
                    {
                        "expectation_type": "expect_column_values_to_be_between",
                        "kwargs": {
                            "column": col,
                            "min_value": float(s.min()),
                            "max_value": float(s.max()),
                        },
                    }
                )
        elif cs.role == ColumnRole.CATEGORICAL and cs.n_unique <= 30 and col in df.columns:
            vals = sorted(df[col].dropna().astype(str).unique().tolist())
            expectations.append(
                {
                    "expectation_type": "expect_column_values_to_be_in_set",
                    "kwargs": {"column": col, "value_set": vals},
                }
            )
    return {"expectation_suite_name": suite_name, "expectations": expectations}


def to_pandera_schema_spec(report: ReliabilityReport) -> Dict[str, Any]:
    """Export a Pandera-compatible schema dictionary (or DataFrameSchema if pandera is installed)."""
    columns_spec: Dict[str, Dict[str, Any]] = {}
    df = report.bundle.df
    for col, cs in report.bundle.schema.items():
        col_entry: Dict[str, Any] = {
            "dtype": cs.dtype,
            "nullable": cs.missing_count > 0,
            "checks": [],
        }
        if cs.role == ColumnRole.NUMERIC and col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if not s.empty:
                col_entry["checks"].append({"in_range": {"min_value": float(s.min()), "max_value": float(s.max())}})
        columns_spec[col] = col_entry

    try:
        import pandera as pa  # type: ignore

        pa_cols = {
            col: pa.Column(nullable=spec["nullable"], required=True)
            for col, spec in columns_spec.items()
        }
        return {"schema_dict": columns_spec, "pandera_schema": pa.DataFrameSchema(pa_cols)}
    except ImportError:
        return {"schema_dict": columns_spec, "pandera_schema": None}


def from_pandera_schema(schema: Any) -> RuleSuite:
    """Convert a Pandera DataFrameSchema (or schema_dict) into a DataSentinel RuleSuite."""
    suite = RuleSuite()
    cols = getattr(schema, "columns", None) or schema.get("schema_dict", {})
    if cols:
        suite.required_columns(list(cols.keys()))
        for col, spec in cols.items():
            nullable = getattr(spec, "nullable", spec.get("nullable", True) if isinstance(spec, dict) else True)
            if not nullable:
                suite.not_null(col)
    return suite


def to_evidently_summary(report: ReliabilityReport) -> Dict[str, Any]:
    """Export drift and data-quality metrics in an Evidently-compatible summary structure."""
    shift_res = report.results.get("shift")
    qual_res = report.results.get("quality")
    return {
        "suite": "DataSentinel-EvidentlyBridge",
        "dataset_drift": bool(shift_res and any("SHIFT" in i.code for i in shift_res.issues)),
        "drift_metrics": shift_res.summary_metrics if shift_res else {},
        "quality_metrics": qual_res.summary_metrics if qual_res else {},
        "overall_score": report.overall_score,
    }


def to_whylogs_summary(report: ReliabilityReport) -> Dict[str, Any]:
    """Export column-level profile metrics in a whylogs-compatible statistical profile format."""
    df = report.bundle.df
    columns_profile: Dict[str, Any] = {}
    for col, cs in report.bundle.schema.items():
        entry: Dict[str, Any] = {
            "counts/n": len(df),
            "counts/null": cs.missing_count,
            "cardinality/est": cs.n_unique,
            "types/inferred": cs.role.value,
        }
        if cs.role == ColumnRole.NUMERIC and col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if not s.empty:
                entry["distribution/mean"] = float(s.mean())
                entry["distribution/stddev"] = float(s.std())
                entry["distribution/min"] = float(s.min())
                entry["distribution/max"] = float(s.max())
        columns_profile[col] = entry
    return {"dataset": report.bundle.source_name, "columns": columns_profile}
