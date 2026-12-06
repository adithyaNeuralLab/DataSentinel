"""Data quality analyzer: missingness, sentinels, constants, skew, text & image health."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Modality, Severity
from .base import BaseAnalyzer, compute_category_score, safe_numeric_series

SENTINEL_STRINGS = {"na", "n/a", "null", "none", "nan", "?", "-", "--", "unknown", "missing", "undefined", ""}
SENTINEL_NUMBERS = {-999, -9999, -99999, 999999, 9999999, -1e9, 1e9}
MOJIBAKE_RE = re.compile(r"(?:Ã.|â€|ï¿½|\ufffd|[\x00-\x08\x0b\x0c\x0e-\x1f])")


class DataQualityAnalyzer(BaseAnalyzer):
    """Evaluates structural completeness, missingness, variance, and modality-specific quality."""

    category = "quality"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df.columns) == 0:
            issue = Issue(
                category=self.category,
                code="EMPTY_DATASET",
                severity=Severity.CRITICAL,
                title="Dataset is empty",
                description=f"Dataset has {len(df)} rows and {len(df.columns)} columns.",
                recommendation="Verify data source path or loading pipeline before modeling.",
            )
            return AnalyzerResult(category=self.category, score=0.0, issues=[issue], summary_metrics={"n_rows": len(df)})

        qcfg = self.config.quality
        issues: List[Issue] = []
        n_rows, n_cols = df.shape

        # 1. Overall and per-column missingness
        total_cells = n_rows * n_cols
        total_missing = int(df.isna().sum().sum())
        overall_missing_rate = total_missing / total_cells if total_cells > 0 else 0.0

        empty_rows = df.index[df.isna().all(axis=1)].tolist()
        if empty_rows:
            issues.append(
                Issue(
                    category=self.category,
                    code="EMPTY_ROWS",
                    severity=Severity.HIGH if len(empty_rows) / n_rows > 0.01 else Severity.MEDIUM,
                    title="Completely empty rows detected",
                    description=f"{len(empty_rows)} rows ({len(empty_rows)/n_rows:.2%}) have all missing values.",
                    affected_indices=[int(i) if isinstance(i, (int, np.integer)) else idx for idx, i in enumerate(empty_rows)],
                    metrics={"count": len(empty_rows), "rate": round(len(empty_rows) / n_rows, 4)},
                    recommendation="Drop all-NaN rows and inspect upstream ingestion for blank lines or failed joins.",
                )
            )

        high_missing_cols: List[str] = []
        warn_missing_cols: List[str] = []
        for col_name, cs in bundle.schema.items():
            if cs.missing_rate >= qcfg.missing_high_rate:
                high_missing_cols.append(col_name)
            elif cs.missing_rate >= qcfg.missing_warn_rate:
                warn_missing_cols.append(col_name)

        if high_missing_cols:
            worst = max(bundle.schema[c].missing_rate for c in high_missing_cols)
            issues.append(
                Issue(
                    category=self.category,
                    code="HIGH_MISSING_COLUMNS",
                    severity=Severity.HIGH if worst >= 0.7 else Severity.MEDIUM,
                    title="Columns with severe missingness",
                    description=(
                        f"{len(high_missing_cols)} column(s) exceed {qcfg.missing_high_rate:.0%} missing values "
                        f"(worst: {worst:.1%})."
                    ),
                    affected_columns=high_missing_cols,
                    metrics={c: round(bundle.schema[c].missing_rate, 4) for c in high_missing_cols},
                    recommendation="Consider dropping columns with >50% missingness or adding missing-indicator features.",
                )
            )
        if warn_missing_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="MODERATE_MISSING_COLUMNS",
                    severity=Severity.LOW,
                    title="Columns with moderate missingness",
                    description=(
                        f"{len(warn_missing_cols)} column(s) have between "
                        f"{qcfg.missing_warn_rate:.0%} and {qcfg.missing_high_rate:.0%} missing values."
                    ),
                    affected_columns=warn_missing_cols,
                    metrics={c: round(bundle.schema[c].missing_rate, 4) for c in warn_missing_cols},
                    recommendation="Use domain-appropriate imputation or models that handle missing values natively.",
                )
            )

        # 2. Constant and near-constant features
        constant_cols = [
            c for c, cs in bundle.schema.items() if cs.role == ColumnRole.CONSTANT and not cs.is_target
        ]
        if constant_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="CONSTANT_COLUMNS",
                    severity=Severity.MEDIUM,
                    title="Constant (zero-variance) columns detected",
                    description=f"{len(constant_cols)} column(s) contain at most one unique value and carry no signal.",
                    affected_columns=constant_cols,
                    metrics={"count": len(constant_cols)},
                    recommendation="Remove zero-variance columns before training.",
                )
            )

        near_const_cols: List[str] = []
        for col_name, cs in bundle.schema.items():
            if cs.role in (ColumnRole.CONSTANT, ColumnRole.IDENTIFIER, ColumnRole.ARRAY) or cs.is_target:
                continue
            non_null = df[col_name].dropna()
            if len(non_null) >= 20:
                try:
                    top_freq = float(non_null.value_counts(normalize=True).iloc[0])
                    if top_freq >= qcfg.near_constant_threshold:
                        near_const_cols.append(col_name)
                except TypeError:
                    pass
        if near_const_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="NEAR_CONSTANT_COLUMNS",
                    severity=Severity.LOW,
                    title="Near-constant (low-variance) columns",
                    description=f"{len(near_const_cols)} column(s) have a single value accounting for >= {qcfg.near_constant_threshold:.1%} of rows.",
                    affected_columns=near_const_cols,
                    recommendation="Verify whether rare minority values represent errors or genuine rare events.",
                )
            )

        # 3. Infinite values, sentinel placeholders, skewness, zero inflation
        inf_cols: Dict[str, int] = {}
        sentinel_cols: Dict[str, int] = {}
        skewed_cols: Dict[str, float] = {}
        zero_inflated_cols: Dict[str, float] = {}

        for col_name, cs in bundle.schema.items():
            series = df[col_name]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                num_vals = pd.to_numeric(series, errors="coerce")
                n_inf = int(np.isinf(num_vals.to_numpy(dtype=np.float64, na_value=np.nan)).sum())
                if n_inf > 0:
                    inf_cols[col_name] = n_inf

                clean = safe_numeric_series(series)
                if len(clean) >= 20:
                    if clean.std() > 0:
                        skew_val = float(clean.skew())
                        if abs(skew_val) >= qcfg.skewness_threshold:
                            skewed_cols[col_name] = round(skew_val, 3)
                    zero_rate = float((clean == 0).mean())
                    if zero_rate >= qcfg.zero_inflation_threshold and cs.role == ColumnRole.NUMERIC:
                        zero_inflated_cols[col_name] = round(zero_rate, 4)

                if qcfg.check_sentinel_values:
                    n_sent = int(clean.isin(SENTINEL_NUMBERS).sum())
                    if n_sent > 0:
                        sentinel_cols[col_name] = n_sent
            elif qcfg.check_sentinel_values and cs.role in (ColumnRole.CATEGORICAL, ColumnRole.TEXT):
                non_null_str = series.dropna().astype(str).str.strip().str.lower()
                n_sent = int(non_null_str.isin(SENTINEL_STRINGS).sum())
                if n_sent > 0:
                    sentinel_cols[col_name] = n_sent

        if inf_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="INFINITE_VALUES",
                    severity=Severity.HIGH,
                    title="Infinite (+/-inf) values present",
                    description=f"Infinite values detected in {len(inf_cols)} numeric column(s).",
                    affected_columns=list(inf_cols.keys()),
                    metrics=inf_cols,
                    recommendation="Replace +/-inf with NaN or clip values prior to scaling and model fitting.",
                )
            )

        if sentinel_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="SENTINEL_PLACEHOLDERS",
                    severity=Severity.MEDIUM,
                    title="Disguised missing / sentinel values detected",
                    description=f"Placeholder values (e.g. 'N/A', '?', '', -999) found in {len(sentinel_cols)} column(s).",
                    affected_columns=list(sentinel_cols.keys()),
                    metrics=sentinel_cols,
                    recommendation="Normalize sentinel tokens to true NaN values during preprocessing.",
                )
            )

        if skewed_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="HIGH_SKEWNESS",
                    severity=Severity.INFO,
                    title="Heavily skewed numeric distributions",
                    description=f"{len(skewed_cols)} column(s) have |skewness| >= {qcfg.skewness_threshold}.",
                    affected_columns=list(skewed_cols.keys()),
                    metrics=skewed_cols,
                    recommendation="Consider log/Box-Cox/quantile transformations for linear or distance-based models.",
                )
            )

        if zero_inflated_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="ZERO_INFLATION",
                    severity=Severity.INFO,
                    title="Zero-inflated numeric features",
                    description=f"{len(zero_inflated_cols)} column(s) contain >= {qcfg.zero_inflation_threshold:.0%} zeros.",
                    affected_columns=list(zero_inflated_cols.keys()),
                    metrics=zero_inflated_cols,
                    recommendation="Verify zeros represent true measurements rather than missingness; consider zero-indicator features.",
                )
            )

        # 4. High cardinality categoricals (potential memorization risk)
        high_card_cols = [
            c
            for c, cs in bundle.schema.items()
            if cs.role == ColumnRole.CATEGORICAL
            and not cs.is_target
            and not cs.is_group
            and cs.n_unique >= qcfg.high_cardinality_min_unique
            and (cs.n_unique / max(n_rows - cs.missing_count, 1)) >= qcfg.high_cardinality_ratio
        ]
        if high_card_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="HIGH_CARDINALITY_CATEGORICAL",
                    severity=Severity.MEDIUM,
                    title="Ultra-high cardinality categorical columns",
                    description=f"{len(high_card_cols)} categorical column(s) are nearly unique per row.",
                    affected_columns=high_card_cols,
                    metrics={c: bundle.schema[c].n_unique for c in high_card_cols},
                    recommendation="Avoid one-hot encoding directly; use target/frequency/hash encoding or drop if identifier.",
                )
            )

        # 5. Text modality quality checks
        text_cols = bundle.columns_by_role(ColumnRole.TEXT)
        for tcol in text_cols:
            s = df[tcol].dropna().astype(str)
            if s.empty:
                continue
            short_mask = s.str.strip().str.len() < qcfg.min_text_length
            n_short = int(short_mask.sum())
            if n_short > 0 and (n_short / len(s)) >= 0.01:
                issues.append(
                    Issue(
                        category=self.category,
                        code="SHORT_OR_EMPTY_TEXT",
                        severity=Severity.MEDIUM if (n_short / len(s)) >= 0.05 else Severity.LOW,
                        title=f"Short or empty text entries in '{tcol}'",
                        description=f"{n_short} ({n_short/len(s):.2%}) text entries have fewer than {qcfg.min_text_length} characters.",
                        affected_columns=[tcol],
                        metrics={"count": n_short, "rate": round(n_short / len(s), 4)},
                        recommendation="Filter or inspect blank/truncated text records.",
                    )
                )
            mojibake_count = int(s.head(5000).str.contains(MOJIBAKE_RE, regex=True).sum())
            if mojibake_count > 0:
                issues.append(
                    Issue(
                        category=self.category,
                        code="TEXT_ENCODING_ARTIFACTS",
                        severity=Severity.MEDIUM,
                        title=f"Potential encoding/control-character artifacts in '{tcol}'",
                        description=f"Detected {mojibake_count} text records with mojibake or control characters.",
                        affected_columns=[tcol],
                        metrics={"sample_affected_count": mojibake_count},
                        recommendation="Normalize text encoding (UTF-8 / ftfy) and strip control characters.",
                    )
                )

        # 6. Image modality quality checks
        if bundle.modality == Modality.IMAGE or "is_readable" in df.columns:
            if "is_readable" in df.columns:
                corrupt_mask = ~df["is_readable"].fillna(False).astype(bool)
                n_corrupt = int(corrupt_mask.sum())
                if n_corrupt > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="CORRUPT_IMAGES",
                            severity=Severity.CRITICAL if (n_corrupt / n_rows) >= 0.05 else Severity.HIGH,
                            title="Unreadable or corrupt images detected",
                            description=f"{n_corrupt} image(s) ({n_corrupt/n_rows:.2%}) failed to decode or are empty.",
                            affected_columns=["is_readable"],
                            affected_indices=df.index[corrupt_mask].tolist()[:100],
                            metrics={"corrupt_count": n_corrupt, "rate": round(n_corrupt / n_rows, 4)},
                            recommendation="Remove or re-download corrupt images before training vision pipelines.",
                        )
                    )
            if "std_intensity" in df.columns:
                blank_mask = df["std_intensity"].dropna() < 1e-3
                n_blank = int(blank_mask.sum())
                if n_blank > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="BLANK_IMAGES",
                            severity=Severity.MEDIUM,
                            title="Blank or constant-color images detected",
                            description=f"{n_blank} image(s) have near-zero pixel variance.",
                            affected_columns=["std_intensity"],
                            metrics={"blank_count": n_blank},
                            recommendation="Inspect flat/solid-color images to verify they are not failed renders or masks.",
                        )
                    )

        # 7. Target missingness check
        if bundle.target_col and bundle.target_col in bundle.schema:
            t_miss = bundle.schema[bundle.target_col].missing_count
            if t_miss > 0:
                issues.append(
                    Issue(
                        category=self.category,
                        code="MISSING_TARGET",
                        severity=Severity.HIGH,
                        title="Missing values in target column",
                        description=f"Target column '{bundle.target_col}' has {t_miss} ({t_miss/n_rows:.2%}) missing values.",
                        affected_columns=[bundle.target_col],
                        metrics={"missing_count": t_miss, "missing_rate": round(t_miss / n_rows, 4)},
                        recommendation="Remove unlabeled rows from supervised training splits or treat explicitly as semi-supervised.",
                    )
                )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "overall_missing_rate": round(overall_missing_rate, 4),
            "constant_columns": len(constant_cols),
            "columns_with_inf": len(inf_cols),
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
