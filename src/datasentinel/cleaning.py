"""Automated immutable data cleaning and preprocessing module."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .analyzers.quality import SENTINEL_NUMBERS, SENTINEL_STRINGS
from .ingest import build_bundle
from .types import ColumnRole

CURRENCY_PCT_RE = re.compile(r"^\s*([+-]?)\s*[\$€£]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*%?\s*$")


@dataclass
class CleaningOperation:
    """Record of a single cleaning action performed on the dataset."""

    step: str
    columns: List[str]
    details: str
    affected_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "columns": self.columns,
            "details": self.details,
            "affected_count": self.affected_count,
        }


@dataclass
class CleaningResult:
    """Output of automated cleaning preserving the original dataset untouched."""

    cleaned_df: pd.DataFrame
    original_shape: tuple[int, int]
    cleaned_shape: tuple[int, int]
    operations: List[CleaningOperation] = field(default_factory=list)

    @property
    def rows_removed(self) -> int:
        return self.original_shape[0] - self.cleaned_shape[0]

    @property
    def cols_removed(self) -> int:
        return self.original_shape[1] - self.cleaned_shape[1]

    def summary(self) -> Dict[str, Any]:
        return {
            "original_shape": self.original_shape,
            "cleaned_shape": self.cleaned_shape,
            "rows_removed": self.rows_removed,
            "cols_removed": self.cols_removed,
            "operations": [op.to_dict() for op in self.operations],
        }


class DataCleaner:
    """Automated, immutable preprocessing pipeline for heterogeneous datasets."""

    def __init__(
        self,
        drop_empty_rows: bool = True,
        drop_duplicates: bool = True,
        drop_constants: bool = True,
        replace_sentinels: bool = True,
        replace_infinities: bool = True,
        parse_numeric_strings: bool = True,
        normalize_categoricals: bool = True,
        impute_missing: bool = True,
        numeric_impute_strategy: str = "median",
        categorical_impute_strategy: str = "mode",
        treat_outliers: Optional[str] = "winsorize",
        outlier_iqr_multiplier: float = 1.5,
        convert_dtypes: bool = True,
    ) -> None:
        self.drop_empty_rows = drop_empty_rows
        self.drop_duplicates = drop_duplicates
        self.drop_constants = drop_constants
        self.replace_sentinels = replace_sentinels
        self.replace_infinities = replace_infinities
        self.parse_numeric_strings = parse_numeric_strings
        self.normalize_categoricals = normalize_categoricals
        self.impute_missing = impute_missing
        self.numeric_impute_strategy = numeric_impute_strategy
        self.categorical_impute_strategy = categorical_impute_strategy
        self.treat_outliers = treat_outliers
        self.outlier_iqr_multiplier = outlier_iqr_multiplier
        self.convert_dtypes = convert_dtypes

    def clean(
        self,
        data: Any,
        target: Optional[str] = None,
        time_col: Optional[str] = None,
        exclude_columns: Optional[List[str]] = None,
    ) -> CleaningResult:
        bundle = build_bundle(data, target=target, time_col=time_col)
        orig_df = bundle.df
        df = orig_df.copy(deep=True)
        orig_shape = df.shape
        protected = set(exclude_columns or [])
        if target:
            protected.add(target)
        if time_col:
            protected.add(time_col)

        ops: List[CleaningOperation] = []

        # 1. Replace sentinel placeholders & infinities with NaN
        if self.replace_sentinels:
            sent_cols: List[str] = []
            sent_total = 0
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                    mask = df[col].isin(SENTINEL_NUMBERS)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        df.loc[mask, col] = np.nan
                        sent_cols.append(col)
                        sent_total += cnt
                elif df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                    s_low = df[col].astype(str).str.strip().str.lower()
                    mask = df[col].notna() & s_low.isin(SENTINEL_STRINGS)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        df.loc[mask, col] = np.nan
                        sent_cols.append(col)
                        sent_total += cnt
            if sent_cols:
                ops.append(CleaningOperation("replace_sentinels", sent_cols, "Converted sentinel placeholders to NaN", sent_total))

        if self.replace_infinities:
            inf_cols: List[str] = []
            inf_total = 0
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                    mask = np.isinf(arr)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        df.loc[mask, col] = np.nan
                        inf_cols.append(col)
                        inf_total += cnt
            if inf_cols:
                ops.append(CleaningOperation("replace_infinities", inf_cols, "Replaced +/-inf values with NaN", inf_total))

        # 2. Parse numeric strings (e.g. "$1,200", "45%") & clean mixed numeric objects
        if self.parse_numeric_strings:
            parsed_cols: List[str] = []
            for col in df.columns:
                if col in protected:
                    continue
                if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                    non_null = df[col].dropna().astype(str).str.strip()
                    if non_null.empty:
                        continue
                    match_rate = float(non_null.str.match(CURRENCY_PCT_RE).mean())
                    if match_rate >= 0.80:
                        cleaned_str = (
                            df[col]
                            .astype(str)
                            .str.replace(r"[\$€£,\s%]", "", regex=True)
                            .where(df[col].notna(), np.nan)
                        )
                        df[col] = pd.to_numeric(cleaned_str, errors="coerce")
                        parsed_cols.append(col)
            if parsed_cols:
                ops.append(CleaningOperation("parse_numeric_strings", parsed_cols, "Parsed formatted numeric strings to float", len(parsed_cols)))

        # 3. Drop completely empty rows
        if self.drop_empty_rows:
            before = len(df)
            df = df.dropna(how="all")
            removed = before - len(df)
            if removed > 0:
                ops.append(CleaningOperation("drop_empty_rows", [], "Dropped all-NaN rows", removed))

        # 4. Normalize categorical whitespace & casing
        if self.normalize_categoricals:
            norm_cols: List[str] = []
            for col, cs in bundle.schema.items():
                if col in protected or col not in df.columns:
                    continue
                if cs.role == ColumnRole.CATEGORICAL and (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
                    non_null = df[col].dropna().astype(str)
                    if non_null.empty:
                        continue
                    normed = non_null.str.strip().str.lower()
                    if normed.nunique() < non_null.nunique():
                        df.loc[non_null.index, col] = normed
                        norm_cols.append(col)
            if norm_cols:
                ops.append(CleaningOperation("normalize_categoricals", norm_cols, "Trimmed whitespace and lowercased categorical variants", len(norm_cols)))

        # 5. Drop constant columns (excluding protected)
        if self.drop_constants:
            const_cols: List[str] = []
            for col in list(df.columns):
                if col in protected:
                    continue
                try:
                    if df[col].dropna().nunique() <= 1:
                        const_cols.append(col)
                except TypeError:
                    pass
            if const_cols:
                df = df.drop(columns=const_cols)
                ops.append(CleaningOperation("drop_constants", const_cols, "Dropped zero-variance constant columns", len(const_cols)))

        # 6. Drop exact duplicates
        if self.drop_duplicates:
            before = len(df)
            try:
                df = df.drop_duplicates(keep="first")
            except TypeError:
                pass
            removed = before - len(df)
            if removed > 0:
                ops.append(CleaningOperation("drop_duplicates", [], "Removed exact duplicate rows", removed))

        # 7. Outlier winsorization (IQR clipping) on non-protected numeric columns
        if self.treat_outliers == "winsorize" and len(df) >= 15:
            clipped_cols: List[str] = []
            clipped_cells = 0
            for col in df.columns:
                if col in protected:
                    continue
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                    clean_s = df[col].dropna()
                    if len(clean_s) < 15 or clean_s.nunique() < 5:
                        continue
                    q1, q3 = np.percentile(clean_s.to_numpy(dtype=np.float64), [25.0, 75.0])
                    iqr = q3 - q1
                    if iqr <= 1e-12:
                        continue
                    low = q1 - self.outlier_iqr_multiplier * iqr
                    high = q3 + self.outlier_iqr_multiplier * iqr
                    mask = (df[col] < low) | (df[col] > high)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        df[col] = df[col].astype(np.float64).clip(lower=low, upper=high)
                        clipped_cols.append(col)
                        clipped_cells += cnt
            if clipped_cols:
                ops.append(CleaningOperation("winsorize_outliers", clipped_cols, f"Clipped outliers to {self.outlier_iqr_multiplier}*IQR fences", clipped_cells))

        # 8. Impute missing values
        if self.impute_missing:
            num_imp_cols: List[str] = []
            cat_imp_cols: List[str] = []
            imp_cells = 0
            for col in df.columns:
                if col in protected:
                    continue
                n_miss = int(df[col].isna().sum())
                if n_miss == 0:
                    continue
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                    fill_val = df[col].mean() if self.numeric_impute_strategy == "mean" else df[col].median()
                    if pd.notna(fill_val):
                        if pd.api.types.is_integer_dtype(df[col]):
                            fill_val = int(round(float(fill_val)))
                        df[col] = df[col].fillna(fill_val)
                        num_imp_cols.append(col)
                        imp_cells += n_miss
                elif df[col].dtype == object or pd.api.types.is_string_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype):
                    if self.categorical_impute_strategy == "mode":
                        modes = df[col].mode(dropna=True)
                        fill_val = modes.iloc[0] if not modes.empty else "MISSING"
                    else:
                        fill_val = "MISSING"
                    if isinstance(df[col].dtype, pd.CategoricalDtype) and fill_val not in df[col].cat.categories:
                        df[col] = df[col].cat.add_categories([fill_val])
                    df[col] = df[col].fillna(fill_val)
                    cat_imp_cols.append(col)
                    imp_cells += n_miss
            if num_imp_cols or cat_imp_cols:
                ops.append(
                    CleaningOperation(
                        "impute_missing",
                        num_imp_cols + cat_imp_cols,
                        f"Imputed missing cells (numeric={self.numeric_impute_strategy}, cat={self.categorical_impute_strategy})",
                        imp_cells,
                    )
                )

        # 9. Safe dtype conversions
        if self.convert_dtypes:
            conv_cols: List[str] = []
            for col in df.columns:
                if col in protected:
                    continue
                if pd.api.types.is_float_dtype(df[col]) and df[col].notna().all():
                    arr = df[col].to_numpy(dtype=np.float64)
                    if len(arr) > 0 and np.all(np.mod(arr, 1) == 0):
                        df[col] = df[col].astype(np.int64)
                        conv_cols.append(col)
            if conv_cols:
                ops.append(CleaningOperation("convert_dtypes", conv_cols, "Converted integral floats to int64", len(conv_cols)))

        df = df.reset_index(drop=True)
        return CleaningResult(
            cleaned_df=df,
            original_shape=orig_shape,
            cleaned_shape=df.shape,
            operations=ops,
        )


def clean_dataset(
    data: Any,
    target: Optional[str] = None,
    time_col: Optional[str] = None,
    **cleaner_kwargs: Any,
) -> CleaningResult:
    """Convenience wrapper to clean any dataset without mutating the original."""
    return DataCleaner(**cleaner_kwargs).clean(data, target=target, time_col=time_col)
