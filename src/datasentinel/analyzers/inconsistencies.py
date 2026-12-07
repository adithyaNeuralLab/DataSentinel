"""Feature inconsistency analyzer: schema drift, mixed types, formatting, units, collinearity, and modality structure."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Modality, Severity
from .base import BaseAnalyzer, compute_category_score, safe_numeric_series

NON_NEGATIVE_NAME_RE = re.compile(
    r"(age|price|cost|amount|count|qty|quantity|duration|weight|height|distance|salary|revenue|size|bytes|width|height)",
    re.IGNORECASE,
)
NUMERIC_STR_RE = re.compile(r"^[+-]?[\$€£]?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?$")
ISO_DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
SLASH_DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}")
DASH_DMY_RE = re.compile(r"^\d{1,2}-\d{1,2}-\d{2,4}")


class FeatureInconsistencyAnalyzer(BaseAnalyzer):
    """Detects schema drift, mixed types, casing/whitespace, scale jumps, collinearity, and structural anomalies."""

    category = "inconsistencies"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df.columns) == 0:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="Dataset is empty.",
            )

        icfg = self.config.inconsistencies
        issues: List[Issue] = []

        # ------------------------------------------------------------------
        # 1. Cross-split schema & dtype drift
        # ------------------------------------------------------------------
        if bundle.reference_df is not None:
            ref_cols = set(bundle.reference_df.columns)
            cur_cols = set(df.columns)
            missing_in_cur = sorted(ref_cols - cur_cols)
            extra_in_cur = sorted(cur_cols - ref_cols)
            if missing_in_cur or extra_in_cur:
                issues.append(
                    Issue(
                        category=self.category,
                        code="SCHEMA_COLUMN_MISMATCH",
                        severity=Severity.CRITICAL if missing_in_cur else Severity.MEDIUM,
                        title="Column schema mismatch between reference and current splits",
                        description=(
                            f"Missing in current: {len(missing_in_cur)} col(s); "
                            f"extra in current: {len(extra_in_cur)} col(s)."
                        ),
                        affected_columns=missing_in_cur + extra_in_cur,
                        metrics={"missing_in_current": missing_in_cur, "extra_in_current": extra_in_cur},
                        recommendation="Align feature schemas before inference or evaluation.",
                    )
                )

            dtype_mismatches: Dict[str, Dict[str, str]] = {}
            for col in sorted(ref_cols & cur_cols):
                r_role = bundle.reference_schema[col].role if bundle.reference_schema else None
                c_role = bundle.schema[col].role
                if r_role is not None and r_role != c_role and ColumnRole.CONSTANT not in (r_role, c_role):
                    dtype_mismatches[col] = {
                        "reference_role": r_role.value,
                        "current_role": c_role.value,
                        "reference_dtype": str(bundle.reference_df[col].dtype),
                        "current_dtype": str(df[col].dtype),
                    }
            if dtype_mismatches:
                issues.append(
                    Issue(
                        category=self.category,
                        code="CROSS_SPLIT_TYPE_MISMATCH",
                        severity=Severity.HIGH,
                        title="Semantic type/role mismatch across splits",
                        description=f"{len(dtype_mismatches)} column(s) changed semantic type between reference and current splits.",
                        affected_columns=list(dtype_mismatches.keys()),
                        metrics=dtype_mismatches,
                        recommendation="Enforce explicit schema casting during data loading.",
                    )
                )

        # ------------------------------------------------------------------
        # 2. Mixed types, numeric strings, casing/whitespace, date formats
        # ------------------------------------------------------------------
        mixed_type_cols: Dict[str, List[str]] = {}
        numeric_string_cols: List[str] = []
        case_whitespace_cols: Dict[str, Dict[str, int]] = {}
        date_format_cols: Dict[str, List[str]] = {}

        for col, cs in bundle.schema.items():
            if cs.role == ColumnRole.ARRAY:
                continue
            series = df[col]
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                non_null = series.dropna()
                if non_null.empty:
                    continue

                # 2a. Mixed Python types inside object column
                sample = non_null.head(5000)
                type_names = {type(v).__name__ for v in sample}
                if len(type_names) > 1:
                    # Check minority type rate
                    vc_types = pd.Series([type(v).__name__ for v in sample]).value_counts(normalize=True)
                    if float(vc_types.iloc[1]) >= icfg.mixed_type_warn_rate:
                        mixed_type_cols[col] = sorted(type_names)

                str_sample = sample.astype(str).str.strip()

                # 2b. Numeric values stored as strings
                if cs.role in (ColumnRole.CATEGORICAL, ColumnRole.TEXT):
                    num_match_rate = float(str_sample.str.match(NUMERIC_STR_RE).mean())
                    if num_match_rate >= 0.85:
                        numeric_string_cols.append(col)

                # 2c. Casing & whitespace inconsistencies in categoricals
                if cs.role == ColumnRole.CATEGORICAL and 2 <= cs.n_unique <= 500:
                    raw_unique = int(str_sample.nunique())
                    raw_unstripped = int(sample.astype(str).nunique())
                    norm_unique = int(str_sample.str.lower().nunique())
                    if norm_unique < raw_unstripped:
                        case_whitespace_cols[col] = {
                            "raw_unique": raw_unstripped,
                            "normalized_unique": norm_unique,
                            "collapsed_variants": raw_unstripped - norm_unique,
                        }

                # 2d. Mixed date format patterns
                if cs.role == ColumnRole.DATETIME:
                    fmts: Set[str] = set()
                    if str_sample.str.match(ISO_DATE_RE).any():
                        fmts.add("YYYY-MM-DD")
                    if str_sample.str.match(SLASH_DATE_RE).any():
                        fmts.add("MM/DD/YYYY")
                    if str_sample.str.match(DASH_DMY_RE).any():
                        fmts.add("DD-MM-YYYY")
                    if len(fmts) > 1:
                        date_format_cols[col] = sorted(fmts)

        if mixed_type_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="MIXED_DATA_TYPES",
                    severity=Severity.HIGH,
                    title="Columns contain mixed Python data types",
                    description=f"{len(mixed_type_cols)} column(s) mix incompatible types (e.g. str + float/int).",
                    affected_columns=list(mixed_type_cols.keys()),
                    metrics=mixed_type_cols,
                    recommendation="Coerce each column to a single canonical dtype during ETL.",
                )
            )

        if numeric_string_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="NUMERIC_AS_STRING",
                    severity=Severity.MEDIUM,
                    title="Numeric values stored as strings",
                    description=f"{len(numeric_string_cols)} string/object column(s) contain formatted numbers (e.g. currency, commas, %).",
                    affected_columns=numeric_string_cols,
                    recommendation="Strip formatting characters and cast columns to numeric dtype.",
                )
            )

        if case_whitespace_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="CASING_WHITESPACE_INCONSISTENCY",
                    severity=Severity.MEDIUM,
                    title="Inconsistent casing or leading/trailing whitespace in categories",
                    description=f"{len(case_whitespace_cols)} categorical column(s) have duplicate labels differing only in case or whitespace.",
                    affected_columns=list(case_whitespace_cols.keys()),
                    metrics=case_whitespace_cols,
                    recommendation="Apply .str.strip().str.lower() (or canonical mapping) before encoding.",
                )
            )

        if date_format_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="MIXED_DATE_FORMATS",
                    severity=Severity.MEDIUM,
                    title="Inconsistent datetime string formats",
                    description=f"{len(date_format_cols)} datetime column(s) mix multiple date string formats.",
                    affected_columns=list(date_format_cols.keys()),
                    metrics=date_format_cols,
                    recommendation="Parse dates explicitly and standardize to ISO-8601 format.",
                )
            )

        # ------------------------------------------------------------------
        # 3. Domain sign & unit/scale inconsistencies
        # ------------------------------------------------------------------
        unexpected_neg_cols: Dict[str, int] = {}
        scale_jump_cols: Dict[str, Dict[str, float]] = {}

        for col, cs in bundle.schema.items():
            if cs.role != ColumnRole.NUMERIC or cs.is_target:
                continue
            clean = safe_numeric_series(df[col])
            if len(clean) < 10:
                continue

            neg_count = int((clean < 0).sum())
            neg_rate = neg_count / len(clean)
            if neg_count > 0:
                col_std = float(clean.std())
                is_zero_centered = col_std > 0 and abs(float(clean.mean())) < 0.15 * col_std and neg_rate > 0.20
                if not is_zero_centered and (
                    (NON_NEGATIVE_NAME_RE.search(col) and neg_rate <= 0.25)
                    or (neg_rate <= icfg.rare_negative_max_rate and (clean >= 0).mean() >= 0.95)
                ):
                    unexpected_neg_cols[col] = neg_count

            # Cross-split unit/scale jump check (e.g. meters vs centimeters)
            if bundle.reference_df is not None and col in bundle.reference_df.columns:
                r_clean = safe_numeric_series(bundle.reference_df[col])
                if len(r_clean) >= 10:
                    r_med = float(np.median(np.abs(r_clean)))
                    c_med = float(np.median(np.abs(clean)))
                    if r_med > 1e-9 and c_med > 1e-9:
                        ratio = max(c_med / r_med, r_med / c_med)
                        if ratio >= icfg.max_scale_ratio:
                            scale_jump_cols[col] = {
                                "ref_abs_median": round(r_med, 4),
                                "cur_abs_median": round(c_med, 4),
                                "scale_ratio": round(ratio, 2),
                            }

        if unexpected_neg_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="UNEXPECTED_NEGATIVE_VALUES",
                    severity=Severity.MEDIUM,
                    title="Unexpected negative values in non-negative domain features",
                    description=f"{len(unexpected_neg_cols)} feature(s) contain negative values where non-negative values are expected.",
                    affected_columns=list(unexpected_neg_cols.keys()),
                    metrics=unexpected_neg_cols,
                    recommendation="Check for sentinel negative codes (e.g. -1) or unit/sign conversion bugs.",
                )
            )

        if scale_jump_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="UNIT_SCALE_MISMATCH",
                    severity=Severity.HIGH,
                    title="Extreme scale/unit jump between reference and current splits",
                    description=f"{len(scale_jump_cols)} numeric feature(s) differ by >= {icfg.max_scale_ratio:.0f}x in median magnitude.",
                    affected_columns=list(scale_jump_cols.keys()),
                    metrics=scale_jump_cols,
                    recommendation="Verify consistent measurement units (e.g. meters vs cm, seconds vs ms) across splits.",
                )
            )

        # ------------------------------------------------------------------
        # 4. Highly collinear / redundant feature pairs
        # ------------------------------------------------------------------
        num_features = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False)
        collinear_pairs: List[Dict[str, Any]] = []
        if len(num_features) >= 2:
            sub = df[num_features[:60]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            variances = sub.var()
            active = variances[variances > 1e-12].index.tolist()
            if len(active) >= 2:
                corr_mat = sub[active].corr().abs()
                for i in range(len(active)):
                    for j in range(i + 1, len(active)):
                        val = corr_mat.iloc[i, j]
                        if pd.notna(val) and float(val) >= icfg.collinearity_threshold:
                            collinear_pairs.append(
                                {"col_a": active[i], "col_b": active[j], "abs_corr": round(float(val), 4)}
                            )
        if collinear_pairs:
            affected = sorted({p["col_a"] for p in collinear_pairs} | {p["col_b"] for p in collinear_pairs})
            issues.append(
                Issue(
                    category=self.category,
                    code="REDUNDANT_COLLINEAR_FEATURES",
                    severity=Severity.LOW,
                    title="Highly collinear / redundant numeric feature pairs",
                    description=f"Found {len(collinear_pairs)} feature pair(s) with |correlation| >= {icfg.collinearity_threshold:.2f}.",
                    affected_columns=affected,
                    metrics={"pairs": collinear_pairs[:15]},
                    recommendation="Drop redundant features or apply PCA/regularization to avoid multicollinearity.",
                )
            )

        # ------------------------------------------------------------------
        # 5. Time-series structural consistency
        # ------------------------------------------------------------------
        if bundle.time_col and bundle.time_col in df.columns:
            t_parsed = pd.to_datetime(df[bundle.time_col], errors="coerce")
            n_invalid_t = int(t_parsed.isna().sum()) - int(df[bundle.time_col].isna().sum())
            if n_invalid_t > 0:
                issues.append(
                    Issue(
                        category=self.category,
                        code="UNPARSEABLE_TIMESTAMPS",
                        severity=Severity.HIGH,
                        title=f"Unparseable timestamps in '{bundle.time_col}'",
                        description=f"{n_invalid_t} timestamp value(s) failed datetime parsing.",
                        affected_columns=[bundle.time_col],
                        metrics={"unparseable_count": n_invalid_t},
                        recommendation="Clean malformed timestamp strings before temporal ordering or resampling.",
                    )
                )
            valid_t = t_parsed.dropna()
            if len(valid_t) >= 5:
                if not valid_t.is_monotonic_increasing:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="NON_MONOTONIC_TIMESTAMPS",
                            severity=Severity.MEDIUM,
                            title="Timestamps are not monotonically ordered",
                            description=f"Column '{bundle.time_col}' is out of chronological order.",
                            affected_columns=[bundle.time_col],
                            recommendation="Sort dataset by timestamp before computing lag/rolling features.",
                        )
                    )
                n_dup_t = int(valid_t.duplicated().sum())
                if n_dup_t > 0 and bundle.group_col is None:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="DUPLICATE_TIMESTAMPS",
                            severity=Severity.LOW,
                            title="Duplicate timestamps in single-series data",
                            description=f"Found {n_dup_t} duplicate timestamp(s) in '{bundle.time_col}'.",
                            affected_columns=[bundle.time_col],
                            metrics={"duplicate_timestamps": n_dup_t},
                            recommendation="Aggregate or deduplicate simultaneous timestamps, or specify group_col if multi-entity.",
                        )
                    )
                diffs = valid_t.sort_values().diff().dropna().dt.total_seconds()
                pos_diffs = diffs[diffs > 0]
                if len(pos_diffs) >= 5 and pos_diffs.mean() > 0:
                    cv = float(pos_diffs.std() / pos_diffs.mean())
                    if cv > icfg.irregular_time_cv_threshold:
                        issues.append(
                            Issue(
                                category=self.category,
                                code="IRREGULAR_SAMPLING_INTERVALS",
                                severity=Severity.LOW,
                                title="Irregular time-series sampling intervals",
                                description=f"Time delta coefficient of variation is {cv:.2f} (threshold {icfg.irregular_time_cv_threshold}).",
                                affected_columns=[bundle.time_col],
                                metrics={"delta_cv": round(cv, 4), "median_delta_sec": round(float(pos_diffs.median()), 2)},
                                recommendation="Resample or interpolate onto a regular time grid, or use time-delta features.",
                            )
                        )

        # ------------------------------------------------------------------
        # 6. Image structural consistency
        # ------------------------------------------------------------------
        if bundle.modality == Modality.IMAGE or ("width" in df.columns and "height" in df.columns):
            if "color_mode" in df.columns:
                modes = df["color_mode"].dropna().astype(str).value_counts()
                if len(modes) > 1:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="INCONSISTENT_IMAGE_COLOR_MODES",
                            severity=Severity.MEDIUM,
                            title="Inconsistent image color modes",
                            description=f"Dataset mixes {len(modes)} color modes: {dict(modes.to_dict())}.",
                            affected_columns=["color_mode"],
                            metrics=modes.to_dict(),
                            recommendation="Convert all images to a uniform color mode (e.g. RGB) in the data loader.",
                        )
                    )
            if "width" in df.columns and "height" in df.columns:
                dims = df[["width", "height"]].dropna().apply(lambda r: f"{int(r['width'])}x{int(r['height'])}", axis=1)
                n_dims = int(dims.nunique())
                if n_dims > 1:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="VARIABLE_IMAGE_DIMENSIONS",
                            severity=Severity.INFO,
                            title="Images have varying resolutions",
                            description=f"Detected {n_dims} distinct image resolution(s) across the dataset.",
                            affected_columns=["width", "height"],
                            metrics={"unique_resolutions": n_dims, "top_resolutions": dims.value_counts().head(5).to_dict()},
                            recommendation="Ensure resizing/padding transforms are configured for batching.",
                        )
                    )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "mixed_type_columns": len(mixed_type_cols),
            "casing_whitespace_columns": len(case_whitespace_cols),
            "collinear_pairs": len(collinear_pairs),
            "unexpected_negative_columns": len(unexpected_neg_cols),
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
