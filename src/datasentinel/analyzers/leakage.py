"""Data leakage analyzer: cross-split overlap, group/temporal leakage, and target-feature leakage."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import cross_val_score

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Modality, Severity
from .base import BaseAnalyzer, compute_category_score, safe_numeric_series
from .duplicates import _hashable_frame

LEAKAGE_NAME_RE = re.compile(
    r"(target|label|ground_truth|outcome|leak|future_|post_|after_|churned_at|cancelled_at|refund)",
    re.IGNORECASE,
)


def _conditional_entropy_ratio(x: pd.Series, y: pd.Series) -> float:
    """Compute H(Y|X) / H(Y) for discrete/categorical X and Y. 0.0 means X determines Y."""
    df_xy = pd.DataFrame({"x": x.astype(str), "y": y.astype(str)}).dropna()
    if len(df_xy) < 10:
        return 1.0
    y_probs = df_xy["y"].value_counts(normalize=True).to_numpy()
    h_y = float(-np.sum(y_probs * np.log2(np.clip(y_probs, 1e-12, None))))
    if h_y <= 1e-9:
        return 1.0

    h_y_given_x = 0.0
    n = len(df_xy)
    for _, grp in df_xy.groupby("x", sort=False):
        p_x = len(grp) / n
        p_yx = grp["y"].value_counts(normalize=True).to_numpy()
        h_yx = float(-np.sum(p_yx * np.log2(np.clip(p_yx, 1e-12, None))))
        h_y_given_x += p_x * h_yx
    return float(h_y_given_x / h_y)


class DataLeakageAnalyzer(BaseAnalyzer):
    """Detects train/test contamination, group leakage, temporal lookahead, and target leakage."""

    category = "leakage"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df) < 5:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="At least 5 rows are required for leakage analysis.",
            )

        lcfg = self.config.leakage
        issues: List[Issue] = []
        n_rows = len(df)
        array_cols = set(bundle.columns_by_role(ColumnRole.ARRAY, include_target=True))
        id_cols = set(bundle.columns_by_role(ColumnRole.IDENTIFIER))

        # ------------------------------------------------------------------
        # 1. Cross-split leakage (when reference_df is supplied)
        # ------------------------------------------------------------------
        cross_overlap_rate = 0.0
        if bundle.reference_df is not None and not bundle.reference_df.empty:
            ref_df = bundle.reference_df
            common_cols = [c for c in df.columns if c in ref_df.columns]
            feature_common = [c for c in common_cols if c not in id_cols and c != bundle.time_col]

            # 1a. Exact row overlap across splits
            if feature_common:
                cur_h = pd.util.hash_pandas_object(_hashable_frame(df, feature_common, array_cols), index=False)
                ref_h = set(
                    pd.util.hash_pandas_object(_hashable_frame(ref_df, feature_common, array_cols), index=False).tolist()
                )
                overlap_mask = cur_h.isin(ref_h).to_numpy()
                n_overlap = int(overlap_mask.sum())
                cross_overlap_rate = n_overlap / n_rows
                if n_overlap > 0 and cross_overlap_rate >= lcfg.cross_split_overlap_warn:
                    sev = (
                        Severity.CRITICAL
                        if cross_overlap_rate >= lcfg.cross_split_overlap_high
                        else Severity.HIGH
                    )
                    issues.append(
                        Issue(
                            category=self.category,
                            code="TRAIN_TEST_ROW_LEAKAGE",
                            severity=sev,
                            title="Exact record overlap between reference and evaluation splits",
                            description=(
                                f"{n_overlap} ({cross_overlap_rate:.2%}) evaluation rows also appear verbatim "
                                f"in the reference split."
                            ),
                            affected_columns=feature_common[:10],
                            affected_indices=df.index[overlap_mask].tolist()[:100],
                            metrics={"overlap_count": n_overlap, "overlap_rate": round(cross_overlap_rate, 4)},
                            recommendation="Deduplicate across splits before evaluation to prevent inflated metrics.",
                        )
                    )

            # 1b. Text overlap across splits
            for tcol in bundle.columns_by_role(ColumnRole.TEXT):
                if tcol not in ref_df.columns:
                    continue
                ref_texts = set(ref_df[tcol].dropna().astype(str).str.strip().str.lower().tolist())
                cur_texts = df[tcol].dropna().astype(str).str.strip().str.lower()
                if cur_texts.empty:
                    continue
                n_t_overlap = int(cur_texts.isin(ref_texts).sum())
                t_rate = n_t_overlap / len(cur_texts)
                if n_t_overlap > 0 and t_rate >= lcfg.cross_split_overlap_warn:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="TRAIN_TEST_TEXT_LEAKAGE",
                            severity=Severity.CRITICAL if t_rate >= lcfg.cross_split_overlap_high else Severity.HIGH,
                            title=f"Text overlap across splits in '{tcol}'",
                            description=f"{n_t_overlap} ({t_rate:.2%}) normalized texts in current split exist in reference split.",
                            affected_columns=[tcol],
                            metrics={"overlap_count": n_t_overlap, "overlap_rate": round(t_rate, 4)},
                            recommendation="Remove shared documents between train and test splits.",
                        )
                    )

            # 1c. Image hash overlap across splits
            if bundle.modality == Modality.IMAGE or "md5_hash" in common_cols:
                for hcol in ("md5_hash", "dhash"):
                    if hcol in common_cols:
                        ref_hashes = set(ref_df[hcol].dropna().astype(str).tolist())
                        cur_hashes = df[hcol].dropna().astype(str)
                        n_img_ov = int(cur_hashes.isin(ref_hashes).sum())
                        if n_img_ov > 0:
                            rate = n_img_ov / max(len(cur_hashes), 1)
                            issues.append(
                                Issue(
                                    category=self.category,
                                    code="TRAIN_TEST_IMAGE_LEAKAGE",
                                    severity=Severity.CRITICAL if rate >= 0.01 else Severity.HIGH,
                                    title=f"Image hash overlap ({hcol}) between splits",
                                    description=f"{n_img_ov} ({rate:.2%}) images in evaluation split match reference split ({hcol}).",
                                    affected_columns=[hcol],
                                    metrics={"overlap_count": n_img_ov, "overlap_rate": round(rate, 4)},
                                    recommendation="Deduplicate images by content & perceptual hash prior to splitting.",
                                )
                            )
                            break

            # 1d. Group / Entity leakage
            if bundle.group_col and bundle.group_col in common_cols:
                gcol = bundle.group_col
                ref_groups = set(ref_df[gcol].dropna().astype(str).tolist())
                cur_groups = df[gcol].dropna().astype(str)
                shared = cur_groups.isin(ref_groups)
                n_shared_rows = int(shared.sum())
                if n_shared_rows > 0:
                    n_shared_ids = int(cur_groups[shared].nunique())
                    rate = n_shared_rows / max(len(cur_groups), 1)
                    issues.append(
                        Issue(
                            category=self.category,
                            code="GROUP_LEAKAGE",
                            severity=Severity.CRITICAL,
                            title=f"Group/entity leakage on '{gcol}' across splits",
                            description=(
                                f"{n_shared_ids} distinct entity ID(s) ({n_shared_rows} rows, {rate:.2%}) "
                                f"appear in both reference and current splits."
                            ),
                            affected_columns=[gcol],
                            metrics={"shared_groups": n_shared_ids, "shared_rows": n_shared_rows, "rate": round(rate, 4)},
                            recommendation=f"Use GroupKFold / GroupShuffleSplit keyed on '{gcol}'.",
                        )
                    )

            # 1e. Temporal lookahead across splits
            if bundle.time_col and bundle.time_col in common_cols:
                tcol = bundle.time_col
                ref_t = pd.to_datetime(ref_df[tcol], errors="coerce").dropna()
                cur_t = pd.to_datetime(df[tcol], errors="coerce").dropna()
                if not ref_t.empty and not cur_t.empty:
                    if ref_t.max() > cur_t.min():
                        n_future = int((ref_t > cur_t.min()).sum())
                        issues.append(
                            Issue(
                                category=self.category,
                                code="TEMPORAL_SPLIT_LEAKAGE",
                                severity=Severity.CRITICAL,
                                title="Temporal lookahead: reference split overlaps/post-dates evaluation split",
                                description=(
                                    f"Reference max timestamp ({ref_t.max()}) is later than evaluation min timestamp "
                                    f"({cur_t.min()}); {n_future} reference row(s) fall after evaluation start."
                                ),
                                affected_columns=[tcol],
                                metrics={"ref_max": str(ref_t.max()), "cur_min": str(cur_t.min()), "n_future_rows": n_future},
                                recommendation="Enforce strict chronological train/test cutoff on timestamp column.",
                            )
                        )

        # ------------------------------------------------------------------
        # 2. Feature-to-Target leakage (when target_col is specified)
        # ------------------------------------------------------------------
        suspicious_features: Dict[str, Dict[str, Any]] = {}
        if bundle.target_col and bundle.target_col in df.columns:
            tcol = bundle.target_col
            tcs = bundle.schema[tcol]
            y_raw = df[tcol]
            valid_y = y_raw.dropna()

            if len(valid_y) >= 10 and valid_y.nunique() >= 2:
                is_binary_target = tcs.role == ColumnRole.BOOLEAN or valid_y.nunique() == 2
                # Treat small integer class labels (e.g., 0/1/2) as multiclass categorical rather than continuous regression
                is_integer_class_target = pd.api.types.is_integer_dtype(y_raw) and valid_y.nunique() <= 15
                is_numeric_target = tcs.role == ColumnRole.NUMERIC and not is_binary_target and not is_integer_class_target

                if is_binary_target:
                    y_codes, _ = pd.factorize(y_raw, sort=True)
                elif is_numeric_target:
                    y_num = pd.to_numeric(y_raw, errors="coerce")

                for col, cs in bundle.schema.items():
                    if cs.is_target or cs.is_group or cs.role in (ColumnRole.CONSTANT, ColumnRole.ARRAY, ColumnRole.TEXT):
                        continue

                    # Check ID-to-target correlation (batch/ordering leakage!)
                    if cs.role == ColumnRole.IDENTIFIER:
                        if pd.api.types.is_numeric_dtype(df[col]) and (is_numeric_target or is_binary_target):
                            sub_x = safe_numeric_series(df[col])
                            y_aligned = pd.to_numeric(y_raw.loc[sub_x.index], errors="coerce") if is_numeric_target else pd.Series(y_codes, index=df.index).loc[sub_x.index]
                            both = pd.concat([sub_x, y_aligned], axis=1).dropna()
                            if len(both) >= 10 and both.iloc[:, 0].std() > 0 and both.iloc[:, 1].std() > 0:
                                corr = float(abs(both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman")))
                                if corr >= lcfg.target_corr_warn:
                                    suspicious_features[col] = {"type": "id_target_correlation", "spearman_r": round(corr, 4)}
                        continue

                    # Numeric features
                    if cs.role == ColumnRole.NUMERIC:
                        x_num = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                        if is_numeric_target:
                            both = pd.concat([x_num, y_num], axis=1).dropna()
                            if len(both) >= 10 and both.iloc[:, 0].std() > 0 and both.iloc[:, 1].std() > 0:
                                pearson_r = float(abs(both.iloc[:, 0].corr(both.iloc[:, 1], method="pearson")))
                                spearman_r = float(abs(both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman")))
                                best_r = max(pearson_r, spearman_r)
                                if best_r >= lcfg.target_corr_warn or (LEAKAGE_NAME_RE.search(col) and best_r >= 0.65):
                                    suspicious_features[col] = {
                                        "type": "numeric_target_correlation",
                                        "pearson_r": round(pearson_r, 4),
                                        "spearman_r": round(spearman_r, 4),
                                    }
                                else:
                                    # Non-linear single-feature R^2 via shallow tree
                                    X_1d = both.iloc[:, 0].to_numpy().reshape(-1, 1)
                                    y_1d = both.iloc[:, 1].to_numpy()
                                    if len(X_1d) >= 40:
                                        reg = DecisionTreeRegressor(max_depth=3, random_state=self.config.random_state)
                                        r2 = float(np.mean(cross_val_score(reg, X_1d, y_1d, cv=3, scoring="r2")))
                                        if r2 >= lcfg.single_feature_r2_warn:
                                            suspicious_features[col] = {"type": "single_feature_r2", "cv_r2": round(r2, 4)}
                        elif is_binary_target:
                            y_s = pd.Series(y_codes, index=df.index)
                            mask = x_num.notna() & (y_s >= 0)
                            if mask.sum() >= 10 and y_s[mask].nunique() == 2:
                                try:
                                    auc = float(roc_auc_score(y_s[mask], x_num[mask]))
                                    auc = max(auc, 1.0 - auc)
                                    if auc >= lcfg.single_feature_auc_warn or (LEAKAGE_NAME_RE.search(col) and auc >= 0.80):
                                        suspicious_features[col] = {"type": "single_feature_auc", "roc_auc": round(auc, 4)}
                                except Exception:
                                    pass
                        else:
                            # Multi-class target with numeric feature
                            y_s = y_raw.astype(str)
                            mask = x_num.notna() & y_raw.notna()
                            if mask.sum() >= 40:
                                clf = DecisionTreeClassifier(max_depth=3, random_state=self.config.random_state)
                                try:
                                    acc = float(np.mean(cross_val_score(clf, x_num[mask].to_numpy().reshape(-1, 1), y_s[mask], cv=3)))
                                    maj = float(y_s[mask].value_counts(normalize=True).iloc[0])
                                    if acc >= 0.985 and maj < 0.85:
                                        suspicious_features[col] = {"type": "single_feature_multiclass_acc", "cv_acc": round(acc, 4)}
                                except Exception:
                                    pass

                    # Categorical / Boolean features: check conditional entropy H(Y|X)/H(Y)
                    elif cs.role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN) and cs.n_unique < 0.5 * n_rows:
                        mask = df[col].notna() & y_raw.notna()
                        if mask.sum() >= 20:
                            ce_ratio = _conditional_entropy_ratio(df.loc[mask, col], y_raw.loc[mask])
                            if ce_ratio <= 0.05:
                                suspicious_features[col] = {
                                    "type": "deterministic_target_mapping",
                                    "cond_entropy_ratio": round(ce_ratio, 4),
                                }

                    # Post-event datetime leakage: missingness aligned with target
                    elif cs.role == ColumnRole.DATETIME and not cs.is_time and cs.missing_rate > 0.05:
                        miss_ind = df[col].isna().astype(int)
                        if is_binary_target:
                            y_s = pd.Series(y_codes, index=df.index)
                            mask = y_s >= 0
                            if mask.sum() >= 10 and y_s[mask].nunique() == 2:
                                try:
                                    auc = float(roc_auc_score(y_s[mask], miss_ind[mask]))
                                    auc = max(auc, 1.0 - auc)
                                    if auc >= lcfg.single_feature_auc_warn:
                                        suspicious_features[col] = {
                                            "type": "post_event_datetime_missingness",
                                            "missingness_roc_auc": round(auc, 4),
                                        }
                                except Exception:
                                    pass

        if suspicious_features:
            high_risk = [
                c
                for c, m in suspicious_features.items()
                if m.get("pearson_r", 0) >= lcfg.target_corr_high
                or m.get("spearman_r", 0) >= lcfg.target_corr_high
                or m.get("roc_auc", 0) >= lcfg.single_feature_auc_high
                or m.get("missingness_roc_auc", 0) >= lcfg.single_feature_auc_high
                or m.get("cond_entropy_ratio", 1.0) <= 0.01
                or m.get("cv_r2", 0) >= lcfg.single_feature_r2_high
            ]
            issues.append(
                Issue(
                    category=self.category,
                    code="POTENTIAL_TARGET_LEAKAGE",
                    severity=Severity.CRITICAL if high_risk else Severity.HIGH,
                    title="Features with suspiciously high target predictive power (potential leakage)",
                    description=(
                        f"{len(suspicious_features)} feature(s) exhibit near-deterministic or suspiciously strong "
                        f"relationships with target '{bundle.target_col}'."
                    ),
                    affected_columns=list(suspicious_features.keys()),
                    metrics=suspicious_features,
                    recommendation="Verify these features are genuinely available at prediction time and not post-outcome proxies.",
                )
            )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "cross_split_overlap_rate": round(cross_overlap_rate, 4),
            "suspicious_target_features": len(suspicious_features),
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
