"""Smart feature analysis: correlations, VIF multicollinearity, low-info features, importance, and class imbalance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LinearRegression

from .ingest import build_bundle
from .types import ColumnRole, DatasetBundle


@dataclass
class FeatureAnalysisResult:
    """Comprehensive feature diagnostics and importance summary."""

    high_correlation_pairs: List[Dict[str, Any]] = field(default_factory=list)
    vif_scores: Dict[str, float] = field(default_factory=dict)
    multicollinear_features: List[str] = field(default_factory=list)
    low_information_features: List[str] = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    mutual_information: Dict[str, float] = field(default_factory=dict)
    irrelevant_predictors: List[str] = field(default_factory=list)
    class_imbalance: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "high_correlation_pairs": self.high_correlation_pairs,
            "vif_scores": self.vif_scores,
            "multicollinear_features": self.multicollinear_features,
            "low_information_features": self.low_information_features,
            "feature_importance": self.feature_importance,
            "mutual_information": self.mutual_information,
            "irrelevant_predictors": self.irrelevant_predictors,
            "class_imbalance": self.class_imbalance,
        }


class SmartFeatureAnalyzer:
    """Evaluates multicollinearity, feature importance, information content, and target imbalance."""

    def __init__(
        self,
        corr_threshold: float = 0.85,
        vif_threshold: float = 10.0,
        imbalance_ratio_warn: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self.corr_threshold = corr_threshold
        self.vif_threshold = vif_threshold
        self.imbalance_ratio_warn = imbalance_ratio_warn
        self.random_state = random_state

    def analyze(self, data: Any, target: Optional[str] = None) -> FeatureAnalysisResult:
        bundle = data if isinstance(data, DatasetBundle) else build_bundle(data, target=target)
        df = bundle.df
        res = FeatureAnalysisResult()

        num_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False)
        active_num: List[str] = []
        if num_cols:
            num_df = df[num_cols[:40]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            var = num_df.var()
            active_num = var[var > 1e-12].index.tolist()

            if len(active_num) >= 2:
                corr = num_df[active_num].corr().abs()
                for i in range(len(active_num)):
                    for j in range(i + 1, len(active_num)):
                        val = corr.iloc[i, j]
                        if pd.notna(val) and float(val) >= self.corr_threshold:
                            res.high_correlation_pairs.append(
                                {"feature_a": active_num[i], "feature_b": active_num[j], "abs_corr": round(float(val), 4)}
                            )

                # VIF calculation on median-imputed active numeric matrix
                filled = num_df[active_num].fillna(num_df[active_num].median()).dropna()
                if len(filled) >= max(10, len(active_num) + 2):
                    X_mat = filled.to_numpy(dtype=np.float64)
                    for idx, col in enumerate(active_num):
                        y_col = X_mat[:, idx]
                        X_other = np.delete(X_mat, idx, axis=1)
                        if X_other.shape[1] == 0:
                            continue
                        reg = LinearRegression().fit(X_other, y_col)
                        r2 = float(reg.score(X_other, y_col))
                        vif = float("inf") if r2 >= 0.9999 else 1.0 / max(1.0 - r2, 1e-6)
                        res.vif_scores[col] = round(min(vif, 9999.0), 3)
                        if vif >= self.vif_threshold:
                            res.multicollinear_features.append(col)

        # Low-information features (constant or >99% dominant value)
        for col, cs in bundle.schema.items():
            if cs.is_target or cs.role == ColumnRole.ARRAY:
                continue
            if cs.role == ColumnRole.CONSTANT:
                res.low_information_features.append(col)
            else:
                non_null = df[col].dropna()
                if len(non_null) >= 20:
                    try:
                        if float(non_null.value_counts(normalize=True).iloc[0]) >= 0.99:
                            res.low_information_features.append(col)
                    except TypeError:
                        pass

        # Target-aware feature importance, MI, irrelevant predictors, and class imbalance
        tcol = target or bundle.target_col
        if tcol and tcol in df.columns:
            y_raw = df[tcol]
            valid_mask = y_raw.notna()
            y_valid = y_raw[valid_mask]
            tcs = bundle.schema[tcol]
            is_classification = (tcs.role != ColumnRole.NUMERIC) or (y_valid.nunique() <= 15)

            if is_classification and y_valid.nunique() >= 2:
                vc = y_valid.astype(str).value_counts()
                maj = int(vc.iloc[0])
                min_c = int(vc.iloc[-1])
                ratio = float(maj / max(min_c, 1))
                res.class_imbalance = {
                    "class_counts": vc.to_dict(),
                    "majority_class": str(vc.index[0]),
                    "minority_class": str(vc.index[-1]),
                    "imbalance_ratio": round(ratio, 3),
                    "is_imbalanced": ratio >= self.imbalance_ratio_warn,
                }

            # Encode candidate predictors
            pred_cols = [
                c
                for c, cs in bundle.schema.items()
                if not cs.is_target
                and not cs.is_group
                and cs.role in (ColumnRole.NUMERIC, ColumnRole.BOOLEAN, ColumnRole.CATEGORICAL)
            ]
            if pred_cols and len(y_valid) >= 20 and y_valid.nunique() >= 2:
                X_enc = pd.DataFrame(index=y_valid.index)
                for c in pred_cols[:40]:
                    s = df.loc[y_valid.index, c]
                    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                        num = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
                        med = num.median()
                        X_enc[c] = num.fillna(0.0 if pd.isna(med) else med)
                    else:
                        codes, _ = pd.factorize(s.astype(str), sort=False)
                        X_enc[c] = codes

                if not X_enc.empty:
                    X_arr = X_enc.to_numpy(dtype=np.float64)
                    if is_classification:
                        y_enc, _ = pd.factorize(y_valid, sort=True)
                        mi = mutual_info_classif(X_arr, y_enc, random_state=self.random_state)
                        model = RandomForestClassifier(
                            n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=1
                        )
                        model.fit(X_arr, y_enc)
                    else:
                        y_enc = pd.to_numeric(y_valid, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                        mi = mutual_info_regression(X_arr, y_enc, random_state=self.random_state)
                        model = RandomForestRegressor(
                            n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=1
                        )
                        model.fit(X_arr, y_enc)

                    imp_pairs = sorted(
                        zip(X_enc.columns.tolist(), model.feature_importances_.tolist()),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                    res.feature_importance = {k: round(float(v), 5) for k, v in imp_pairs}
                    mi_pairs = sorted(
                        zip(X_enc.columns.tolist(), mi.tolist()),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                    res.mutual_information = {k: round(float(v), 5) for k, v in mi_pairs}

                    for col in X_enc.columns:
                        if res.feature_importance.get(col, 0.0) < 0.01 and res.mutual_information.get(col, 0.0) < 0.01:
                            res.irrelevant_predictors.append(col)

        return res


def analyze_features(data: Any, target: Optional[str] = None, **kwargs: Any) -> FeatureAnalysisResult:
    """Convenience wrapper for smart feature analysis."""
    return SmartFeatureAnalyzer(**kwargs).analyze(data, target=target)
