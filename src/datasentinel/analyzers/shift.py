"""Distribution shift analyzer: PSI, KS, Wasserstein, JSD, Chi2, OOV, and Adversarial Validation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Severity
from .base import BaseAnalyzer, compute_category_score, safe_numeric_series


def _compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index using reference quantile bins."""
    if len(ref) < 2 or len(cur) < 2:
        return 0.0
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _compute_categorical_jsd_and_chi2(
    ref_series: pd.Series, cur_series: pd.Series
) -> Tuple[float, float, float]:
    """Return (jsd, chi2_pvalue, unseen_rate) for two categorical series."""
    ref_vc = ref_series.dropna().astype(str).value_counts()
    cur_vc = cur_series.dropna().astype(str).value_counts()
    if ref_vc.empty or cur_vc.empty:
        return 0.0, 1.0, 0.0

    unseen_cats = set(cur_vc.index) - set(ref_vc.index)
    unseen_rate = float(cur_vc[list(unseen_cats)].sum() / cur_vc.sum()) if unseen_cats else 0.0

    all_cats = sorted(set(ref_vc.index) | set(cur_vc.index))
    ref_aligned = np.array([ref_vc.get(c, 0) for c in all_cats], dtype=np.float64)
    cur_aligned = np.array([cur_vc.get(c, 0) for c in all_cats], dtype=np.float64)

    ref_probs = ref_aligned / ref_aligned.sum()
    cur_probs = cur_aligned / cur_aligned.sum()
    jsd = float(jensenshannon(ref_probs, cur_probs, base=2.0) ** 2)  # JSD bounded in [0, 1]

    # Chi-square contingency test (filter zero-sum categories)
    mask = (ref_aligned + cur_aligned) > 0
    if mask.sum() >= 2:
        contingency = np.vstack([ref_aligned[mask], cur_aligned[mask]])
        try:
            _, p_val, _, _ = stats.chi2_contingency(contingency)
        except Exception:
            p_val = 1.0
    else:
        p_val = 1.0

    return jsd, float(p_val), unseen_rate


class DistributionShiftAnalyzer(BaseAnalyzer):
    """Detects covariate, prior/label, text, and multivariate distribution shifts."""

    category = "shift"

    def _prepare_comparison_frames(
        self, bundle: DatasetBundle
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str]:
        if bundle.reference_df is not None:
            return bundle.reference_df, bundle.df, "reference_vs_current"

        df = bundle.df
        if len(df) < 40:
            return None, None, "insufficient_rows"

        if bundle.time_col and bundle.time_col in df.columns:
            parsed = pd.to_datetime(df[bundle.time_col], errors="coerce")
            valid_idx = parsed.dropna().sort_values().index
            if len(valid_idx) >= 40:
                ordered = df.loc[valid_idx]
                split_pt = int(len(ordered) * self.config.shift.internal_split_ratio)
                return ordered.iloc[:split_pt], ordered.iloc[split_pt:], "internal_temporal_split"

        split_pt = int(len(df) * self.config.shift.internal_split_ratio)
        return df.iloc[:split_pt], df.iloc[split_pt:], "internal_order_split"

    def _adversarial_auc(
        self, ref_df: pd.DataFrame, cur_df: pd.DataFrame, feature_cols: List[str]
    ) -> Optional[float]:
        """Train a lightweight classifier to distinguish reference vs current splits."""
        if not feature_cols:
            return None

        # Sample up to 3000 rows per split for speed
        max_per_split = 3000
        r_sub = ref_df[feature_cols].sample(min(len(ref_df), max_per_split), random_state=self.config.random_state).copy()
        c_sub = cur_df[feature_cols].sample(min(len(cur_df), max_per_split), random_state=self.config.random_state).copy()
        if len(r_sub) < 20 or len(c_sub) < 20:
            return None

        X = pd.concat([r_sub, c_sub], axis=0, ignore_index=True)
        y = np.concatenate([np.zeros(len(r_sub), dtype=int), np.ones(len(c_sub), dtype=int)])

        # Encode numeric + frequency-encode low/medium cardinality categoricals
        X_enc = pd.DataFrame(index=X.index)
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
                vals = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                med = vals.median()
                X_enc[col] = vals.fillna(0.0 if pd.isna(med) else med)
            else:
                codes, _ = pd.factorize(X[col].astype(str), sort=False)
                X_enc[col] = codes

        if X_enc.shape[1] == 0:
            return None

        clf = RandomForestClassifier(
            n_estimators=40, max_depth=6, random_state=self.config.random_state, n_jobs=1
        )
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.config.random_state)
        try:
            scores = cross_val_score(clf, X_enc.to_numpy(dtype=np.float64), y, cv=cv, scoring="roc_auc")
            return float(np.mean(scores))
        except Exception:
            return None

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        scfg = self.config.shift
        ref_df, cur_df, mode = self._prepare_comparison_frames(bundle)
        if ref_df is None or cur_df is None or ref_df.empty or cur_df.empty:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="At least 40 rows (or a reference split) are required for distribution shift analysis.",
                summary_metrics={"comparison_mode": mode},
            )

        is_external = mode == "reference_vs_current"
        issues: List[Issue] = []
        common_cols = [c for c in bundle.df.columns if c in ref_df.columns]

        drifted_numeric: Dict[str, Dict[str, float]] = {}
        drifted_categorical: Dict[str, Dict[str, float]] = {}
        unseen_cat_cols: Dict[str, float] = {}
        drifted_text: Dict[str, Dict[str, float]] = {}
        adv_feature_cols: List[str] = []

        for col in common_cols:
            cs = bundle.schema.get(col)
            if cs is None or cs.role in (ColumnRole.IDENTIFIER, ColumnRole.CONSTANT, ColumnRole.ARRAY):
                continue

            if cs.is_target:
                # Target / label shift handled separately below
                continue

            if cs.role == ColumnRole.NUMERIC:
                adv_feature_cols.append(col)
                r_num = safe_numeric_series(ref_df[col]).to_numpy()
                c_num = safe_numeric_series(cur_df[col]).to_numpy()
                if len(r_num) < 15 or len(c_num) < 15:
                    continue
                eff_bins = min(scfg.n_bins, max(4, min(len(r_num), len(c_num)) // 25))
                psi = _compute_psi(r_num, c_num, n_bins=eff_bins)
                ks_stat, ks_p = stats.ks_2samp(r_num, c_num)
                r_std = float(np.std(r_num))
                wass = float(stats.wasserstein_distance(r_num, c_num) / (r_std if r_std > 1e-12 else 1.0))

                if is_external or mode == "internal_temporal_split":
                    is_shifted = psi >= scfg.psi_warn or (ks_p < scfg.ks_alpha and wass >= 0.15)
                else:
                    # Guard against finite-sample noise on unlabelled internal order splits
                    is_shifted = (psi >= scfg.psi_high and ks_p < scfg.ks_alpha) or (psi >= scfg.psi_warn and ks_p < scfg.ks_alpha and wass >= 0.25)

                if is_shifted:
                    drifted_numeric[col] = {
                        "psi": round(psi, 4),
                        "ks_stat": round(float(ks_stat), 4),
                        "ks_pvalue": float(f"{ks_p:.3e}"),
                        "norm_wasserstein": round(wass, 4),
                    }

            elif cs.role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN):
                adv_feature_cols.append(col)
                jsd, p_val, unseen = _compute_categorical_jsd_and_chi2(ref_df[col], cur_df[col])
                if unseen >= scfg.unseen_category_warn and is_external:
                    unseen_cat_cols[col] = round(unseen, 4)
                if jsd >= scfg.jsd_warn or (p_val < scfg.chi2_alpha and jsd >= 0.03):
                    drifted_categorical[col] = {
                        "jsd": round(jsd, 4),
                        "chi2_pvalue": float(f"{p_val:.3e}"),
                        "unseen_rate": round(unseen, 4),
                    }

            elif cs.role == ColumnRole.TEXT:
                r_len = ref_df[col].dropna().astype(str).str.len().to_numpy()
                c_len = cur_df[col].dropna().astype(str).str.len().to_numpy()
                if len(r_len) >= 15 and len(c_len) >= 15:
                    psi_len = _compute_psi(r_len, c_len, n_bins=scfg.n_bins)
                    ks_stat, ks_p = stats.ks_2samp(r_len, c_len)
                    # Vocabulary OOV check on sample
                    r_tokens = set(" ".join(ref_df[col].dropna().astype(str).head(2000)).lower().split())
                    c_tokens_list = " ".join(cur_df[col].dropna().astype(str).head(2000)).lower().split()
                    oov_rate = (
                        sum(1 for t in c_tokens_list if t not in r_tokens) / max(len(c_tokens_list), 1)
                        if c_tokens_list
                        else 0.0
                    )
                    if psi_len >= scfg.psi_warn or (is_external and oov_rate >= 0.30):
                        drifted_text[col] = {
                            "length_psi": round(psi_len, 4),
                            "length_ks_pvalue": float(f"{ks_p:.3e}"),
                            "vocab_oov_rate": round(oov_rate, 4),
                        }

        scope_label = "between reference and current splits" if is_external else f"across internal sequence ({mode})"

        if drifted_numeric:
            max_psi = max(v["psi"] for v in drifted_numeric.values())
            sev = Severity.HIGH if max_psi >= scfg.psi_high else Severity.MEDIUM
            if not is_external and max_psi < scfg.psi_high:
                sev = Severity.LOW
            issues.append(
                Issue(
                    category=self.category,
                    code="NUMERIC_DISTRIBUTION_SHIFT",
                    severity=sev,
                    title="Numeric feature distribution shift detected",
                    description=(
                        f"{len(drifted_numeric)} numeric feature(s) show significant shift {scope_label} "
                        f"(max PSI={max_psi:.3f})."
                    ),
                    affected_columns=list(drifted_numeric.keys()),
                    metrics=drifted_numeric,
                    recommendation="Investigate upstream data drift, recalibrate models, or retrain with recent data.",
                )
            )

        if drifted_categorical:
            max_jsd = max(v["jsd"] for v in drifted_categorical.values())
            sev = Severity.HIGH if max_jsd >= scfg.jsd_high else Severity.MEDIUM
            if not is_external and max_jsd < scfg.jsd_high:
                sev = Severity.LOW
            issues.append(
                Issue(
                    category=self.category,
                    code="CATEGORICAL_DISTRIBUTION_SHIFT",
                    severity=sev,
                    title="Categorical feature distribution shift detected",
                    description=(
                        f"{len(drifted_categorical)} categorical feature(s) shifted {scope_label} "
                        f"(max JSD={max_jsd:.3f})."
                    ),
                    affected_columns=list(drifted_categorical.keys()),
                    metrics=drifted_categorical,
                    recommendation="Review category frequencies and ensure encoders handle shifting priors.",
                )
            )

        if unseen_cat_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="UNSEEN_CATEGORIES",
                    severity=Severity.MEDIUM,
                    title="Unseen categories in evaluation/current split",
                    description=(
                        f"{len(unseen_cat_cols)} categorical column(s) contain levels absent from the reference split."
                    ),
                    affected_columns=list(unseen_cat_cols.keys()),
                    metrics=unseen_cat_cols,
                    recommendation="Configure encoders with handle_unknown='ignore' or rare-category bucketing.",
                )
            )

        if drifted_text:
            issues.append(
                Issue(
                    category=self.category,
                    code="TEXT_DISTRIBUTION_SHIFT",
                    severity=Severity.MEDIUM,
                    title="Text length or vocabulary shift detected",
                    description=f"{len(drifted_text)} text column(s) show length or vocabulary drift {scope_label}.",
                    affected_columns=list(drifted_text.keys()),
                    metrics=drifted_text,
                    recommendation="Inspect tokenization OOV rates and domain drift in text corpora.",
                )
            )

        # Target / label shift check
        if bundle.target_col and bundle.target_col in common_cols:
            tcol = bundle.target_col
            tcs = bundle.schema[tcol]
            if tcs.role == ColumnRole.NUMERIC:
                r_t = safe_numeric_series(ref_df[tcol]).to_numpy()
                c_t = safe_numeric_series(cur_df[tcol]).to_numpy()
                if len(r_t) >= 15 and len(c_t) >= 15:
                    t_psi = _compute_psi(r_t, c_t, n_bins=scfg.n_bins)
                    _, t_p = stats.ks_2samp(r_t, c_t)
                    if t_psi >= scfg.psi_warn or t_p < scfg.ks_alpha:
                        issues.append(
                            Issue(
                                category=self.category,
                                code="TARGET_DISTRIBUTION_SHIFT",
                                severity=Severity.HIGH if t_psi >= scfg.psi_high else Severity.MEDIUM,
                                title="Target distribution shift (label/concept drift)",
                                description=f"Target '{tcol}' shifted {scope_label} (PSI={t_psi:.3f}, KS p={t_p:.2e}).",
                                affected_columns=[tcol],
                                metrics={"psi": round(t_psi, 4), "ks_pvalue": float(f"{t_p:.3e}")},
                                recommendation="Use stratified splitting or evaluate class/target calibration under shift.",
                            )
                        )
            else:
                jsd, p_val, unseen = _compute_categorical_jsd_and_chi2(ref_df[tcol], cur_df[tcol])
                if jsd >= scfg.jsd_warn or (p_val < scfg.chi2_alpha and jsd >= 0.02) or unseen > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="TARGET_PRIOR_SHIFT",
                            severity=Severity.HIGH if (unseen > 0 or jsd >= scfg.jsd_high) else Severity.MEDIUM,
                            title="Target class prior shift detected",
                            description=(
                                f"Target '{tcol}' class balance shifted {scope_label} "
                                f"(JSD={jsd:.3f}, unseen_rate={unseen:.2%})."
                            ),
                            affected_columns=[tcol],
                            metrics={"jsd": round(jsd, 4), "chi2_pvalue": float(f"{p_val:.3e}"), "unseen_rate": round(unseen, 4)},
                            recommendation="Check sampling strategy (use stratified splits) and recalibrate predicted probabilities.",
                        )
                    )

        # Multivariate Adversarial Validation
        adv_auc = self._adversarial_auc(ref_df, cur_df, adv_feature_cols)
        if adv_auc is not None and adv_auc >= scfg.adversarial_auc_warn:
            sev = Severity.HIGH if adv_auc >= scfg.adversarial_auc_high else Severity.MEDIUM
            if not is_external and adv_auc < scfg.adversarial_auc_high:
                sev = Severity.LOW
            issues.append(
                Issue(
                    category=self.category,
                    code="MULTIVARIATE_COVARIATE_SHIFT",
                    severity=sev,
                    title="Multivariate covariate shift detected (Adversarial Validation)",
                    description=(
                        f"A classifier separates the two splits with ROC-AUC={adv_auc:.3f} "
                        f"{scope_label}, indicating joint feature distribution shift."
                    ),
                    affected_columns=adv_feature_cols,
                    metrics={"adversarial_roc_auc": round(adv_auc, 4)},
                    recommendation="Inspect top discriminating features; verify dataset was shuffled or reweight training samples.",
                )
            )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "comparison_mode": mode,
            "drifted_numeric_cols": len(drifted_numeric),
            "drifted_categorical_cols": len(drifted_categorical),
            "drifted_text_cols": len(drifted_text),
            "adversarial_roc_auc": round(adv_auc, 4) if adv_auc is not None else None,
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
