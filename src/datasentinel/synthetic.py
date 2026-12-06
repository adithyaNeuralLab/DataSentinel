"""Synthetic data validation: marginal fidelity, correlation preservation, privacy DCR, and TSTR utility."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .analyzers.base import safe_numeric_series
from .analyzers.shift import _compute_psi
from .ingest import build_bundle
from .types import ColumnRole


@dataclass
class SyntheticValidationReport:
    """Fidelity, correlation preservation, privacy leakage, and utility report for synthetic data."""

    overall_fidelity_score: float
    marginal_similarity_score: float
    correlation_preservation_score: float
    privacy_preservation_score: float
    exact_memorized_rate: float
    median_dcr: Optional[float]
    tstr_utility_ratio: Optional[float] = None
    column_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_fidelity_score": round(self.overall_fidelity_score, 2),
            "marginal_similarity_score": round(self.marginal_similarity_score, 2),
            "correlation_preservation_score": round(self.correlation_preservation_score, 2),
            "privacy_preservation_score": round(self.privacy_preservation_score, 2),
            "exact_memorized_rate": round(self.exact_memorized_rate, 4),
            "median_dcr": round(self.median_dcr, 4) if self.median_dcr is not None else None,
            "tstr_utility_ratio": round(self.tstr_utility_ratio, 4) if self.tstr_utility_ratio is not None else None,
            "column_metrics": self.column_metrics,
            "warnings": self.warnings,
        }


class SyntheticDataValidator:
    """Evaluates synthetic datasets against real/reference datasets."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def validate(
        self,
        real_data: Any,
        synthetic_data: Any,
        target: Optional[str] = None,
    ) -> SyntheticValidationReport:
        bundle = build_bundle(synthetic_data, reference=real_data, target=target)
        syn_df = bundle.df
        real_df = bundle.reference_df
        if real_df is None or real_df.empty or syn_df.empty:
            raise ValueError("Both real and synthetic datasets must be non-empty.")

        common_cols = [c for c in real_df.columns if c in syn_df.columns]
        col_metrics: Dict[str, Dict[str, float]] = {}
        sim_scores: list[float] = []
        warnings: list[str] = []

        # 1. Marginal distribution fidelity
        for col in common_cols:
            cs = bundle.schema.get(col)
            if cs is None or cs.role in (ColumnRole.IDENTIFIER, ColumnRole.ARRAY):
                continue
            if cs.role == ColumnRole.NUMERIC:
                r_num = safe_numeric_series(real_df[col]).to_numpy()
                s_num = safe_numeric_series(syn_df[col]).to_numpy()
                if len(r_num) >= 10 and len(s_num) >= 10:
                    ks_stat, ks_p = stats.ks_2samp(r_num, s_num)
                    psi = _compute_psi(r_num, s_num)
                    col_score = max(0.0, 100.0 * (1.0 - min(1.0, ks_stat)))
                    sim_scores.append(col_score)
                    col_metrics[col] = {
                        "ks_stat": round(float(ks_stat), 4),
                        "ks_pvalue": float(f"{ks_p:.3e}"),
                        "psi": round(psi, 4),
                        "fidelity_score": round(col_score, 2),
                    }
            elif cs.role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN):
                r_vc = real_df[col].dropna().astype(str).value_counts(normalize=True)
                s_vc = syn_df[col].dropna().astype(str).value_counts(normalize=True)
                cats = sorted(set(r_vc.index) | set(s_vc.index))
                if cats:
                    p = np.array([r_vc.get(k, 0.0) for k in cats])
                    q = np.array([s_vc.get(k, 0.0) for k in cats])
                    jsd = float(jensenshannon(p, q, base=2.0) ** 2)
                    col_score = max(0.0, 100.0 * (1.0 - min(1.0, jsd)))
                    sim_scores.append(col_score)
                    col_metrics[col] = {"jsd": round(jsd, 4), "fidelity_score": round(col_score, 2)}

        marginal_score = float(np.mean(sim_scores)) if sim_scores else 100.0

        # 2. Correlation matrix preservation
        num_cols = [c for c in bundle.columns_by_role(ColumnRole.NUMERIC, include_target=True) if c in common_cols]
        corr_score = 100.0
        if len(num_cols) >= 2:
            r_corr = real_df[num_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
            s_corr = syn_df[num_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
            diff_mae = float(np.mean(np.abs(r_corr - s_corr)))
            corr_score = max(0.0, min(100.0, 100.0 * (1.0 - diff_mae)))
            if diff_mae > 0.20:
                warnings.append(f"Pairwise correlation matrix drifted (MAE={diff_mae:.3f}).")

        # 3. Privacy memorization leakage: exact copy rate + Distance to Closest Record (DCR)
        r_hash = set(pd.util.hash_pandas_object(real_df[common_cols].astype(str), index=False).tolist())
        s_hash = pd.util.hash_pandas_object(syn_df[common_cols].astype(str), index=False)
        exact_copy_rate = float(s_hash.isin(r_hash).mean())
        if exact_copy_rate > 0.01:
            warnings.append(f"{exact_copy_rate:.2%} of synthetic rows are exact copies of real rows (privacy risk).")

        median_dcr: Optional[float] = None
        privacy_score = max(0.0, 100.0 * (1.0 - min(1.0, exact_copy_rate * 5.0)))
        if num_cols and len(real_df) >= 10 and len(syn_df) >= 10:
            r_num_mat = real_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).head(3000)
            s_num_mat = syn_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).head(3000)
            scaler = StandardScaler().fit(r_num_mat.to_numpy(dtype=np.float64))
            r_scaled = scaler.transform(r_num_mat.to_numpy(dtype=np.float64))
            s_scaled = scaler.transform(s_num_mat.to_numpy(dtype=np.float64))
            nn = NearestNeighbors(n_neighbors=1, n_jobs=1).fit(r_scaled)
            dists, _ = nn.kneighbors(s_scaled)
            median_dcr = float(np.median(dists))
            near_zero_rate = float((dists.ravel() < 1e-3).mean())
            if near_zero_rate > 0.05:
                privacy_score = min(privacy_score, max(0.0, 100.0 * (1.0 - near_zero_rate)))
                warnings.append(f"{near_zero_rate:.2%} synthetic records sit within DCR < 1e-3 of real records.")

        # 4. TSTR utility proxy (Train on Synthetic, Test on Real)
        tstr_ratio: Optional[float] = None
        tcol = target or bundle.target_col
        if tcol and tcol in common_cols and len(real_df) >= 40 and len(syn_df) >= 40:
            feat_cols = [c for c in num_cols if c != tcol]
            if feat_cols:
                r_clean = real_df[feat_cols + [tcol]].dropna()
                s_clean = syn_df[feat_cols + [tcol]].dropna()
                if len(r_clean) >= 30 and len(s_clean) >= 30 and r_clean[tcol].nunique() >= 2:
                    split = len(r_clean) // 2
                    r_tr, r_te = r_clean.iloc[:split], r_clean.iloc[split:]
                    is_clf = r_clean[tcol].nunique() <= 15
                    if is_clf:
                        m_real = RandomForestClassifier(n_estimators=40, random_state=self.random_state, n_jobs=1)
                        m_syn = RandomForestClassifier(n_estimators=40, random_state=self.random_state, n_jobs=1)
                        m_real.fit(r_tr[feat_cols], r_tr[tcol])
                        m_syn.fit(s_clean[feat_cols], s_clean[tcol])
                        trtr = float(accuracy_score(r_te[tcol], m_real.predict(r_te[feat_cols])))
                        tstr = float(accuracy_score(r_te[tcol], m_syn.predict(r_te[feat_cols])))
                    else:
                        m_real = RandomForestRegressor(n_estimators=40, random_state=self.random_state, n_jobs=1)
                        m_syn = RandomForestRegressor(n_estimators=40, random_state=self.random_state, n_jobs=1)
                        m_real.fit(r_tr[feat_cols], r_tr[tcol])
                        m_syn.fit(s_clean[feat_cols], s_clean[tcol])
                        trtr = max(0.01, float(r2_score(r_te[tcol], m_real.predict(r_te[feat_cols]))))
                        tstr = float(r2_score(r_te[tcol], m_syn.predict(r_te[feat_cols])))
                    if trtr > 0:
                        tstr_ratio = max(0.0, min(1.5, tstr / trtr))

        overall = 0.40 * marginal_score + 0.30 * corr_score + 0.30 * privacy_score
        return SyntheticValidationReport(
            overall_fidelity_score=overall,
            marginal_similarity_score=marginal_score,
            correlation_preservation_score=corr_score,
            privacy_preservation_score=privacy_score,
            exact_memorized_rate=exact_copy_rate,
            median_dcr=median_dcr,
            tstr_utility_ratio=tstr_ratio,
            column_metrics=col_metrics,
            warnings=warnings,
        )


def validate_synthetic(
    real_data: Any, synthetic_data: Any, target: Optional[str] = None, **kwargs: Any
) -> SyntheticValidationReport:
    """Convenience wrapper to validate synthetic data against real data."""
    return SyntheticDataValidator(**kwargs).validate(real_data, synthetic_data, target=target)
