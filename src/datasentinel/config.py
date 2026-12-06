"""Configuration dataclasses for DataSentinel analyzers and scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class QualityConfig:
    """Thresholds for data quality checks."""

    missing_warn_rate: float = 0.05
    missing_high_rate: float = 0.30
    near_constant_threshold: float = 0.99
    high_cardinality_ratio: float = 0.90
    high_cardinality_min_unique: int = 50
    skewness_threshold: float = 3.0
    zero_inflation_threshold: float = 0.80
    min_text_length: int = 3
    check_sentinel_values: bool = True


@dataclass
class ShiftConfig:
    """Thresholds for distribution shift detection."""

    psi_warn: float = 0.10
    psi_high: float = 0.25
    ks_alpha: float = 0.01
    chi2_alpha: float = 0.01
    jsd_warn: float = 0.10
    jsd_high: float = 0.25
    unseen_category_warn: float = 0.02
    adversarial_auc_warn: float = 0.65
    adversarial_auc_high: float = 0.80
    internal_split_ratio: float = 0.5
    n_bins: int = 10


@dataclass
class OutlierConfig:
    """Thresholds for univariate and multivariate outlier detection."""

    iqr_multiplier: float = 1.5
    extreme_iqr_multiplier: float = 3.0
    mad_z_threshold: float = 3.5
    outlier_rate_warn: float = 0.02
    outlier_rate_high: float = 0.10
    isolation_forest_contamination: float = 0.05
    max_multivariate_rows: int = 10000
    rare_category_threshold: float = 0.005


@dataclass
class DuplicateConfig:
    """Thresholds for exact and near-duplicate detection."""

    duplicate_rate_warn: float = 0.01
    duplicate_rate_high: float = 0.05
    near_dup_numeric_eps: float = 1e-4
    near_dup_text_similarity: float = 0.90
    near_dup_image_hamming: int = 5
    max_near_dup_rows: int = 5000


@dataclass
class LeakageConfig:
    """Thresholds for potential data leakage detection."""

    target_corr_warn: float = 0.85
    target_corr_high: float = 0.95
    single_feature_auc_warn: float = 0.92
    single_feature_auc_high: float = 0.98
    single_feature_r2_warn: float = 0.85
    single_feature_r2_high: float = 0.95
    cross_split_overlap_warn: float = 0.001
    cross_split_overlap_high: float = 0.02


@dataclass
class InconsistencyConfig:
    """Thresholds for feature inconsistency checks."""

    collinearity_threshold: float = 0.98
    mixed_type_warn_rate: float = 0.005
    rare_negative_max_rate: float = 0.05
    max_scale_ratio: float = 100.0
    irregular_time_cv_threshold: float = 0.25


@dataclass
class SentinelConfig:
    """Master configuration for DataSentinel reliability analysis."""

    quality: QualityConfig = field(default_factory=QualityConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    outliers: OutlierConfig = field(default_factory=OutlierConfig)
    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
    leakage: LeakageConfig = field(default_factory=LeakageConfig)
    inconsistencies: InconsistencyConfig = field(default_factory=InconsistencyConfig)

    # Global operational parameters
    max_sample_rows: Optional[int] = 50000
    random_state: int = 42
    reliable_score_threshold: float = 75.0
    category_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "quality": 0.20,
            "shift": 0.15,
            "outliers": 0.15,
            "duplicates": 0.15,
            "leakage": 0.20,
            "inconsistencies": 0.15,
        }
    )
