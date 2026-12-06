"""Recommendation engine and automated model-readiness assessment across ML tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .features import SmartFeatureAnalyzer
from .report import ReliabilityReport
from .stats_validation import StatisticalValidator
from .types import ColumnRole, Modality, Severity


@dataclass
class TaskReadiness:
    """Suitability score and blockers for a specific ML task family."""

    task: str
    score: float
    ready: bool
    blockers: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "score": round(self.score, 2),
            "ready": self.ready,
            "blockers": self.blockers,
            "notes": self.notes,
        }


@dataclass
class ReadinessAndRecommendations:
    """Combined preprocessing recommendations and per-task model readiness assessment."""

    preprocessing_recommendations: List[str] = field(default_factory=list)
    feature_engineering_recommendations: List[str] = field(default_factory=list)
    sampling_recommendations: List[str] = field(default_factory=list)
    statistical_test_recommendations: List[str] = field(default_factory=list)
    task_readiness: Dict[str, TaskReadiness] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preprocessing_recommendations": self.preprocessing_recommendations,
            "feature_engineering_recommendations": self.feature_engineering_recommendations,
            "sampling_recommendations": self.sampling_recommendations,
            "statistical_test_recommendations": self.statistical_test_recommendations,
            "task_readiness": {k: v.to_dict() for k, v in self.task_readiness.items()},
        }


class RecommendationAndReadinessEngine:
    """Synthesizes actionable preprocessing strategies and evaluates model readiness per ML task."""

    def evaluate(self, report: ReliabilityReport) -> ReadinessAndRecommendations:
        bundle = report.bundle
        df = bundle.df
        out = ReadinessAndRecommendations()
        issue_codes = {i.code for i in report.issues}

        # 1. Preprocessing recommendations
        if "HIGH_MISSING_COLUMNS" in issue_codes or "MODERATE_MISSING_COLUMNS" in issue_codes:
            out.preprocessing_recommendations.append(
                "Impute missing numeric values with median (+ missingness indicator flags) and categoricals with mode/'MISSING'."
            )
        if "SENTINEL_PLACEHOLDERS" in issue_codes or "INFINITE_VALUES" in issue_codes:
            out.preprocessing_recommendations.append(
                "Normalize sentinel tokens ('N/A', '?', -999) and +/-inf to NaN using datasentinel.clean_dataset()."
            )
        if "CASING_WHITESPACE_INCONSISTENCY" in issue_codes:
            out.preprocessing_recommendations.append(
                "Canonicalize categorical text with .str.strip().str.lower() before encoding."
            )
        if "SEVERE_UNIVARIATE_OUTLIERS" in issue_codes or "MULTIVARIATE_OUTLIERS" in issue_codes:
            out.preprocessing_recommendations.append(
                "Use RobustScaler (median/IQR) or winsorize extreme tails instead of StandardScaler."
            )
        if "EXACT_DUPLICATES" in issue_codes:
            out.preprocessing_recommendations.append(
                "Deduplicate rows BEFORE train/validation/test splitting to prevent memorization."
            )

        # 2. Feature engineering & statistical recommendations
        if "HIGH_SKEWNESS" in issue_codes:
            out.feature_engineering_recommendations.append(
                "Apply log1p or Yeo-Johnson/QuantileTransformer to heavily skewed numeric columns."
            )
        if "HIGH_CARDINALITY_CATEGORICAL" in issue_codes:
            out.feature_engineering_recommendations.append(
                "Use out-of-fold TargetEncoder or Frequency/Hash encoding rather than OneHotEncoder on high-cardinality columns."
            )
        if "REDUNDANT_COLLINEAR_FEATURES" in issue_codes:
            out.feature_engineering_recommendations.append(
                "Prune collinear pairs (|r| >= 0.98) or apply Ridge/ElasticNet/PCA."
            )

        # Statistical test suggestions based on normality
        stat_rep = StatisticalValidator().validate(bundle)
        non_normal = [c for c, r in stat_rep.normality_tests.items() if not r["is_normal"]]
        if non_normal:
            out.statistical_test_recommendations.append(
                f"{len(non_normal)} numeric feature(s) deviate from normality; prefer non-parametric tests (Mann-Whitney U, Kruskal-Wallis, Spearman)."
            )
        elif stat_rep.normality_tests:
            out.statistical_test_recommendations.append(
                "Numeric features appear approximately Gaussian; parametric tests (t-test, ANOVA, Pearson) are appropriate."
            )

        # Sampling / class imbalance recommendations
        feat_rep = SmartFeatureAnalyzer().analyze(bundle)
        if feat_rep.class_imbalance and feat_rep.class_imbalance.get("is_imbalanced"):
            ratio = feat_rep.class_imbalance["imbalance_ratio"]
            out.sampling_recommendations.append(
                f"Target class imbalance ratio is {ratio:.1f}:1; use StratifiedKFold, class_weight='balanced', SMOTE, or focal loss, and evaluate PR-AUC/F1."
            )
        elif bundle.n_rows > 100_000:
            out.sampling_recommendations.append(
                "Large dataset (>100k rows); use stratified subsampling for rapid prototyping and chunked processing."
            )

        # 3. Task-specific Model Readiness Assessment
        num_cols = bundle.columns_by_role(ColumnRole.NUMERIC, include_target=False)
        cat_cols = bundle.columns_by_role(ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN, include_target=False)
        text_cols = bundle.columns_by_role(ColumnRole.TEXT, include_target=False)
        has_target = bundle.target_col is not None and bundle.target_col in df.columns
        has_critical_leakage = any(
            i.category == "leakage" and i.severity == Severity.CRITICAL for i in report.issues
        )

        # Classification
        clf_score = report.overall_score
        clf_blockers: List[str] = []
        if not has_target:
            clf_score -= 40.0
            clf_blockers.append("No target column specified.")
        elif df[bundle.target_col].dropna().nunique() < 2:
            clf_score -= 50.0
            clf_blockers.append("Target has fewer than 2 distinct classes.")
        if has_critical_leakage:
            clf_score -= 25.0
            clf_blockers.append("Critical data leakage detected.")
        out.task_readiness["classification"] = TaskReadiness(
            "classification", max(0.0, clf_score), clf_score >= 70.0 and not clf_blockers, clf_blockers
        )

        # Regression
        reg_score = report.overall_score
        reg_blockers: List[str] = []
        if not has_target:
            reg_score -= 40.0
            reg_blockers.append("No numeric target column specified.")
        elif bundle.schema[bundle.target_col].role != ColumnRole.NUMERIC:
            reg_score -= 35.0
            reg_blockers.append(f"Target '{bundle.target_col}' is not continuous numeric.")
        if "INFINITE_VALUES" in issue_codes:
            reg_score -= 15.0
            reg_blockers.append("Infinite values must be cleaned before regression.")
        out.task_readiness["regression"] = TaskReadiness(
            "regression", max(0.0, reg_score), reg_score >= 70.0 and not reg_blockers, reg_blockers
        )

        # Clustering
        clu_score = report.overall_score
        clu_blockers: List[str] = []
        if len(num_cols) + len(cat_cols) < 2:
            clu_score -= 40.0
            clu_blockers.append("Fewer than 2 structured features available for clustering.")
        if "HIGH_MISSING_COLUMNS" in issue_codes:
            clu_score -= 15.0
        out.task_readiness["clustering"] = TaskReadiness(
            "clustering", max(0.0, clu_score), clu_score >= 70.0 and not clu_blockers, clu_blockers
        )

        # NLP
        nlp_score = report.overall_score
        nlp_blockers: List[str] = []
        if not text_cols and bundle.modality != Modality.TEXT:
            nlp_score = 0.0
            nlp_blockers.append("No text columns detected for NLP tasks.")
        out.task_readiness["nlp"] = TaskReadiness(
            "nlp", max(0.0, nlp_score), nlp_score >= 70.0 and not nlp_blockers, nlp_blockers
        )

        # Computer Vision
        cv_score = report.overall_score
        cv_blockers: List[str] = []
        if bundle.modality not in (Modality.IMAGE, Modality.MEDICAL_IMAGE, Modality.VIDEO):
            cv_score = 0.0
            cv_blockers.append("Dataset modality is not image/video/medical-imaging.")
        elif "CORRUPT_IMAGES" in issue_codes:
            cv_score -= 25.0
            cv_blockers.append("Corrupt/unreadable image files present.")
        out.task_readiness["computer_vision"] = TaskReadiness(
            "computer_vision", max(0.0, cv_score), cv_score >= 70.0 and not cv_blockers, cv_blockers
        )

        # Time-Series Forecasting
        ts_score = report.overall_score
        ts_blockers: List[str] = []
        if bundle.modality != Modality.TIMESERIES and bundle.time_col is None:
            ts_score = 0.0
            ts_blockers.append("No timestamp column or time-series structure detected.")
        elif "TEMPORAL_SPLIT_LEAKAGE" in issue_codes or "FORECASTING_LOOKAHEAD_LEAKAGE" in issue_codes:
            ts_score -= 30.0
            ts_blockers.append("Temporal/lookahead leakage detected.")
        out.task_readiness["timeseries_forecasting"] = TaskReadiness(
            "timeseries_forecasting", max(0.0, ts_score), ts_score >= 70.0 and not ts_blockers, ts_blockers
        )

        return out
