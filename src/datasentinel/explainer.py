"""Intelligent anomaly explanation engine: root-cause hypotheses, modeling impact, and corrective actions."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .types import DatasetBundle, Issue, Severity

_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "HIGH_MISSING_COLUMNS": {
        "root_cause": "Upstream ETL join failures, optional form fields, or schema evolution left large gaps.",
        "modeling_impact": "Drops effective sample size or introduces severe imputation bias in linear/neural models.",
        "confidence": 0.92,
    },
    "MODERATE_MISSING_COLUMNS": {
        "root_cause": "Partial sensor dropouts or optional attributes omitted during collection.",
        "modeling_impact": "May distort feature distributions if missingness is informative (MNAR) rather than random.",
        "confidence": 0.85,
    },
    "CONSTANT_COLUMNS": {
        "root_cause": "Single-class slice filtering, static defaults, or broken feature extraction.",
        "modeling_impact": "Adds zero predictive signal while inflating dimensionality and causing singular covariance matrices.",
        "confidence": 0.98,
    },
    "INFINITE_VALUES": {
        "root_cause": "Division by zero in feature engineering (e.g., ratio features) or numeric overflow.",
        "modeling_impact": "Causes NaN gradients, scaler crashes, and model training failures.",
        "confidence": 0.99,
    },
    "SENTINEL_PLACEHOLDERS": {
        "root_cause": "Legacy database exports encoding missing values as 'N/A', '?', or -999.",
        "modeling_impact": "Models treat sentinel numbers (-999) as real extreme quantities, distorting splits and coefficients.",
        "confidence": 0.90,
    },
    "NUMERIC_DISTRIBUTION_SHIFT": {
        "root_cause": "Population drift, sensor recalibration, seasonal change, or non-representative train/test sampling.",
        "modeling_impact": "Degrades generalization accuracy and breaks calibrated probability estimates in production.",
        "confidence": 0.90,
    },
    "CATEGORICAL_DISTRIBUTION_SHIFT": {
        "root_cause": "Changing user/category mix or introduction of new upstream taxonomy codes.",
        "modeling_impact": "Shift in category priors biases tree splits and leaves unseen levels unmapped.",
        "confidence": 0.88,
    },
    "MULTIVARIATE_COVARIATE_SHIFT": {
        "root_cause": "Joint feature correlations differ between splits (e.g., non-random split or temporal regime shift).",
        "modeling_impact": "Cross-validation scores will fail to reflect real deployment performance.",
        "confidence": 0.91,
    },
    "SEVERE_UNIVARIATE_OUTLIERS": {
        "root_cause": "Measurement spikes, manual data-entry typos, or unclipped heavy-tailed phenomena.",
        "modeling_impact": "Pulls mean/variance scalers, linear regression weights, and MSE loss toward extreme points.",
        "confidence": 0.89,
    },
    "MULTIVARIATE_OUTLIERS": {
        "root_cause": "Corrupted record joins or impossible feature combinations (e.g., age=5 with income=$500k).",
        "modeling_impact": "Creates spurious decision boundaries and distorts distance/density-based algorithms.",
        "confidence": 0.84,
    },
    "EXACT_DUPLICATES": {
        "root_cause": "Repeated ingestion runs, retry logs without idempotency keys, or oversampling before splitting.",
        "modeling_impact": "Biases loss weighting toward duplicated records and risks train/test leakage.",
        "confidence": 0.97,
    },
    "CONFLICTING_LABEL_DUPLICATES": {
        "root_cause": "Annotator disagreement, label noise, or omitted context features needed to distinguish cases.",
        "modeling_impact": "Makes Bayes-optimal error non-zero and causes overfitting/oscillating predictions.",
        "confidence": 0.95,
    },
    "TRAIN_TEST_ROW_LEAKAGE": {
        "root_cause": "Random split applied after duplication/augmentation, or unpartitioned snapshot overlap.",
        "modeling_impact": "Artificially inflates evaluation metrics via memorization; model fails on truly unseen data.",
        "confidence": 0.99,
    },
    "GROUP_LEAKAGE": {
        "root_cause": "Row-level splitting instead of entity/subject-level GroupKFold splitting.",
        "modeling_impact": "Model learns entity-specific fingerprints instead of generalizable domain patterns.",
        "confidence": 0.98,
    },
    "TEMPORAL_SPLIT_LEAKAGE": {
        "root_cause": "Shuffling time-ordered records prior to train/test split.",
        "modeling_impact": "Allows future regime/target patterns to leak backward into training.",
        "confidence": 0.99,
    },
    "POTENTIAL_TARGET_LEAKAGE": {
        "root_cause": "Post-outcome fields, target-derived aggregates, or batch-ordered IDs included as predictors.",
        "modeling_impact": "Produces unrealistically high offline scores that collapse completely at inference time.",
        "confidence": 0.93,
    },
    "MIXED_DATA_TYPES": {
        "root_cause": "Unvalidated CSV/JSON ingestion mixing numeric literals with error strings or footnotes.",
        "modeling_impact": "Forces entire column to object dtype, breaking numeric pipelines and serialization.",
        "confidence": 0.94,
    },
    "CASING_WHITESPACE_INCONSISTENCY": {
        "root_cause": "Free-text entry without canonicalization or trailing whitespace from fixed-width exports.",
        "modeling_impact": "Fragments identical categories into separate one-hot/embedding tokens, diluting statistics.",
        "confidence": 0.96,
    },
    "UNIT_SCALE_MISMATCH": {
        "root_cause": "Different regional sources reporting incompatible measurement units (e.g., meters vs. cm).",
        "modeling_impact": "Catastrophic prediction errors when model sees inputs scaled 100x differently than training.",
        "confidence": 0.94,
    },
    "CORRUPT_IMAGES": {
        "root_cause": "Truncated downloads, zero-byte files, or mislabeled non-image files in dataset folders.",
        "modeling_impact": "Crashes PyTorch/TensorFlow DataLoader workers mid-epoch.",
        "confidence": 0.99,
    },
}


class AnomalyExplainer:
    """Enriches detected reliability issues with root-cause analysis, impact assessment, and fixes."""

    def __init__(
        self,
        llm_fn: Optional[Callable[[Issue, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.llm_fn = llm_fn

    def explain_issue(self, issue: Issue, bundle: Optional[DatasetBundle] = None) -> Issue:
        """Populate root_cause, modeling_impact, and confidence on an Issue."""
        kb = _KNOWLEDGE_BASE.get(issue.code)
        if kb:
            if not issue.root_cause:
                issue.root_cause = kb["root_cause"]
            if not issue.modeling_impact:
                issue.modeling_impact = kb["modeling_impact"]
            issue.confidence = float(kb["confidence"])
        else:
            if not issue.root_cause:
                issue.root_cause = (
                    f"Statistical or structural anomaly detected in {issue.category} checks "
                    f"affecting {len(issue.affected_columns)} column(s)."
                    if issue.affected_columns
                    else f"Dataset-level anomaly detected during {issue.category} evaluation."
                )
            if not issue.modeling_impact:
                impact_by_sev = {
                    Severity.CRITICAL: "Severe risk of pipeline failure, invalid evaluation, or catastrophic generalization error.",
                    Severity.HIGH: "Substantial degradation in model accuracy, calibration, or training stability.",
                    Severity.MEDIUM: "Moderate risk of suboptimal feature representation or noisy predictions.",
                    Severity.LOW: "Minor efficiency or accuracy impact; address during feature refinement.",
                    Severity.INFO: "Informational characteristic to consider when choosing model family and transforms.",
                }
                issue.modeling_impact = impact_by_sev[issue.severity]
            issue.confidence = {
                Severity.CRITICAL: 0.95,
                Severity.HIGH: 0.88,
                Severity.MEDIUM: 0.82,
                Severity.LOW: 0.78,
                Severity.INFO: 0.75,
            }[issue.severity]

        # Optional custom AI/LLM enrichment hook
        if self.llm_fn is not None:
            context = {
                "modality": bundle.modality.value if bundle else "unknown",
                "n_rows": bundle.n_rows if bundle else None,
                "target_col": bundle.target_col if bundle else None,
            }
            try:
                enriched = self.llm_fn(issue, context)
                if isinstance(enriched, dict):
                    issue.root_cause = enriched.get("root_cause", issue.root_cause)
                    issue.modeling_impact = enriched.get("modeling_impact", issue.modeling_impact)
                    issue.recommendation = enriched.get("recommendation", issue.recommendation)
                    if "confidence" in enriched:
                        issue.confidence = float(enriched["confidence"])
            except Exception:
                pass

        return issue

    def explain_all(self, issues: List[Issue], bundle: Optional[DatasetBundle] = None) -> List[Issue]:
        """Explain every issue in a list in place and return it."""
        return [self.explain_issue(iss, bundle=bundle) for iss in issues]
