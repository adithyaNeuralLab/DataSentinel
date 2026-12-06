"""DataSentinel: End-to-end Dataset Quality, Reliability, Validation, and Monitoring Platform."""

from .analyzers import (
    BaseAnalyzer,
    DataLeakageAnalyzer,
    DataQualityAnalyzer,
    DistributionShiftAnalyzer,
    DuplicateAnalyzer,
    FeatureInconsistencyAnalyzer,
    OutlierAnalyzer,
)
from .api import create_fastapi_app, create_rest_server
from .benchmark import BenchmarkEntry, BenchmarkResult, DataSentinelBenchmark, classify_readiness_tier
from .cleaning import CleaningOperation, CleaningResult, DataCleaner, clean_dataset
from .config import (
    BenchmarkConfig,
    DuplicateConfig,
    InconsistencyConfig,
    LeakageConfig,
    OutlierConfig,
    PrivacyConfig,
    QualityConfig,
    SentinelConfig,
    ShiftConfig,
    TimeSeriesConfig,
)
from .dashboard import render_interactive_dashboard_html
from .docs_gen import DatasetDocGenerator
from .explainer import AnomalyExplainer
from .features import FeatureAnalysisResult, SmartFeatureAnalyzer, analyze_features
from .ingest import build_bundle, infer_schema
from .integrations import (
    DataSentinelSklearnValidator,
    display_in_notebook,
    from_pandera_schema,
    log_report_to_mlflow,
    to_evidently_summary,
    to_great_expectations_suite,
    to_pandera_schema_spec,
    to_whylogs_summary,
    validate_hf_dataset,
    validate_pytorch_dataset,
    validate_tensorflow_dataset,
)
from .lineage import LineageEvent, LineageTracker
from .modalities import ModalityAnalyzer
from .monitoring import Alert, EmailNotifier, ModelMonitor, MonitorCheckResult, ScheduledMonitor, SlackNotifier
from .privacy import PrivacyAnalyzer, anonymize_dataframe
from .profiling import ColumnProfile, DatasetProfile, DatasetProfiler, profile_dataset
from .readiness import ReadinessAndRecommendations, RecommendationAndReadinessEngine, TaskReadiness
from .report import ReliabilityReport
from .rules import RuleCheckOutcome, RuleSuite, RuleValidationResult, ValidationRule
from .scalable import ScalableEngine, StreamingStats
from .sentinel import DataSentinel, analyze
from .stats_validation import StatisticalValidationReport, StatisticalValidator, validate_statistics
from .synthetic import SyntheticDataValidator, SyntheticValidationReport, validate_synthetic
from .timeseries import TimeSeriesAnalyzer
from .types import AnalyzerResult, ColumnRole, ColumnSchema, DatasetBundle, Issue, Modality, Severity
from .versioning import DatasetVersion, VersionDiff, VersionRegistry, compute_dataframe_hash

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "analyze",
    "DataSentinel",
    "SentinelConfig",
    "QualityConfig",
    "ShiftConfig",
    "OutlierConfig",
    "DuplicateConfig",
    "LeakageConfig",
    "InconsistencyConfig",
    "TimeSeriesConfig",
    "PrivacyConfig",
    "BenchmarkConfig",
    "ReliabilityReport",
    "DatasetBundle",
    "ColumnSchema",
    "ColumnRole",
    "Modality",
    "Issue",
    "Severity",
    "AnalyzerResult",
    "build_bundle",
    "infer_schema",
    "BaseAnalyzer",
    "DataQualityAnalyzer",
    "DistributionShiftAnalyzer",
    "OutlierAnalyzer",
    "DuplicateAnalyzer",
    "DataLeakageAnalyzer",
    "FeatureInconsistencyAnalyzer",
    "TimeSeriesAnalyzer",
    "PrivacyAnalyzer",
    "ModalityAnalyzer",
    "profile_dataset",
    "DatasetProfiler",
    "DatasetProfile",
    "ColumnProfile",
    "AnomalyExplainer",
    "clean_dataset",
    "DataCleaner",
    "CleaningResult",
    "CleaningOperation",
    "anonymize_dataframe",
    "analyze_features",
    "SmartFeatureAnalyzer",
    "FeatureAnalysisResult",
    "validate_statistics",
    "StatisticalValidator",
    "StatisticalValidationReport",
    "validate_synthetic",
    "SyntheticDataValidator",
    "SyntheticValidationReport",
    "ScalableEngine",
    "StreamingStats",
    "RuleSuite",
    "ValidationRule",
    "RuleCheckOutcome",
    "RuleValidationResult",
    "VersionRegistry",
    "DatasetVersion",
    "VersionDiff",
    "compute_dataframe_hash",
    "LineageTracker",
    "LineageEvent",
    "ModelMonitor",
    "MonitorCheckResult",
    "Alert",
    "SlackNotifier",
    "EmailNotifier",
    "ScheduledMonitor",
    "RecommendationAndReadinessEngine",
    "ReadinessAndRecommendations",
    "TaskReadiness",
    "DatasetDocGenerator",
    "DataSentinelBenchmark",
    "BenchmarkResult",
    "BenchmarkEntry",
    "classify_readiness_tier",
    "render_interactive_dashboard_html",
    "create_rest_server",
    "create_fastapi_app",
    "DataSentinelSklearnValidator",
    "validate_pytorch_dataset",
    "validate_tensorflow_dataset",
    "validate_hf_dataset",
    "log_report_to_mlflow",
    "display_in_notebook",
    "to_great_expectations_suite",
    "to_pandera_schema_spec",
    "from_pandera_schema",
    "to_evidently_summary",
    "to_whylogs_summary",
]
