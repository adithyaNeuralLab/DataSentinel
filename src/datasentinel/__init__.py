"""DataSentinel: Generalized dataset reliability analyzer for data scientists and researchers."""

from .analyzers import (
    BaseAnalyzer,
    DataLeakageAnalyzer,
    DataQualityAnalyzer,
    DistributionShiftAnalyzer,
    DuplicateAnalyzer,
    FeatureInconsistencyAnalyzer,
    OutlierAnalyzer,
)
from .config import (
    DuplicateConfig,
    InconsistencyConfig,
    LeakageConfig,
    OutlierConfig,
    QualityConfig,
    SentinelConfig,
    ShiftConfig,
)
from .ingest import build_bundle, infer_schema
from .report import ReliabilityReport
from .sentinel import DataSentinel, analyze
from .types import AnalyzerResult, ColumnRole, ColumnSchema, DatasetBundle, Issue, Modality, Severity

__version__ = "0.1.0"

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
]
