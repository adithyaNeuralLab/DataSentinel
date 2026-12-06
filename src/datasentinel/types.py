"""Core data structures for DataSentinel ingestion, findings, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Severity(str, Enum):
    """Severity level of a detected dataset reliability issue."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def penalty(self) -> float:
        """Default score penalty weight associated with this severity."""
        return {
            Severity.INFO: 0.0,
            Severity.LOW: 3.0,
            Severity.MEDIUM: 8.0,
            Severity.HIGH: 18.0,
            Severity.CRITICAL: 35.0,
        }[self]

    @property
    def rank(self) -> int:
        """Numeric ordering rank for sorting issues by severity."""
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]


class ColumnRole(str, Enum):
    """Semantic role inferred for a dataset feature/column."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    TEXT = "text"
    IDENTIFIER = "identifier"
    IMAGE_PATH = "image_path"
    AUDIO_PATH = "audio_path"
    VIDEO_PATH = "video_path"
    GEOSPATIAL = "geospatial"
    GENOMIC_SEQ = "genomic_seq"
    ARRAY = "array"
    CONSTANT = "constant"
    UNKNOWN = "unknown"


class Modality(str, Enum):
    """High-level dataset modality."""

    TABULAR = "tabular"
    TIMESERIES = "timeseries"
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    GEOSPATIAL = "geospatial"
    MEDICAL_IMAGE = "medical_image"
    GENOMIC = "genomic"
    MULTIMODAL = "multimodal"


@dataclass
class ColumnSchema:
    """Inferred metadata and semantic role for a single column."""

    name: str
    role: ColumnRole
    dtype: str
    n_unique: int
    missing_count: int
    missing_rate: float
    is_target: bool = False
    is_time: bool = False
    is_group: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role.value,
            "dtype": self.dtype,
            "n_unique": self.n_unique,
            "missing_count": self.missing_count,
            "missing_rate": round(self.missing_rate, 6),
            "is_target": self.is_target,
            "is_time": self.is_time,
            "is_group": self.is_group,
        }


@dataclass
class DatasetBundle:
    """Unified normalized dataset representation across all modalities."""

    df: Any  # pd.DataFrame (typed as Any to avoid hard import cycle in type module)
    modality: Modality
    schema: Dict[str, ColumnSchema]
    reference_df: Optional[Any] = None
    reference_schema: Optional[Dict[str, ColumnSchema]] = None
    target_col: Optional[str] = None
    time_col: Optional[str] = None
    group_col: Optional[str] = None
    source_name: str = "dataset"
    reference_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def n_cols(self) -> int:
        return len(self.df.columns)

    def columns_by_role(self, *roles: ColumnRole, include_target: bool = False) -> List[str]:
        """Return column names matching any of the given semantic roles."""
        cols: List[str] = []
        for name, col_schema in self.schema.items():
            if not include_target and col_schema.is_target:
                continue
            if col_schema.role in roles:
                cols.append(name)
        return cols


@dataclass
class Issue:
    """A single finding produced by an analyzer."""

    category: str
    code: str
    severity: Severity
    title: str
    description: str
    affected_columns: List[str] = field(default_factory=list)
    affected_indices: List[int] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""
    root_cause: str = ""
    modeling_impact: str = ""
    confidence: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "code": self.code,
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "affected_columns": self.affected_columns,
            "affected_indices_sample": self.affected_indices[:25],
            "affected_indices_count": len(self.affected_indices),
            "metrics": self.metrics,
            "recommendation": self.recommendation,
            "root_cause": self.root_cause,
            "modeling_impact": self.modeling_impact,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class AnalyzerResult:
    """Output produced by one reliability analyzer pillar."""

    category: str
    score: float
    issues: List[Issue] = field(default_factory=list)
    summary_metrics: Dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    skip_reason: Optional[str] = None

    @property
    def issue_counts(self) -> Dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for issue in self.issues:
            counts[issue.severity.value] += 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "score": round(self.score, 2),
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "issue_counts": self.issue_counts,
            "summary_metrics": self.summary_metrics,
            "issues": [issue.to_dict() for issue in self.issues],
        }
