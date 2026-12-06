"""Base analyzer interface and shared scoring utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import SentinelConfig
from ..types import AnalyzerResult, DatasetBundle, Issue, Severity


def compute_category_score(issues: List[Issue], floor: float = 0.0) -> float:
    """Compute a 0-100 reliability score from issue severities with diminishing repeats."""
    if not issues:
        return 100.0

    # Apply full penalty for first occurrence of a code/severity, diminishing for repeated codes
    seen_codes: Dict[str, int] = {}
    total_penalty = 0.0
    for issue in sorted(issues, key=lambda i: i.severity.rank, reverse=True):
        count = seen_codes.get(issue.code, 0)
        decay = 1.0 / (1.0 + 0.5 * count)
        total_penalty += issue.severity.penalty * decay
        seen_codes[issue.code] = count + 1

    return float(max(floor, min(100.0, 100.0 - total_penalty)))


def safe_numeric_series(series: pd.Series) -> pd.Series:
    """Extract finite numeric values from a series as float64."""
    vals = pd.to_numeric(series, errors="coerce").astype(np.float64)
    return vals.replace([np.inf, -np.inf], np.nan).dropna()


class BaseAnalyzer(ABC):
    """Abstract base class for all DataSentinel reliability analyzers."""

    category: str = "base"

    def __init__(self, config: Optional[SentinelConfig] = None) -> None:
        self.config = config or SentinelConfig()

    @abstractmethod
    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        """Run reliability checks against the given DatasetBundle."""
