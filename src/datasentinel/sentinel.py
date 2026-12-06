"""Main DataSentinel orchestrator and top-level `analyze` entry point."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from .analyzers import (
    BaseAnalyzer,
    DataLeakageAnalyzer,
    DataQualityAnalyzer,
    DistributionShiftAnalyzer,
    DuplicateAnalyzer,
    FeatureInconsistencyAnalyzer,
    OutlierAnalyzer,
)
from .config import SentinelConfig
from .ingest import build_bundle
from .report import ReliabilityReport, compute_overall_score, score_to_grade
from .types import AnalyzerResult


class DataSentinel:
    """Orchestrates dataset ingestion and all six reliability evaluation pillars."""

    def __init__(
        self,
        config: Optional[SentinelConfig] = None,
        analyzers: Optional[Sequence[BaseAnalyzer]] = None,
    ) -> None:
        self.config = config or SentinelConfig()
        if analyzers is not None:
            self.analyzers: List[BaseAnalyzer] = list(analyzers)
        else:
            self.analyzers = [
                DataQualityAnalyzer(self.config),
                DistributionShiftAnalyzer(self.config),
                OutlierAnalyzer(self.config),
                DuplicateAnalyzer(self.config),
                DataLeakageAnalyzer(self.config),
                FeatureInconsistencyAnalyzer(self.config),
            ]

    def register_analyzer(self, analyzer: BaseAnalyzer) -> None:
        """Register an additional custom analyzer."""
        self.analyzers.append(analyzer)

    def analyze(
        self,
        data: Any,
        reference: Any = None,
        target: Optional[str] = None,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
        modality: str = "auto",
        checks: Optional[Iterable[str]] = None,
    ) -> ReliabilityReport:
        """Evaluate dataset reliability and return a ReliabilityReport."""
        bundle = build_bundle(
            data=data,
            reference=reference,
            target=target,
            time_col=time_col,
            group_col=group_col,
            modality=modality,
            config=self.config,
        )
        enabled = {c.lower() for c in checks} if checks is not None else None

        results: Dict[str, AnalyzerResult] = {}
        for analyzer in self.analyzers:
            if enabled is not None and analyzer.category.lower() not in enabled:
                continue
            results[analyzer.category] = analyzer.analyze(bundle)

        overall = compute_overall_score(results, self.config)
        grade = score_to_grade(overall)
        return ReliabilityReport(
            bundle=bundle,
            results=results,
            overall_score=overall,
            grade=grade,
            config=self.config,
        )


def analyze(
    data: Any,
    reference: Any = None,
    target: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
    modality: str = "auto",
    checks: Optional[Iterable[str]] = None,
    config: Optional[SentinelConfig] = None,
) -> ReliabilityReport:
    """One-shot dataset reliability evaluation for any dataset modality."""
    return DataSentinel(config=config).analyze(
        data=data,
        reference=reference,
        target=target,
        time_col=time_col,
        group_col=group_col,
        modality=modality,
        checks=checks,
    )
