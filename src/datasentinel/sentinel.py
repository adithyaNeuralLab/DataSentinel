"""Main DataSentinel orchestrator and top-level `analyze` entry point."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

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
from .explainer import AnomalyExplainer
from .ingest import build_bundle
from .modalities import ModalityAnalyzer
from .privacy import PrivacyAnalyzer
from .report import ReliabilityReport, compute_overall_score, compute_quality_dimensions, score_to_grade
from .timeseries import TimeSeriesAnalyzer
from .types import AnalyzerResult, Issue, Modality


class DataSentinel:
    """Orchestrates dataset ingestion, multi-pillar analysis, and anomaly explanation."""

    def __init__(
        self,
        config: Optional[SentinelConfig] = None,
        analyzers: Optional[Sequence[BaseAnalyzer]] = None,
        llm_explainer_fn: Optional[Callable[[Issue, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.config = config or SentinelConfig()
        self.explainer = AnomalyExplainer(llm_fn=llm_explainer_fn)
        if analyzers is not None:
            self.analyzers: List[BaseAnalyzer] = list(analyzers)
            self._custom_only = True
        else:
            self.analyzers = [
                DataQualityAnalyzer(self.config),
                DistributionShiftAnalyzer(self.config),
                OutlierAnalyzer(self.config),
                DuplicateAnalyzer(self.config),
                DataLeakageAnalyzer(self.config),
                FeatureInconsistencyAnalyzer(self.config),
            ]
            self._custom_only = False

    def register_analyzer(self, analyzer: BaseAnalyzer) -> None:
        """Register an additional custom analyzer (e.g., RuleSuite or domain plugin)."""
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
        include_privacy: bool = True,
        parallel: bool = False,
    ) -> ReliabilityReport:
        """Evaluate dataset reliability and return an explainable ReliabilityReport."""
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

        active_analyzers: List[BaseAnalyzer] = list(self.analyzers)
        if not self._custom_only:
            if bundle.modality == Modality.TIMESERIES or bundle.time_col is not None or (
                enabled is not None and "timeseries" in enabled
            ):
                active_analyzers.append(TimeSeriesAnalyzer(self.config))
            if bundle.modality in (
                Modality.AUDIO,
                Modality.VIDEO,
                Modality.GEOSPATIAL,
                Modality.MEDICAL_IMAGE,
                Modality.GENOMIC,
            ) or (enabled is not None and "modality" in enabled):
                active_analyzers.append(ModalityAnalyzer(self.config))
            if include_privacy or (enabled is not None and "privacy" in enabled):
                active_analyzers.append(PrivacyAnalyzer(self.config))

        if enabled is not None:
            active_analyzers = [a for a in active_analyzers if a.category.lower() in enabled]

        results: Dict[str, AnalyzerResult] = {}
        if parallel and len(active_analyzers) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(active_analyzers))) as pool:
                futs = {pool.submit(an.analyze, bundle): an.category for an in active_analyzers}
                for fut, cat in futs.items():
                    results[cat] = fut.result()
        else:
            for analyzer in active_analyzers:
                results[analyzer.category] = analyzer.analyze(bundle)

        for res in results.values():
            if res.issues:
                self.explainer.explain_all(res.issues, bundle=bundle)

        overall = compute_overall_score(results, self.config)
        grade = score_to_grade(overall)
        dims = compute_quality_dimensions(bundle, results, self.config)
        return ReliabilityReport(
            bundle=bundle,
            results=results,
            overall_score=overall,
            grade=grade,
            config=self.config,
            quality_dimensions=dims,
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
    include_privacy: bool = True,
    parallel: bool = False,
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
        include_privacy=include_privacy,
        parallel=parallel,
    )
