"""DataSentinel Benchmarking System: multi-dataset health leaderboard and readiness tier classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import BenchmarkConfig, SentinelConfig
from .report import ReliabilityReport
from .sentinel import DataSentinel
from .types import Severity


def classify_readiness_tier(
    score: float,
    has_critical: bool = False,
    cfg: Optional[BenchmarkConfig] = None,
) -> str:
    """Classify dataset health into Excellent, Good, Needs Attention, or Not Suitable for Modeling."""
    b = cfg or BenchmarkConfig()
    if has_critical or score < b.needs_attention_min:
        return "Not Suitable for Modeling"
    if score >= b.excellent_min:
        return "Excellent"
    if score >= b.good_min:
        return "Good"
    return "Needs Attention"


@dataclass
class BenchmarkEntry:
    """Benchmark evaluation result for one dataset."""

    rank: int
    dataset_name: str
    modality: str
    n_rows: int
    n_cols: int
    overall_score: float
    grade: str
    readiness_tier: str
    critical_issues: int
    high_issues: int
    total_issues: int
    dimension_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "dataset_name": self.dataset_name,
            "modality": self.modality,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "overall_score": self.overall_score,
            "grade": self.grade,
            "readiness_tier": self.readiness_tier,
            "critical_issues": self.critical_issues,
            "high_issues": self.high_issues,
            "total_issues": self.total_issues,
            "dimension_scores": self.dimension_scores,
        }


@dataclass
class BenchmarkResult:
    """Ranked multi-dataset health leaderboard."""

    leaderboard: List[BenchmarkEntry]
    reports: Dict[str, ReliabilityReport]

    def to_dict(self) -> Dict[str, Any]:
        return {"leaderboard": [e.to_dict() for e in self.leaderboard]}

    def to_markdown(self) -> str:
        lines = [
            "# DataSentinel Benchmark Leaderboard",
            "",
            "| Rank | Dataset | Modality | Shape | Score | Grade | Readiness Classification | Issues (Crit/High/All) |",
            "|---:|---|---|---|---:|:---:|---|---|",
        ]
        for e in self.leaderboard:
            lines.append(
                f"| {e.rank} | `{e.dataset_name}` | {e.modality} | {e.n_rows:,}x{e.n_cols} | "
                f"{e.overall_score:.1f} | {e.grade} | **{e.readiness_tier}** | "
                f"{e.critical_issues}/{e.high_issues}/{e.total_issues} |"
            )
        return "\n".join(lines)


class DataSentinelBenchmark:
    """Evaluates and compares multiple datasets against configurable reliability standards."""

    def __init__(self, config: Optional[SentinelConfig] = None) -> None:
        self.config = config or SentinelConfig()
        self.sentinel = DataSentinel(config=self.config)

    def evaluate(
        self,
        datasets: Dict[str, Any],
        targets: Optional[Dict[str, str]] = None,
        references: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkResult:
        targets = targets or {}
        references = references or {}
        raw_entries: List[BenchmarkEntry] = []
        reports: Dict[str, ReliabilityReport] = {}

        for name, data in datasets.items():
            rep = self.sentinel.analyze(
                data=data,
                reference=references.get(name),
                target=targets.get(name),
            )
            reports[name] = rep
            counts = rep.issue_counts
            tier = classify_readiness_tier(
                rep.overall_score,
                has_critical=counts.get(Severity.CRITICAL.value, 0) > 0,
                cfg=self.config.benchmark,
            )
            dims = getattr(rep, "quality_dimensions", {})
            raw_entries.append(
                BenchmarkEntry(
                    rank=0,
                    dataset_name=name,
                    modality=rep.bundle.modality.value,
                    n_rows=rep.bundle.n_rows,
                    n_cols=rep.bundle.n_cols,
                    overall_score=rep.overall_score,
                    grade=rep.grade,
                    readiness_tier=tier,
                    critical_issues=counts.get(Severity.CRITICAL.value, 0),
                    high_issues=counts.get(Severity.HIGH.value, 0),
                    total_issues=len(rep.issues),
                    dimension_scores=dims,
                )
            )

        sorted_entries = sorted(raw_entries, key=lambda e: (-e.overall_score, e.critical_issues, e.total_issues))
        for idx, entry in enumerate(sorted_entries, start=1):
            entry.rank = idx

        return BenchmarkResult(leaderboard=sorted_entries, reports=reports)
