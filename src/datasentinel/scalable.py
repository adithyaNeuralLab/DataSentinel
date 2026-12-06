"""Scalable large-dataset processing: chunked streaming, parallel execution, Polars/Dask/PySpark/GPU adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .analyzers.base import BaseAnalyzer
from .config import SentinelConfig
from .report import ReliabilityReport, compute_overall_score, score_to_grade
from .types import AnalyzerResult, DatasetBundle


@dataclass
class StreamingStats:
    """Online Welford statistics accumulated across dataset chunks."""

    total_rows: int = 0
    missing_counts: Dict[str, int] = field(default_factory=dict)
    n_valid: Dict[str, int] = field(default_factory=dict)
    means: Dict[str, float] = field(default_factory=dict)
    m2: Dict[str, float] = field(default_factory=dict)
    mins: Dict[str, float] = field(default_factory=dict)
    maxs: Dict[str, float] = field(default_factory=dict)
    exact_duplicate_rows: int = 0

    def summary(self) -> Dict[str, Any]:
        col_stats: Dict[str, Any] = {}
        for col, n in self.n_valid.items():
            var = self.m2[col] / (n - 1) if n > 1 else 0.0
            col_stats[col] = {
                "valid_count": n,
                "missing_count": self.missing_counts.get(col, 0),
                "missing_rate": round(self.missing_counts.get(col, 0) / max(self.total_rows, 1), 4),
                "mean": round(self.means[col], 4) if n > 0 else None,
                "std": round(float(np.sqrt(max(0.0, var))), 4) if n > 0 else None,
                "min": round(self.mins[col], 4) if n > 0 else None,
                "max": round(self.maxs[col], 4) if n > 0 else None,
            }
        return {
            "total_rows": self.total_rows,
            "exact_duplicate_rows": self.exact_duplicate_rows,
            "duplicate_rate": round(self.exact_duplicate_rows / max(self.total_rows, 1), 4),
            "columns": col_stats,
        }


def coerce_bigdata_frame(obj: Any, max_rows: int = 50000) -> Tuple[pd.DataFrame, str]:
    """Convert Polars, Dask, or PySpark DataFrames into a bounded pandas DataFrame."""
    type_mod = type(obj).__module__ or ""
    type_name = type(obj).__name__

    # Polars DataFrame / LazyFrame
    if "polars" in type_mod:
        if hasattr(obj, "collect"):
            obj = obj.limit(max_rows).collect()
        elif hasattr(obj, "head"):
            obj = obj.head(max_rows)
        return obj.to_pandas(), f"polars.{type_name}"

    # Dask DataFrame
    if "dask" in type_mod and hasattr(obj, "head"):
        return obj.head(max_rows, compute=True), f"dask.{type_name}"

    # PySpark DataFrame
    if "pyspark" in type_mod and hasattr(obj, "limit"):
        return obj.limit(max_rows).toPandas(), f"pyspark.{type_name}"

    raise TypeError(f"Unsupported big-data frame type: {type_mod}.{type_name}")


def gpu_zscore_outliers(values: np.ndarray, threshold: float = 3.5) -> Optional[np.ndarray]:
    """Use PyTorch CUDA GPU if available for fast vectorized Z-score outlier masks."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return None
        t = torch.as_tensor(values, dtype=torch.float32, device="cuda")
        mean = torch.mean(t)
        std = torch.std(t)
        if std.item() <= 1e-12:
            return np.zeros(len(values), dtype=bool)
        z = torch.abs((t - mean) / std) > threshold
        return z.cpu().numpy()
    except Exception:
        return None


class ScalableEngine:
    """Chunked streaming analysis + parallel analyzer execution + memory-aware reservoir sampling."""

    def __init__(self, config: Optional[SentinelConfig] = None, max_workers: int = 4) -> None:
        self.config = config or SentinelConfig()
        self.max_workers = max_workers

    def stream_csv_or_jsonl(
        self,
        path: Union[str, Path],
        chunksize: int = 50000,
        reservoir_size: int = 50000,
    ) -> Tuple[StreamingStats, pd.DataFrame]:
        """Stream a large CSV or JSONL file in chunks, computing exact online stats and a reservoir sample."""
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            reader = pd.read_csv(file_path, chunksize=chunksize)
        elif suffix == ".tsv":
            reader = pd.read_csv(file_path, sep="\t", chunksize=chunksize)
        elif suffix in {".jsonl", ".ndjson"}:
            reader = pd.read_json(file_path, lines=True, chunksize=chunksize)
        else:
            raise ValueError(f"Chunked streaming supports .csv, .tsv, .jsonl/.ndjson; got '{suffix}'.")

        stats = StreamingStats()
        seen_hashes: set[int] = set()
        rng = np.random.default_rng(self.config.random_state)
        reservoir_chunks: List[pd.DataFrame] = []

        for chunk in reader:
            n_chunk = len(chunk)
            if n_chunk == 0:
                continue
            stats.total_rows += n_chunk

            # Exact streaming duplicate count via 64-bit row hashes
            row_hashes = pd.util.hash_pandas_object(chunk.astype(str), index=False).tolist()
            for h in row_hashes:
                if h in seen_hashes:
                    stats.exact_duplicate_rows += 1
                else:
                    if len(seen_hashes) < 2_000_000:  # Cap hash set memory
                        seen_hashes.add(h)

            # Online Welford update per numeric column + missing counts
            for col in chunk.columns:
                col_str = str(col)
                miss = int(chunk[col].isna().sum())
                stats.missing_counts[col_str] = stats.missing_counts.get(col_str, 0) + miss

                if pd.api.types.is_numeric_dtype(chunk[col]) and not pd.api.types.is_bool_dtype(chunk[col]):
                    vals = pd.to_numeric(chunk[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
                    if len(vals) == 0:
                        continue
                    n_b = len(vals)
                    mean_b = float(np.mean(vals))
                    m2_b = float(np.sum((vals - mean_b) ** 2))
                    min_b, max_b = float(np.min(vals)), float(np.max(vals))

                    n_a = stats.n_valid.get(col_str, 0)
                    if n_a == 0:
                        stats.n_valid[col_str] = n_b
                        stats.means[col_str] = mean_b
                        stats.m2[col_str] = m2_b
                        stats.mins[col_str] = min_b
                        stats.maxs[col_str] = max_b
                    else:
                        mean_a = stats.means[col_str]
                        n_tot = n_a + n_b
                        delta = mean_b - mean_a
                        stats.means[col_str] = mean_a + delta * (n_b / n_tot)
                        stats.m2[col_str] = stats.m2[col_str] + m2_b + (delta ** 2) * (n_a * n_b / n_tot)
                        stats.n_valid[col_str] = n_tot
                        stats.mins[col_str] = min(stats.mins[col_str], min_b)
                        stats.maxs[col_str] = max(stats.maxs[col_str], max_b)

            # Proportional chunk sampling into bounded reservoir
            take = min(n_chunk, max(1, int(reservoir_size * (n_chunk / max(stats.total_rows, 1)))))
            sample_idx = rng.choice(n_chunk, size=take, replace=False) if n_chunk > take else np.arange(n_chunk)
            reservoir_chunks.append(chunk.iloc[sample_idx])

        if reservoir_chunks:
            sample_df = pd.concat(reservoir_chunks, ignore_index=True)
            if len(sample_df) > reservoir_size:
                sample_df = sample_df.sample(n=reservoir_size, random_state=self.config.random_state).reset_index(drop=True)
        else:
            sample_df = pd.DataFrame()
        return stats, sample_df

    def run_parallel_analyzers(
        self, bundle: DatasetBundle, analyzers: List[BaseAnalyzer]
    ) -> ReliabilityReport:
        """Execute independent analyzers concurrently via a thread pool."""
        results: Dict[str, AnalyzerResult] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(analyzers)))) as pool:
            futures = {pool.submit(an.analyze, bundle): an.category for an in analyzers}
            for fut, cat in futures.items():
                results[cat] = fut.result()

        overall = compute_overall_score(results, self.config)
        return ReliabilityReport(
            bundle=bundle,
            results=results,
            overall_score=overall,
            grade=score_to_grade(overall),
            config=self.config,
        )
