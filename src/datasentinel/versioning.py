"""Dataset versioning and historical reliability comparison system."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .report import ReliabilityReport


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 content fingerprint for a DataFrame."""
    h = hashlib.sha256()
    h.update("|".join(map(str, df.columns)).encode("utf-8"))
    h.update("|".join(map(str, df.dtypes)).encode("utf-8"))
    if not df.empty:
        row_hashes = pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy()
        h.update(row_hashes.tobytes())
    return h.hexdigest()


@dataclass
class DatasetVersion:
    """Metadata and reliability snapshot of a dataset version."""

    version_id: str
    content_hash: str
    created_at: str
    n_rows: int
    n_cols: int
    schema: Dict[str, str]
    overall_score: float
    grade: str
    category_scores: Dict[str, float]
    issue_codes: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version_id": self.version_id,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "schema": self.schema,
            "overall_score": self.overall_score,
            "grade": self.grade,
            "category_scores": self.category_scores,
            "issue_codes": self.issue_codes,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetVersion":
        return cls(**data)


@dataclass
class VersionDiff:
    """Comparison between two dataset versions."""

    base_version: str
    target_version: str
    content_changed: bool
    row_delta: int
    col_delta: int
    score_delta: float
    added_columns: List[str]
    removed_columns: List[str]
    dtype_changes: Dict[str, Dict[str, str]]
    new_issues: List[str]
    resolved_issues: List[str]
    persisting_issues: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_version": self.base_version,
            "target_version": self.target_version,
            "content_changed": self.content_changed,
            "row_delta": self.row_delta,
            "col_delta": self.col_delta,
            "score_delta": round(self.score_delta, 2),
            "added_columns": self.added_columns,
            "removed_columns": self.removed_columns,
            "dtype_changes": self.dtype_changes,
            "new_issues": self.new_issues,
            "resolved_issues": self.resolved_issues,
            "persisting_issues": self.persisting_issues,
        }


class VersionRegistry:
    """Persists dataset reliability versions and computes version-to-version diffs."""

    def __init__(self, store_path: Optional[Union[str, Path]] = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self._versions: Dict[str, DatasetVersion] = {}
        if self.store_path and self.store_path.exists():
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            for vid, vdata in raw.items():
                self._versions[vid] = DatasetVersion.from_dict(vdata)

    def _save(self) -> None:
        if self.store_path:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {vid: v.to_dict() for vid, v in self._versions.items()}
            self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register(
        self, version_id: str, report: ReliabilityReport, notes: str = ""
    ) -> DatasetVersion:
        df = report.bundle.df
        ver = DatasetVersion(
            version_id=version_id,
            content_hash=compute_dataframe_hash(df),
            created_at=datetime.now(timezone.utc).isoformat(),
            n_rows=report.bundle.n_rows,
            n_cols=report.bundle.n_cols,
            schema={c: str(df[c].dtype) for c in df.columns},
            overall_score=report.overall_score,
            grade=report.grade,
            category_scores={k: round(r.score, 2) for k, r in report.results.items() if not r.skipped},
            issue_codes=sorted({i.code for i in report.issues}),
            notes=notes,
        )
        self._versions[version_id] = ver
        self._save()
        return ver

    def get(self, version_id: str) -> DatasetVersion:
        if version_id not in self._versions:
            raise KeyError(f"Version '{version_id}' not found in registry.")
        return self._versions[version_id]

    def list_versions(self) -> List[DatasetVersion]:
        return list(self._versions.values())

    def compare(self, base_version_id: str, target_version_id: str) -> VersionDiff:
        v1 = self.get(base_version_id)
        v2 = self.get(target_version_id)

        cols1 = set(v1.schema.keys())
        cols2 = set(v2.schema.keys())
        added = sorted(cols2 - cols1)
        removed = sorted(cols1 - cols2)
        dtype_changes = {
            c: {"from": v1.schema[c], "to": v2.schema[c]}
            for c in sorted(cols1 & cols2)
            if v1.schema[c] != v2.schema[c]
        }

        iss1 = set(v1.issue_codes)
        iss2 = set(v2.issue_codes)

        return VersionDiff(
            base_version=base_version_id,
            target_version=target_version_id,
            content_changed=(v1.content_hash != v2.content_hash),
            row_delta=v2.n_rows - v1.n_rows,
            col_delta=v2.n_cols - v1.n_cols,
            score_delta=v2.overall_score - v1.overall_score,
            added_columns=added,
            removed_columns=removed,
            dtype_changes=dtype_changes,
            new_issues=sorted(iss2 - iss1),
            resolved_issues=sorted(iss1 - iss2),
            persisting_issues=sorted(iss1 & iss2),
        )
