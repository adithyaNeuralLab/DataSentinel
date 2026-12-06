"""Data lineage and provenance tracking for reproducibility and auditability."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .cleaning import CleaningResult
from .report import ReliabilityReport
from .versioning import compute_dataframe_hash


@dataclass
class LineageEvent:
    """Single immutable provenance record in a dataset's lifecycle."""

    event_id: str
    event_type: str
    timestamp: str
    source: str
    data_hash: str
    schema_snapshot: Dict[str, str]
    parent_event_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "source": self.source,
            "data_hash": self.data_hash,
            "schema_snapshot": self.schema_snapshot,
            "parent_event_id": self.parent_event_id,
            "details": self.details,
        }


class LineageTracker:
    """Records ingestion sources, file hashes, cleaning transforms, and validation history."""

    def __init__(self, persist_path: Optional[Union[str, Path]] = None) -> None:
        self.persist_path = Path(persist_path) if persist_path else None
        self.events: List[LineageEvent] = []
        if self.persist_path and self.persist_path.exists():
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            self.events = [LineageEvent(**e) for e in raw]

    def _next_id(self, prefix: str) -> str:
        return f"{prefix}_{len(self.events) + 1:04d}"

    def _save(self) -> None:
        if self.persist_path:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text(json.dumps([e.to_dict() for e in self.events], indent=2), encoding="utf-8")

    @staticmethod
    def file_sha256(path: Union[str, Path]) -> str:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def record_validation(
        self,
        report: ReliabilityReport,
        source_uri: Optional[str] = None,
        parent_event_id: Optional[str] = None,
    ) -> LineageEvent:
        df = report.bundle.df
        file_hash = None
        src = source_uri or report.bundle.source_name
        if source_uri and Path(source_uri).is_file():
            file_hash = self.file_sha256(source_uri)

        ev = LineageEvent(
            event_id=self._next_id("val"),
            event_type="validation",
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=src,
            data_hash=compute_dataframe_hash(df),
            schema_snapshot={c: str(df[c].dtype) for c in df.columns},
            parent_event_id=parent_event_id or (self.events[-1].event_id if self.events else None),
            details={
                "file_sha256": file_hash,
                "overall_score": report.overall_score,
                "grade": report.grade,
                "is_reliable": report.is_reliable(),
                "issue_count": len(report.issues),
            },
        )
        self.events.append(ev)
        self._save()
        return ev

    def record_cleaning(
        self,
        cleaning_result: CleaningResult,
        source_name: str = "dataset",
        parent_event_id: Optional[str] = None,
    ) -> LineageEvent:
        df = cleaning_result.cleaned_df
        ev = LineageEvent(
            event_id=self._next_id("clean"),
            event_type="cleaning",
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=source_name,
            data_hash=compute_dataframe_hash(df),
            schema_snapshot={c: str(df[c].dtype) for c in df.columns},
            parent_event_id=parent_event_id or (self.events[-1].event_id if self.events else None),
            details=cleaning_result.summary(),
        )
        self.events.append(ev)
        self._save()
        return ev

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        payload = json.dumps([e.to_dict() for e in self.events], indent=2)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload
