"""Specialized loaders and reliability checks for audio, video, geospatial, medical imaging, and genomic datasets."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .analyzers.base import BaseAnalyzer, compute_category_score
from .types import AnalyzerResult, DatasetBundle, Issue, Modality, Severity

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MEDICAL_EXTENSIONS = {".dcm", ".nii"}
GENOMIC_EXTENSIONS = {".fa", ".fasta", ".fq", ".fastq", ".vcf"}
DNA_SEQ_RE = re.compile(r"^[ACGTUNacgtun]{10,}$")


def extract_audio_records_from_paths(
    paths: Sequence[Path], labels: Optional[Sequence[Optional[str]]] = None
) -> pd.DataFrame:
    """Extract metadata and signal statistics from audio files (.wav native via stdlib wave)."""
    records: List[Dict[str, Any]] = []
    for idx, p in enumerate(paths):
        path = Path(p)
        rec: Dict[str, Any] = {
            "audio_path": str(path),
            "file_name": path.name,
            "file_ext": path.suffix.lower(),
            "file_size_bytes": np.nan,
            "is_readable": False,
            "sample_rate": np.nan,
            "channels": np.nan,
            "duration_sec": np.nan,
            "rms_energy": np.nan,
            "clipping_rate": np.nan,
            "is_silent": False,
            "md5_hash": None,
        }
        if labels is not None:
            rec["label"] = labels[idx]

        if not path.exists() or not path.is_file():
            records.append(rec)
            continue

        try:
            raw = path.read_bytes()
            rec["file_size_bytes"] = len(raw)
            rec["md5_hash"] = hashlib.md5(raw).hexdigest()
        except Exception:
            records.append(rec)
            continue

        if len(raw) == 0:
            records.append(rec)
            continue

        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    n_frames = wf.getnframes()
                    sampwidth = wf.getsampwidth()
                    frames = wf.readframes(min(n_frames, sr * 60))
                    rec["is_readable"] = True
                    rec["sample_rate"] = int(sr)
                    rec["channels"] = int(ch)
                    rec["duration_sec"] = round(float(n_frames / sr), 4) if sr > 0 else 0.0
                    if frames and sampwidth in (1, 2, 4):
                        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sampwidth]
                        arr = np.frombuffer(frames, dtype=dtype).astype(np.float64)
                        max_val = float(2 ** (8 * sampwidth - 1)) if sampwidth > 1 else 128.0
                        if sampwidth == 1:
                            arr = arr - 128.0
                        norm = arr / max_val
                        rms = float(np.sqrt(np.mean(norm ** 2))) if len(norm) else 0.0
                        rec["rms_energy"] = round(rms, 6)
                        rec["clipping_rate"] = round(float(np.mean(np.abs(norm) >= 0.99)), 6)
                        rec["is_silent"] = bool(rms < 1e-4)
            except Exception:
                rec["is_readable"] = False
        else:
            rec["is_readable"] = True

        records.append(rec)
    return pd.DataFrame(records)


def extract_video_records_from_paths(
    paths: Sequence[Path], labels: Optional[Sequence[Optional[str]]] = None
) -> pd.DataFrame:
    """Extract metadata from video files using OpenCV when installed."""
    try:
        import cv2  # type: ignore

        has_cv2 = True
    except ImportError:
        cv2 = None
        has_cv2 = False

    records: List[Dict[str, Any]] = []
    for idx, p in enumerate(paths):
        path = Path(p)
        rec: Dict[str, Any] = {
            "video_path": str(path),
            "file_name": path.name,
            "file_ext": path.suffix.lower(),
            "file_size_bytes": path.stat().st_size if path.exists() else np.nan,
            "is_readable": False,
            "frame_count": np.nan,
            "fps": np.nan,
            "duration_sec": np.nan,
            "width": np.nan,
            "height": np.nan,
            "md5_hash": None,
        }
        if labels is not None:
            rec["label"] = labels[idx]
        if not path.exists() or not path.is_file() or path.stat().st_size == 0:
            records.append(rec)
            continue

        try:
            rec["md5_hash"] = hashlib.md5(path.read_bytes()).hexdigest()
        except Exception:
            pass

        if has_cv2 and cv2 is not None:
            cap = cv2.VideoCapture(str(path))
            try:
                if cap.isOpened():
                    fc = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = float(cap.get(cv2.CAP_PROP_FPS))
                    w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    ok, _ = cap.read()
                    rec["is_readable"] = bool(ok)
                    rec["frame_count"] = int(fc) if fc > 0 else np.nan
                    rec["fps"] = round(fps, 3) if fps > 0 else np.nan
                    rec["duration_sec"] = round(fc / fps, 3) if (fc > 0 and fps > 0) else np.nan
                    rec["width"] = int(w) if w > 0 else np.nan
                    rec["height"] = int(h) if h > 0 else np.nan
            finally:
                cap.release()
        else:
            rec["is_readable"] = True
        records.append(rec)
    return pd.DataFrame(records)


def load_geojson_file(path: Path) -> pd.DataFrame:
    """Load a GeoJSON FeatureCollection into a flat DataFrame with lat/lon columns."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    features = raw.get("features", []) if isinstance(raw, dict) else []
    records: List[Dict[str, Any]] = []
    for feat in features:
        props = dict(feat.get("properties") or {})
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        props["geometry_type"] = gtype
        if gtype == "Point" and isinstance(coords, (list, tuple)) and len(coords) >= 2:
            props["longitude"] = coords[0]
            props["latitude"] = coords[1]
        elif coords is not None:
            props["geometry_coords"] = str(coords)[:120]
        records.append(props)
    return pd.DataFrame(records)


def load_genomic_file(path: Path) -> pd.DataFrame:
    """Load FASTA, FASTQ, or VCF genomic records into a DataFrame."""
    name_low = path.name.lower()
    if name_low.endswith(".gz"):
        opener = lambda: gzip.open(path, "rt", encoding="utf-8", errors="replace")
        stem_low = name_low[:-3]
    else:
        opener = lambda: path.open("rt", encoding="utf-8", errors="replace")
        stem_low = name_low

    records: List[Dict[str, Any]] = []
    if stem_low.endswith((".fa", ".fasta")):
        seq_id: Optional[str] = None
        chunks: List[str] = []
        with opener() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if seq_id is not None:
                        seq = "".join(chunks)
                        records.append(_genomic_seq_record(seq_id, seq))
                    seq_id = line[1:].split()[0]
                    chunks = []
                else:
                    chunks.append(line)
            if seq_id is not None:
                records.append(_genomic_seq_record(seq_id, "".join(chunks)))
    elif stem_low.endswith((".fq", ".fastq")):
        with opener() as fh:
            lines = [l.rstrip("\r\n") for l in fh]
        for i in range(0, len(lines) - 3, 4):
            header, seq, _, qual = lines[i : i + 4]
            sid = header[1:].split()[0] if header.startswith("@") else f"read_{i//4}"
            rec = _genomic_seq_record(sid, seq)
            if qual:
                phred = [ord(c) - 33 for c in qual]
                rec["mean_phred_quality"] = round(float(np.mean(phred)), 2)
            records.append(rec)
    elif stem_low.endswith(".vcf"):
        cols = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER"]
        with opener() as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 7:
                    records.append(dict(zip(cols, parts[:7])))
    return pd.DataFrame(records)


def _genomic_seq_record(seq_id: str, seq: str) -> Dict[str, Any]:
    s_up = seq.upper()
    n = len(s_up)
    gc = (s_up.count("G") + s_up.count("C")) / n if n > 0 else 0.0
    ambig = s_up.count("N") / n if n > 0 else 0.0
    return {
        "seq_id": seq_id,
        "sequence": s_up,
        "seq_length": n,
        "gc_content": round(gc, 4),
        "ambiguous_n_rate": round(ambig, 4),
        "seq_md5": hashlib.md5(s_up.encode("utf-8")).hexdigest(),
    }


def extract_medical_image_records(paths: Sequence[Path]) -> pd.DataFrame:
    """Extract DICOM/NIfTI metadata and PHI warnings using pydicom/nibabel when installed."""
    try:
        import pydicom  # type: ignore
    except ImportError:
        pydicom = None

    records: List[Dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        rec: Dict[str, Any] = {
            "med_path": str(path),
            "file_name": path.name,
            "file_ext": path.suffix.lower(),
            "file_size_bytes": path.stat().st_size if path.exists() else np.nan,
            "is_readable": False,
            "rows": np.nan,
            "cols": np.nan,
            "modality_tag": None,
            "has_patient_phi_tag": False,
            "md5_hash": None,
        }
        if not path.exists() or not path.is_file() or path.stat().st_size == 0:
            records.append(rec)
            continue
        raw = path.read_bytes()
        rec["md5_hash"] = hashlib.md5(raw).hexdigest()
        if path.suffix.lower() == ".dcm":
            if pydicom is not None:
                try:
                    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
                    rec["is_readable"] = True
                    rec["rows"] = int(getattr(ds, "Rows", 0) or 0) or np.nan
                    rec["cols"] = int(getattr(ds, "Columns", 0) or 0) or np.nan
                    rec["modality_tag"] = str(getattr(ds, "Modality", "")) or None
                    phi_present = any(bool(getattr(ds, tag, None)) for tag in ("PatientName", "PatientID", "PatientBirthDate"))
                    rec["has_patient_phi_tag"] = phi_present
                except Exception:
                    rec["is_readable"] = False
            else:
                # Check DICOM preamble "DICM" at offset 128
                rec["is_readable"] = len(raw) > 132 and raw[128:132] == b"DICM"
        else:
            rec["is_readable"] = len(raw) > 0
        records.append(rec)
    return pd.DataFrame(records)


class ModalityAnalyzer(BaseAnalyzer):
    """Runs specialized reliability checks for audio, video, geospatial, medical imaging, and genomic data."""

    category = "modality"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty:
            return AnalyzerResult(category=self.category, score=100.0, skipped=True, skip_reason="Empty dataset.")

        issues: List[Issue] = []

        # Audio checks
        if bundle.modality == Modality.AUDIO or "sample_rate" in df.columns:
            if "is_readable" in df.columns:
                bad = int((~df["is_readable"].fillna(False).astype(bool)).sum())
                if bad > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="CORRUPT_AUDIO_FILES",
                            severity=Severity.HIGH,
                            title="Unreadable or corrupt audio files",
                            description=f"{bad} audio file(s) could not be decoded.",
                            metrics={"corrupt_count": bad},
                            recommendation="Re-encode or remove corrupted audio clips.",
                        )
                    )
            if "is_silent" in df.columns:
                silent = int(df["is_silent"].fillna(False).astype(bool).sum())
                if silent > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="SILENT_AUDIO_CLIPS",
                            severity=Severity.MEDIUM,
                            title="Silent audio clips detected",
                            description=f"{silent} audio clip(s) have near-zero RMS energy.",
                            metrics={"silent_count": silent},
                            recommendation="Trim or filter silent recordings before ASR/audio classification.",
                        )
                    )
            if "clipping_rate" in df.columns:
                clipped = int((df["clipping_rate"].dropna() > 0.01).sum())
                if clipped > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="AUDIO_CLIPPING",
                            severity=Severity.LOW,
                            title="Audio waveform clipping detected",
                            description=f"{clipped} audio file(s) have >1% clipped samples.",
                            metrics={"clipped_files": clipped},
                            recommendation="Apply gain normalization or inspect microphone saturation.",
                        )
                    )
            if "sample_rate" in df.columns and df["sample_rate"].dropna().nunique() > 1:
                issues.append(
                    Issue(
                        category=self.category,
                        code="MIXED_SAMPLE_RATES",
                        severity=Severity.MEDIUM,
                        title="Inconsistent audio sample rates",
                        description="Audio files use multiple sampling rates.",
                        affected_columns=["sample_rate"],
                        metrics={"sample_rates": df["sample_rate"].dropna().value_counts().to_dict()},
                        recommendation="Resample all audio clips to a canonical target sample rate (e.g. 16 kHz).",
                    )
                )

        # Video checks
        if bundle.modality == Modality.VIDEO or ("frame_count" in df.columns and "fps" in df.columns):
            if "is_readable" in df.columns:
                bad_v = int((~df["is_readable"].fillna(False).astype(bool)).sum())
                if bad_v > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="CORRUPT_VIDEO_FILES",
                            severity=Severity.HIGH,
                            title="Unreadable or corrupt video files",
                            description=f"{bad_v} video file(s) failed decoding.",
                            metrics={"corrupt_count": bad_v},
                            recommendation="Verify video codecs and drop damaged files.",
                        )
                    )
            if "fps" in df.columns and df["fps"].dropna().nunique() > 1:
                issues.append(
                    Issue(
                        category=self.category,
                        code="INCONSISTENT_VIDEO_FPS",
                        severity=Severity.LOW,
                        title="Varying video frame rates (FPS)",
                        description="Dataset mixes multiple frame rates across clips.",
                        affected_columns=["fps"],
                        recommendation="Normalize frame sampling rate in your video loader.",
                    )
                )

        # Geospatial checks
        lat_cols = [c for c in df.columns if re.fullmatch(r"(lat|latitude)", str(c), re.IGNORECASE)]
        lon_cols = [c for c in df.columns if re.fullmatch(r"(lon|lng|long|longitude)", str(c), re.IGNORECASE)]
        if lat_cols and lon_cols:
            lat = pd.to_numeric(df[lat_cols[0]], errors="coerce")
            lon = pd.to_numeric(df[lon_cols[0]], errors="coerce")
            out_bounds = ((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)).fillna(False)
            n_oob = int(out_bounds.sum())
            if n_oob > 0:
                issues.append(
                    Issue(
                        category=self.category,
                        code="INVALID_GEOSPATIAL_COORDINATES",
                        severity=Severity.HIGH,
                        title="Out-of-bounds latitude/longitude coordinates",
                        description=f"{n_oob} record(s) fall outside valid lat [-90, 90] or lon [-180, 180] ranges.",
                        affected_columns=[lat_cols[0], lon_cols[0]],
                        metrics={"out_of_bounds_count": n_oob},
                        recommendation="Check for swapped lat/lon columns or invalid coordinate projections.",
                    )
                )
            null_island = int(((lat.abs() < 1e-6) & (lon.abs() < 1e-6)).sum())
            if null_island > 0:
                issues.append(
                    Issue(
                        category=self.category,
                        code="NULL_ISLAND_COORDINATES",
                        severity=Severity.MEDIUM,
                        title="Null-Island (0, 0) placeholder coordinates detected",
                        description=f"{null_island} record(s) sit at (0.0, 0.0) indicating failed geocoding.",
                        affected_columns=[lat_cols[0], lon_cols[0]],
                        metrics={"null_island_count": null_island},
                        recommendation="Replace (0, 0) default geocoding artifacts with NaN.",
                    )
                )

        # Medical imaging checks
        if bundle.modality == Modality.MEDICAL_IMAGE or "has_patient_phi_tag" in df.columns:
            if "has_patient_phi_tag" in df.columns:
                phi_cnt = int(df["has_patient_phi_tag"].fillna(False).astype(bool).sum())
                if phi_cnt > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="MEDICAL_DICOM_PHI_TAGS",
                            severity=Severity.CRITICAL,
                            title="Unredacted Patient PHI tags detected in DICOM headers",
                            description=f"{phi_cnt} medical image(s) still contain patient name/ID/birth-date DICOM tags.",
                            affected_columns=["has_patient_phi_tag"],
                            metrics={"phi_file_count": phi_cnt},
                            recommendation="De-identify DICOM headers before sharing or model training (HIPAA/GDPR).",
                        )
                    )

        # Genomic checks
        if bundle.modality == Modality.GENOMIC or "ambiguous_n_rate" in df.columns:
            if "ambiguous_n_rate" in df.columns:
                high_n = int((df["ambiguous_n_rate"].dropna() > 0.10).sum())
                if high_n > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="GENOMIC_HIGH_AMBIGUOUS_BASES",
                            severity=Severity.MEDIUM,
                            title="High ambiguous base ('N') rate in genomic sequences",
                            description=f"{high_n} sequence(s) contain >10% ambiguous 'N' bases.",
                            affected_columns=["ambiguous_n_rate"],
                            metrics={"affected_sequences": high_n},
                            recommendation="Filter or trim low-quality sequences with excessive 'N' bases.",
                        )
                    )
            if "mean_phred_quality" in df.columns:
                low_q = int((df["mean_phred_quality"].dropna() < 20.0).sum())
                if low_q > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="GENOMIC_LOW_PHRED_QUALITY",
                            severity=Severity.MEDIUM,
                            title="Low base-call Phred quality reads",
                            description=f"{low_q} FASTQ read(s) have mean Phred quality < 20.",
                            affected_columns=["mean_phred_quality"],
                            metrics={"low_quality_reads": low_q},
                            recommendation="Trim or filter low-Phred reads (e.g. Q >= 20) prior to alignment/modeling.",
                        )
                    )

        score = compute_category_score(issues)
        return AnalyzerResult(category=self.category, score=score, issues=issues)
