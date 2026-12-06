"""Universal dataset ingestion, modality detection, and schema inference."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .config import SentinelConfig
from .modalities import (
    AUDIO_EXTENSIONS,
    GENOMIC_EXTENSIONS,
    MEDICAL_EXTENSIONS,
    VIDEO_EXTENSIONS,
    extract_audio_records_from_paths,
    extract_medical_image_records,
    extract_video_records_from_paths,
    load_genomic_file,
    load_geojson_file,
)
from .scalable import coerce_bigdata_frame
from .types import ColumnRole, ColumnSchema, DatasetBundle, Modality

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".tif", ".webp"}
SPLIT_KEY_CANDIDATES = (
    ("train", "test"),
    ("train", "val"),
    ("train", "validation"),
    ("reference", "current"),
    ("ref", "cur"),
    ("baseline", "current"),
)
ID_NAME_RE = re.compile(r"(^id$|_id$|^uuid$|^guid$|^key$|_key$|^index$)", re.IGNORECASE)
BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "0", "1", "t", "f"}


def _is_image_path_series(series: pd.Series) -> bool:
    non_null = series.dropna().head(50)
    if non_null.empty:
        return False
    matches = 0
    for val in non_null:
        if isinstance(val, (str, Path)):
            suffix = Path(str(val)).suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                matches += 1
    return (matches / len(non_null)) >= 0.8


def _is_datetime_string_series(series: pd.Series) -> bool:
    non_null = series.dropna().head(50)
    if non_null.empty:
        return False
    str_vals = [str(v).strip() for v in non_null if isinstance(v, (str, bytes))]
    if len(str_vals) / len(non_null) < 0.8:
        return False
    # Reject plain numeric strings like "2020" or "12345"
    if all(re.fullmatch(r"[+-]?\d+(\.\d+)?", s) for s in str_vals):
        return False
    parsed = pd.to_datetime(pd.Series(str_vals), errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _compute_dhash_from_pil(img: Any, hash_size: int = 8) -> Optional[str]:
    """Compute perceptual difference hash (dHash) as hex string."""
    try:
        gray = img.convert("L").resize((hash_size + 1, hash_size))
        pixels = np.asarray(gray, dtype=np.int16)
        diff = pixels[:, 1:] > pixels[:, :-1]
        bits = "".join("1" if b else "0" for b in diff.flatten())
        return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"
    except Exception:
        return None


def _extract_image_records_from_paths(
    paths: Sequence[Path], labels: Optional[Sequence[Optional[str]]] = None
) -> pd.DataFrame:
    """Extract metadata and perceptual/pixel features from a sequence of image paths."""
    try:
        from PIL import Image  # type: ignore

        has_pil = True
    except ImportError:
        Image = None
        has_pil = False

    records: List[Dict[str, Any]] = []
    for idx, p in enumerate(paths):
        path = Path(p)
        rec: Dict[str, Any] = {
            "image_path": str(path),
            "file_name": path.name,
            "file_ext": path.suffix.lower(),
            "file_size_bytes": np.nan,
            "is_readable": False,
            "width": np.nan,
            "height": np.nan,
            "aspect_ratio": np.nan,
            "channels": np.nan,
            "color_mode": None,
            "mean_intensity": np.nan,
            "std_intensity": np.nan,
            "md5_hash": None,
            "dhash": None,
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

        if has_pil and Image is not None:
            try:
                with Image.open(path) as img:
                    img.load()
                    w, h = img.size
                    rec["is_readable"] = True
                    rec["width"] = int(w)
                    rec["height"] = int(h)
                    rec["aspect_ratio"] = round(float(w) / float(h), 4) if h > 0 else np.nan
                    rec["color_mode"] = str(img.mode)
                    arr = np.asarray(img)
                    rec["channels"] = 1 if arr.ndim == 2 else int(arr.shape[2])
                    rec["mean_intensity"] = float(np.mean(arr))
                    rec["std_intensity"] = float(np.std(arr))
                    rec["dhash"] = _compute_dhash_from_pil(img)
            except Exception:
                rec["is_readable"] = False
        else:
            # Fallback without Pillow: mark non-empty image readable by extension
            rec["is_readable"] = True

        records.append(rec)

    return pd.DataFrame(records)


def _extract_image_records_from_array(arr: np.ndarray) -> pd.DataFrame:
    """Convert a 3D/4D image tensor/array batch into an image feature DataFrame."""
    if arr.ndim == 3:
        # Assume (N, H, W) grayscale batch
        batch = arr[..., np.newaxis]
    elif arr.ndim == 4:
        # Detect channel-first (N, C, H, W) vs channel-last (N, H, W, C)
        if arr.shape[1] in (1, 3, 4) and arr.shape[3] not in (1, 3, 4):
            batch = np.transpose(arr, (0, 2, 3, 1))
        else:
            batch = arr
    else:
        raise ValueError(f"Expected 3D or 4D array for image batch, got shape {arr.shape}")

    records: List[Dict[str, Any]] = []
    for idx in range(batch.shape[0]):
        img = batch[idx]
        h, w, c = img.shape
        img_bytes = np.ascontiguousarray(img).tobytes()
        # Simple 8x8 dHash on grayscale mean
        gray = img.mean(axis=2)
        h_step = max(1, h // 8)
        w_step = max(1, w // 9)
        down = gray[::h_step, ::w_step][:8, :9]
        if down.shape[0] >= 2 and down.shape[1] >= 2:
            diff = down[:, 1:] > down[:, :-1]
            bits = "".join("1" if b else "0" for b in diff.flatten())
            dhash = f"{int(bits, 2):x}" if bits else None
        else:
            dhash = None

        records.append(
            {
                "sample_index": idx,
                "width": int(w),
                "height": int(h),
                "channels": int(c),
                "aspect_ratio": round(float(w) / float(h), 4) if h > 0 else np.nan,
                "mean_intensity": float(np.mean(img)),
                "std_intensity": float(np.std(img)),
                "min_pixel": float(np.min(img)),
                "max_pixel": float(np.max(img)),
                "is_readable": bool(np.all(np.isfinite(img))),
                "md5_hash": hashlib.md5(img_bytes).hexdigest(),
                "dhash": dhash,
            }
        )
    return pd.DataFrame(records)


def _load_directory(dir_path: Path) -> Tuple[pd.DataFrame, Modality, Dict[str, Any]]:
    """Load an image or text dataset from a directory structure."""
    all_files = sorted(p for p in dir_path.rglob("*") if p.is_file())
    image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
    if image_files:
        labels: List[Optional[str]] = []
        has_subdirs = False
        for p in image_files:
            rel = p.relative_to(dir_path)
            if len(rel.parts) > 1:
                has_subdirs = True
                labels.append(rel.parts[0])
            else:
                labels.append(None)
        df = _extract_image_records_from_paths(image_files, labels if has_subdirs else None)
        return df, Modality.IMAGE, {"source_dir": str(dir_path), "n_files": len(image_files)}

    text_files = [p for p in all_files if p.suffix.lower() in {".txt", ".md"}]
    if text_files:
        records = []
        has_subdirs = False
        for p in text_files:
            rel = p.relative_to(dir_path)
            label = rel.parts[0] if len(rel.parts) > 1 else None
            if label is not None:
                has_subdirs = True
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                content = ""
            rec: Dict[str, Any] = {"file_path": str(p), "text": content}
            if has_subdirs or label is not None:
                rec["label"] = label
            records.append(rec)
        return pd.DataFrame(records), Modality.TEXT, {"source_dir": str(dir_path), "n_files": len(text_files)}

    audio_files = [p for p in all_files if p.suffix.lower() in AUDIO_EXTENSIONS]
    if audio_files:
        labels = [p.relative_to(dir_path).parts[0] if len(p.relative_to(dir_path).parts) > 1 else None for p in audio_files]
        has_sub = any(l is not None for l in labels)
        df = extract_audio_records_from_paths(audio_files, labels if has_sub else None)
        return df, Modality.AUDIO, {"source_dir": str(dir_path), "n_files": len(audio_files)}

    video_files = [p for p in all_files if p.suffix.lower() in VIDEO_EXTENSIONS]
    if video_files:
        labels = [p.relative_to(dir_path).parts[0] if len(p.relative_to(dir_path).parts) > 1 else None for p in video_files]
        has_sub = any(l is not None for l in labels)
        df = extract_video_records_from_paths(video_files, labels if has_sub else None)
        return df, Modality.VIDEO, {"source_dir": str(dir_path), "n_files": len(video_files)}

    med_files = [p for p in all_files if p.suffix.lower() in MEDICAL_EXTENSIONS or p.name.lower().endswith(".nii.gz")]
    if med_files:
        df = extract_medical_image_records(med_files)
        return df, Modality.MEDICAL_IMAGE, {"source_dir": str(dir_path), "n_files": len(med_files)}

    raise ValueError(f"Directory '{dir_path}' contains no supported image, audio, video, medical, or text files.")


def _load_file(path: Path, modality_hint: str) -> Tuple[pd.DataFrame, Optional[Modality], Dict[str, Any]]:
    """Load dataset from a local file path."""
    suffix = path.suffix.lower()
    meta: Dict[str, Any] = {"source_file": str(path)}

    if suffix == ".csv":
        return pd.read_csv(path), None, meta
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t"), None, meta
    if suffix == ".parquet":
        return pd.read_parquet(path), None, meta
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path), None, meta
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True), None, meta
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return pd.DataFrame(raw), None, meta
        if isinstance(raw, dict):
            return pd.DataFrame(raw), None, meta
        raise ValueError(f"Unsupported JSON root structure in '{path}'.")
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return _array_to_dataframe(arr, modality_hint)
    if suffix == ".npz":
        npz = np.load(path, allow_pickle=False)
        keys = list(npz.keys())
        if "X" in npz and "y" in npz:
            df, mod, m = _array_to_dataframe(npz["X"], modality_hint)
            df["target"] = np.asarray(npz["y"]).ravel()[: len(df)]
            return df, mod, {**meta, **m}
        if len(keys) == 1:
            return _array_to_dataframe(npz[keys[0]], modality_hint)
        data = {k: np.asarray(npz[k]).ravel() for k in keys}
        return pd.DataFrame(data), None, meta
    if suffix == ".txt":
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return pd.DataFrame({"text": lines}), Modality.TEXT, meta
    if suffix == ".geojson":
        return load_geojson_file(path), Modality.GEOSPATIAL, meta
    if suffix in AUDIO_EXTENSIONS:
        return extract_audio_records_from_paths([path]), Modality.AUDIO, meta
    if suffix in VIDEO_EXTENSIONS:
        return extract_video_records_from_paths([path]), Modality.VIDEO, meta
    if suffix in MEDICAL_EXTENSIONS or path.name.lower().endswith(".nii.gz"):
        return extract_medical_image_records([path]), Modality.MEDICAL_IMAGE, meta
    if suffix in GENOMIC_EXTENSIONS or path.name.lower().endswith((".fa.gz", ".fasta.gz", ".fq.gz", ".fastq.gz", ".vcf.gz")):
        return load_genomic_file(path), Modality.GENOMIC, meta

    raise ValueError(f"Unsupported file extension '{suffix}' for '{path}'.")


def _array_to_dataframe(
    arr: np.ndarray, modality_hint: str = "auto"
) -> Tuple[pd.DataFrame, Optional[Modality], Dict[str, Any]]:
    """Convert a NumPy array into a DataFrame."""
    if arr.dtype.names is not None:
        return pd.DataFrame.from_records(arr), Modality.TABULAR, {"array_shape": arr.shape}
    if arr.ndim == 1:
        if np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.unicode_):
            return pd.DataFrame({"text": arr}), Modality.TEXT, {"array_shape": arr.shape}
        return pd.DataFrame({"feature_0": arr}), Modality.TABULAR, {"array_shape": arr.shape}
    if arr.ndim == 2:
        cols = [f"feature_{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols), Modality.TABULAR, {"array_shape": arr.shape}
    if arr.ndim in (3, 4) or modality_hint == "image":
        return _extract_image_records_from_array(arr), Modality.IMAGE, {"array_shape": arr.shape}
    # Higher-dimensional generic tensor: flatten trailing dims
    reshaped = arr.reshape(arr.shape[0], -1)
    cols = [f"feature_{i}" for i in range(reshaped.shape[1])]
    return pd.DataFrame(reshaped, columns=cols), Modality.TABULAR, {"array_shape": arr.shape}


def _iterable_or_torch_to_dataframe(
    obj: Any, max_rows: Optional[int], modality_hint: str
) -> Tuple[pd.DataFrame, Optional[Modality], Dict[str, Any]]:
    """Normalize HuggingFace, PyTorch, or generic iterable datasets into a DataFrame."""
    # HuggingFace Dataset exposes .to_pandas()
    if hasattr(obj, "to_pandas") and callable(obj.to_pandas):
        df = obj.to_pandas()
        return df, None, {"source_type": type(obj).__name__}

    cap = max_rows or 50000
    items: List[Any] = []
    if hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
        total = len(obj)
        n_take = min(total, cap)
        for i in range(n_take):
            items.append(obj[i])
    elif isinstance(obj, Iterable):
        for i, item in enumerate(obj):
            if i >= cap:
                break
            items.append(item)
    else:
        raise TypeError(f"Cannot convert object of type {type(obj).__name__} to dataset.")

    if not items:
        return pd.DataFrame(), None, {"source_type": type(obj).__name__}

    first = items[0]
    if isinstance(first, dict):
        return pd.DataFrame(items), None, {"source_type": type(obj).__name__}

    # (x, y) tuples (common in PyTorch Dataset)
    if isinstance(first, (tuple, list)) and len(first) == 2:
        xs = [np.asarray(item[0]) for item in items]
        ys = [item[1] for item in items]
        x_arr = np.stack(xs, axis=0)
        df, mod, meta = _array_to_dataframe(x_arr, modality_hint)
        y_vals = [int(y) if hasattr(y, "item") else y for y in ys]
        df["target"] = y_vals
        meta["source_type"] = type(obj).__name__
        return df, mod, meta

    if isinstance(first, str):
        return pd.DataFrame({"text": items}), Modality.TEXT, {"source_type": type(obj).__name__}

    arr = np.asarray(items)
    df, mod, meta = _array_to_dataframe(arr, modality_hint)
    meta["source_type"] = type(obj).__name__
    return df, mod, meta


def _coerce_single_source(
    source: Any,
    modality_hint: str = "auto",
    max_rows: Optional[int] = 50000,
) -> Tuple[pd.DataFrame, Optional[Modality], str, Dict[str, Any]]:
    """Coerce any single supported dataset source into (DataFrame, modality_hint, name, metadata)."""
    if isinstance(source, pd.DataFrame):
        return source.copy(), None, "DataFrame", {}

    if isinstance(source, pd.Series):
        col_name = str(source.name) if source.name is not None else "value"
        return source.to_frame(name=col_name), None, "Series", {}

    type_mod = type(source).__module__ or ""
    if any(pkg in type_mod for pkg in ("polars", "dask", "pyspark")):
        df_bd, bd_name = coerce_bigdata_frame(source, max_rows=max_rows or 50000)
        return df_bd, None, bd_name, {"bigdata_backend": bd_name}

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: '{path}'")
        if path.is_dir():
            df, mod, meta = _load_directory(path)
            return df, mod, path.name or str(path), meta
        df, mod, meta = _load_file(path, modality_hint)
        return df, mod, path.name, meta

    if isinstance(source, np.ndarray):
        df, mod, meta = _array_to_dataframe(source, modality_hint)
        return df, mod, "ndarray", meta

    if isinstance(source, tuple) and len(source) == 2 and not isinstance(source[0], (dict, str)):
        # (X, y) tuple
        x_raw, y_raw = source
        df, mod, name, meta = _coerce_single_source(x_raw, modality_hint, max_rows)
        y_arr = np.asarray(y_raw).ravel()
        if len(y_arr) != len(df):
            raise ValueError(f"X length ({len(df)}) does not match y length ({len(y_arr)}).")
        df["target"] = y_arr
        return df, mod, name, meta

    if isinstance(source, dict):
        return pd.DataFrame(source), None, "dict", {}

    if isinstance(source, (list, tuple)):
        if len(source) == 0:
            return pd.DataFrame(), None, "list", {}
        if all(isinstance(x, (str, Path)) and Path(str(x)).suffix.lower() in IMAGE_EXTENSIONS for x in source[:20]):
            paths = [Path(str(x)) for x in source]
            return _extract_image_records_from_paths(paths), Modality.IMAGE, "image_list", {}
        if all(isinstance(x, str) for x in source[:50]):
            return pd.DataFrame({"text": list(source)}), Modality.TEXT, "text_list", {}
        if isinstance(source[0], dict):
            return pd.DataFrame(source), None, "records", {}
        arr = np.asarray(source)
        df, mod, meta = _array_to_dataframe(arr, modality_hint)
        return df, mod, "sequence", meta

    # Duck-typed datasets (HuggingFace, PyTorch, custom iterables)
    df, mod, meta = _iterable_or_torch_to_dataframe(source, max_rows, modality_hint)
    return df, mod, type(source).__name__, meta


def _maybe_extract_splits(data: Any) -> Tuple[Any, Optional[Any], str, Optional[str]]:
    """Detect split dictionaries like {'train': ..., 'test': ...} or HuggingFace DatasetDict."""
    if hasattr(data, "keys") and callable(data.keys) and not isinstance(data, pd.DataFrame):
        keys_map = {str(k).lower(): k for k in data.keys()}
        for ref_key, cur_key in SPLIT_KEY_CANDIDATES:
            if ref_key in keys_map and cur_key in keys_map:
                orig_ref = keys_map[ref_key]
                orig_cur = keys_map[cur_key]
                # Ensure this is not just a tabular column dict with columns named "train" and "test"
                val_ref = data[orig_ref]
                if isinstance(val_ref, (list, tuple, np.ndarray, pd.Series)) and (
                    not isinstance(val_ref, np.ndarray) or val_ref.ndim == 1
                ):
                    if len(val_ref) > 0 and not isinstance(val_ref[0], dict):
                        continue
                return data[orig_cur], data[orig_ref], str(orig_cur), str(orig_ref)
    return data, None, "dataset", None


def infer_column_role(
    series: pd.Series,
    col_name: str,
    is_target: bool = False,
    is_time: bool = False,
    is_group: bool = False,
) -> ColumnSchema:
    """Infer semantic role and metadata for a single DataFrame column."""
    n_total = len(series)
    missing_count = int(series.isna().sum())
    missing_rate = float(missing_count / n_total) if n_total > 0 else 0.0
    dtype_str = str(series.dtype)

    # Safely compute n_unique even if unhashable objects (lists/dicts) exist
    non_null = series.dropna()
    try:
        n_unique = int(non_null.nunique())
    except TypeError:
        sample = non_null.head(100)
        if any(isinstance(v, (list, dict, np.ndarray, set)) for v in sample):
            return ColumnSchema(
                name=col_name,
                role=ColumnRole.ARRAY,
                dtype=dtype_str,
                n_unique=len(non_null),
                missing_count=missing_count,
                missing_rate=missing_rate,
                is_target=is_target,
                is_time=is_time,
                is_group=is_group,
            )
        n_unique = int(non_null.astype(str).nunique())

    if n_unique <= 1 and len(non_null) > 0:
        role = ColumnRole.CONSTANT
    elif is_time or pd.api.types.is_datetime64_any_dtype(series):
        role = ColumnRole.DATETIME
    elif pd.api.types.is_bool_dtype(series):
        role = ColumnRole.BOOLEAN
    elif pd.api.types.is_numeric_dtype(series):
        unique_vals = set(non_null.head(1000).unique().tolist())
        if n_unique == 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
            role = ColumnRole.BOOLEAN
        elif (
            not is_target
            and not is_group
            and pd.api.types.is_integer_dtype(series)
            and n_unique >= 20
            and (n_unique / max(len(non_null), 1)) >= 0.98
            and (ID_NAME_RE.search(col_name) is not None or series.is_monotonic_increasing)
        ):
            role = ColumnRole.IDENTIFIER
        else:
            role = ColumnRole.NUMERIC
    else:
        # Object / string / category
        if isinstance(series.dtype, pd.CategoricalDtype):
            role = ColumnRole.CATEGORICAL
        elif _is_image_path_series(series):
            role = ColumnRole.IMAGE_PATH
        elif _is_datetime_string_series(series):
            role = ColumnRole.DATETIME
        else:
            sample_str = non_null.head(200).astype(str)
            lower_unique = set(sample_str.str.strip().str.lower().unique())
            if n_unique == 2 and lower_unique.issubset(BOOL_TOKENS):
                role = ColumnRole.BOOLEAN
            else:
                avg_len = float(sample_str.str.len().mean()) if not sample_str.empty else 0.0
                avg_words = float(sample_str.str.split().str.len().mean()) if not sample_str.empty else 0.0
                unique_ratio = n_unique / max(len(non_null), 1)
                if (
                    not is_target
                    and not is_group
                    and n_unique >= 20
                    and unique_ratio >= 0.98
                    and avg_words <= 1.2
                    and (ID_NAME_RE.search(col_name) is not None or avg_len <= 40)
                ):
                    role = ColumnRole.IDENTIFIER
                elif avg_len > 30 or avg_words >= 4.0:
                    role = ColumnRole.TEXT
                else:
                    role = ColumnRole.CATEGORICAL

    return ColumnSchema(
        name=col_name,
        role=role,
        dtype=dtype_str,
        n_unique=n_unique,
        missing_count=missing_count,
        missing_rate=missing_rate,
        is_target=is_target,
        is_time=is_time,
        is_group=is_group,
    )


def infer_schema(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Dict[str, ColumnSchema]:
    """Infer semantic schema for every column in a DataFrame."""
    schema: Dict[str, ColumnSchema] = {}
    for col in df.columns:
        col_str = str(col)
        schema[col_str] = infer_column_role(
            df[col],
            col_name=col_str,
            is_target=(col_str == target_col),
            is_time=(col_str == time_col),
            is_group=(col_str == group_col),
        )
    return schema


def infer_modality(
    df: pd.DataFrame,
    schema: Dict[str, ColumnSchema],
    explicit_hint: Optional[Modality] = None,
    time_col: Optional[str] = None,
) -> Modality:
    """Infer dataset modality from schema and metadata."""
    if explicit_hint is not None:
        return explicit_hint

    roles = [cs.role for cs in schema.values() if not cs.is_target and not cs.is_group]
    col_names_low = {c.lower() for c in df.columns}
    if ("lat" in col_names_low or "latitude" in col_names_low) and (
        "lon" in col_names_low or "lng" in col_names_low or "longitude" in col_names_low
    ):
        return Modality.GEOSPATIAL
    if isinstance(df.index, pd.DatetimeIndex) or time_col is not None or ColumnRole.DATETIME in roles:
        return Modality.TIMESERIES

    has_image = ColumnRole.IMAGE_PATH in roles
    has_text = ColumnRole.TEXT in roles
    has_tabular = any(r in (ColumnRole.NUMERIC, ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN) for r in roles)

    if has_image and has_tabular:
        return Modality.MULTIMODAL
    if has_image:
        return Modality.IMAGE
    if has_text and has_tabular:
        return Modality.MULTIMODAL
    if has_text:
        return Modality.TEXT
    return Modality.TABULAR


def _sample_dataframe(
    df: pd.DataFrame, max_rows: Optional[int], random_state: int, preserve_order: bool = False
) -> Tuple[pd.DataFrame, bool, int]:
    """Deterministically sample a large DataFrame while keeping index traceable."""
    original_len = len(df)
    if max_rows is None or original_len <= max_rows:
        return df, False, original_len

    if preserve_order:
        indices = np.linspace(0, original_len - 1, num=max_rows, dtype=int)
        sampled = df.iloc[indices].copy()
    else:
        sampled = df.sample(n=max_rows, random_state=random_state).sort_index()
    return sampled, True, original_len


def build_bundle(
    data: Any,
    reference: Any = None,
    target: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
    modality: str = "auto",
    config: Optional[SentinelConfig] = None,
) -> DatasetBundle:
    """Normalize any supported dataset (and optional reference split) into a DatasetBundle."""
    cfg = config or SentinelConfig()

    # Check if `data` itself is a split container like {"train": ..., "test": ...}
    extracted_ref_name: Optional[str] = None
    source_name = "dataset"
    if reference is None:
        data, auto_ref, cur_name, ref_name = _maybe_extract_splits(data)
        if auto_ref is not None:
            reference = auto_ref
            source_name = cur_name
            extracted_ref_name = ref_name

    df, mod_hint, detected_name, meta = _coerce_single_source(
        data, modality_hint=modality, max_rows=cfg.max_sample_rows
    )
    df.columns = [str(c) for c in df.columns]
    if source_name == "dataset":
        source_name = detected_name

    # Auto-detect label column for image directories if target not specified
    if target is None and mod_hint == Modality.IMAGE and "label" in df.columns:
        target = "label"

    if target is not None and target not in df.columns:
        raise ValueError(f"Specified target column '{target}' not found in dataset columns: {list(df.columns)}")
    if time_col is not None and time_col not in df.columns:
        raise ValueError(f"Specified time_col '{time_col}' not found in dataset columns: {list(df.columns)}")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"Specified group_col '{group_col}' not found in dataset columns: {list(df.columns)}")

    explicit_mod: Optional[Modality] = None
    if modality != "auto":
        explicit_mod = Modality(modality.lower())
    elif mod_hint is not None:
        explicit_mod = mod_hint

    preserve_order = (time_col is not None) or (explicit_mod == Modality.TIMESERIES)
    df, was_sampled, orig_rows = _sample_dataframe(
        df, cfg.max_sample_rows, cfg.random_state, preserve_order=preserve_order
    )
    meta["sampled"] = was_sampled
    meta["original_n_rows"] = orig_rows

    schema = infer_schema(df, target_col=target, time_col=time_col, group_col=group_col)
    final_modality = infer_modality(df, schema, explicit_hint=explicit_mod, time_col=time_col)

    ref_df: Optional[pd.DataFrame] = None
    ref_schema: Optional[Dict[str, ColumnSchema]] = None
    ref_name_final: Optional[str] = extracted_ref_name
    if reference is not None:
        ref_df_raw, _, ref_detected_name, ref_meta = _coerce_single_source(
            reference, modality_hint=modality, max_rows=cfg.max_sample_rows
        )
        ref_df_raw.columns = [str(c) for c in ref_df_raw.columns]
        ref_df, ref_sampled, ref_orig_rows = _sample_dataframe(
            ref_df_raw, cfg.max_sample_rows, cfg.random_state, preserve_order=preserve_order
        )
        meta["reference_sampled"] = ref_sampled
        meta["reference_original_n_rows"] = ref_orig_rows
        ref_schema = infer_schema(ref_df, target_col=target, time_col=time_col, group_col=group_col)
        if ref_name_final is None:
            ref_name_final = ref_detected_name

    return DatasetBundle(
        df=df,
        modality=final_modality,
        schema=schema,
        reference_df=ref_df,
        reference_schema=ref_schema,
        target_col=target,
        time_col=time_col,
        group_col=group_col,
        source_name=source_name,
        reference_name=ref_name_final,
        metadata=meta,
    )
