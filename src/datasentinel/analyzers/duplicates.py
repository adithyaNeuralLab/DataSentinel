"""Duplicate records analyzer: exact rows, conflicting-label duplicates, numeric/text/image near-duplicates."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ..types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Modality, Severity
from .base import BaseAnalyzer, compute_category_score


def _hashable_frame(df: pd.DataFrame, cols: List[str], array_cols: set[str]) -> pd.DataFrame:
    """Convert any array/unhashable columns to strings so pandas duplicated/groupby works safely."""
    out = df[cols].copy()
    for col in cols:
        if col in array_cols:
            out[col] = out[col].apply(lambda v: repr(v) if v is not None else "__NA__")
    return out


def _hamming_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two equal-length hex hash strings."""
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except Exception:
        return 999


class DuplicateAnalyzer(BaseAnalyzer):
    """Detects exact duplicates, conflicting-label duplicates, and modality-aware near-duplicates."""

    category = "duplicates"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty or len(df) < 2:
            return AnalyzerResult(
                category=self.category,
                score=100.0,
                skipped=True,
                skip_reason="At least 2 rows are required for duplicate detection.",
            )

        dcfg = self.config.duplicates
        issues: List[Issue] = []
        n_rows = len(df)
        array_cols = set(bundle.columns_by_role(ColumnRole.ARRAY, include_target=True))
        id_cols = set(bundle.columns_by_role(ColumnRole.IDENTIFIER))

        # 1. Exact full-row duplicates
        full_df = _hashable_frame(df, list(df.columns), array_cols)
        exact_mask = full_df.duplicated(keep="first")
        n_exact = int(exact_mask.sum())
        exact_rate = n_exact / n_rows

        if n_exact > 0:
            sev = (
                Severity.HIGH
                if exact_rate >= dcfg.duplicate_rate_high
                else (Severity.MEDIUM if exact_rate >= dcfg.duplicate_rate_warn else Severity.LOW)
            )
            issues.append(
                Issue(
                    category=self.category,
                    code="EXACT_DUPLICATES",
                    severity=sev,
                    title="Exact duplicate rows detected",
                    description=f"Found {n_exact} ({exact_rate:.2%}) exact duplicate row(s).",
                    affected_indices=df.index[exact_mask].tolist()[:100],
                    metrics={"duplicate_count": n_exact, "duplicate_rate": round(exact_rate, 4)},
                    recommendation="Deduplicate identical rows before splitting into train/validation/test sets.",
                )
            )

        # 2. Feature-only duplicates (ignoring identifier columns) & conflicting target labels
        feature_cols = [
            c
            for c in df.columns
            if c not in id_cols and c != bundle.target_col and c != bundle.time_col
        ]
        n_feature_dups = 0
        n_conflicting = 0
        if feature_cols:
            feat_df = _hashable_frame(df, feature_cols, array_cols)
            feat_dup_mask = feat_df.duplicated(keep="first")
            n_feature_dups = int(feat_dup_mask.sum())
            if n_feature_dups > n_exact:
                extra_feat_dups = n_feature_dups - n_exact
                extra_rate = extra_feat_dups / n_rows
                if extra_rate >= dcfg.duplicate_rate_warn:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="FEATURE_DUPLICATES_DIFF_ID",
                            severity=Severity.MEDIUM,
                            title="Duplicate feature vectors across distinct IDs/timestamps",
                            description=(
                                f"{extra_feat_dups} additional row(s) share identical features "
                                f"despite differing IDs, timestamps, or targets."
                            ),
                            affected_columns=feature_cols[:10],
                            metrics={"extra_feature_duplicates": extra_feat_dups},
                            recommendation="Check whether repeated records represent repeated measurements or ingestion duplicates.",
                        )
                    )

            if bundle.target_col and bundle.target_col in df.columns and n_feature_dups > 0:
                # Group by feature hash and check target uniqueness
                row_hashes = pd.util.hash_pandas_object(feat_df, index=False)
                tmp = pd.DataFrame({"_h": row_hashes.values, "_y": df[bundle.target_col].values})
                grp = tmp.groupby("_h")["_y"].nunique(dropna=False)
                conflicting_hashes = grp[grp > 1].index
                if len(conflicting_hashes) > 0:
                    conflict_mask = tmp["_h"].isin(conflicting_hashes).to_numpy()
                    n_conflicting = int(conflict_mask.sum())
                    issues.append(
                        Issue(
                            category=self.category,
                            code="CONFLICTING_LABEL_DUPLICATES",
                            severity=Severity.HIGH,
                            title="Identical features with conflicting target labels",
                            description=(
                                f"{len(conflicting_hashes)} unique feature pattern(s) ({n_conflicting} rows) "
                                f"have contradictory '{bundle.target_col}' labels."
                            ),
                            affected_columns=[bundle.target_col],
                            affected_indices=df.index[conflict_mask].tolist()[:100],
                            metrics={"conflicting_groups": int(len(conflicting_hashes)), "affected_rows": n_conflicting},
                            recommendation="Audit label noise/ambiguity or include missing distinguishing features.",
                        )
                    )

        # 3. Modality-specific near-duplicates
        n_near_text = 0
        text_cols = bundle.columns_by_role(ColumnRole.TEXT)
        if text_cols:
            tcol = text_cols[0]
            texts = df[tcol].dropna().astype(str)
            # Exclude exact duplicates already counted
            unique_texts = texts.drop_duplicates()
            if 2 <= len(unique_texts) <= dcfg.max_near_dup_rows:
                try:
                    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=15000)
                    mat = vec.fit_transform(unique_texts.tolist())
                    sim = (mat @ mat.T).toarray()
                    np.fill_diagonal(sim, 0.0)
                    upper = np.triu(sim >= dcfg.near_dup_text_similarity, k=1)
                    n_pairs = int(upper.sum())
                    if n_pairs > 0:
                        n_near_text = n_pairs
                        issues.append(
                            Issue(
                                category=self.category,
                                code="TEXT_NEAR_DUPLICATES",
                                severity=Severity.MEDIUM,
                                title=f"Near-duplicate text pairs detected in '{tcol}'",
                                description=(
                                    f"Detected {n_pairs} near-duplicate text pair(s) with "
                                    f"TF-IDF cosine similarity >= {dcfg.near_dup_text_similarity:.2f}."
                                ),
                                affected_columns=[tcol],
                                metrics={"near_duplicate_pairs": n_pairs},
                                recommendation="Use MinHash/SimHash deduplication to avoid memorization in NLP training.",
                            )
                        )
                except ValueError:
                    pass

        # 4. Image binary & perceptual near-duplicates
        n_near_img = 0
        if bundle.modality == Modality.IMAGE or "dhash" in df.columns:
            if "md5_hash" in df.columns:
                md5_valid = df["md5_hash"].dropna()
                n_md5_dups = int(md5_valid.duplicated().sum())
                if n_md5_dups > 0:
                    issues.append(
                        Issue(
                            category=self.category,
                            code="IMAGE_EXACT_DUPLICATES",
                            severity=Severity.HIGH if (n_md5_dups / n_rows) >= dcfg.duplicate_rate_high else Severity.MEDIUM,
                            title="Identical image files (MD5 collision) detected",
                            description=f"{n_md5_dups} image file(s) have identical byte contents.",
                            affected_columns=["md5_hash"],
                            metrics={"duplicate_count": n_md5_dups},
                            recommendation="Remove duplicate image files across/within splits to prevent overfitting.",
                        )
                    )
            if "dhash" in df.columns:
                dhashes = df["dhash"].dropna().drop_duplicates().head(dcfg.max_near_dup_rows).tolist()
                if 2 <= len(dhashes) <= 2500:
                    pairs = 0
                    for i in range(len(dhashes)):
                        h1 = str(dhashes[i])
                        for j in range(i + 1, len(dhashes)):
                            if _hamming_hex(h1, str(dhashes[j])) <= dcfg.near_dup_image_hamming:
                                pairs += 1
                    if pairs > 0:
                        n_near_img = pairs
                        issues.append(
                            Issue(
                                category=self.category,
                                code="IMAGE_PERCEPTUAL_NEAR_DUPLICATES",
                                severity=Severity.MEDIUM,
                                title="Perceptually near-duplicate images detected",
                                description=(
                                    f"Found {pairs} image pair(s) with perceptual dHash Hamming distance "
                                    f"<= {dcfg.near_dup_image_hamming} (resized/recompressed duplicates)."
                                ),
                                affected_columns=["dhash"],
                                metrics={"near_duplicate_pairs": pairs},
                                recommendation="Deduplicate visually similar images using perceptual hashing before splitting.",
                            )
                        )

        # 5. Numeric near-duplicates (only when no text/image near-dup check already ran & >= 2 numeric features)
        n_near_num = 0
        num_cols = [c for c in bundle.columns_by_role(ColumnRole.NUMERIC) if c != bundle.time_col]
        if len(num_cols) >= 2 and n_rows >= 10 and not text_cols and bundle.modality != Modality.IMAGE:
            sub = df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if 10 <= len(sub) <= dcfg.max_near_dup_rows:
                # Exclude exact numeric duplicates first
                sub_unique = sub.drop_duplicates()
                if len(sub_unique) >= 10:
                    variances = sub_unique.var()
                    active = variances[variances > 1e-12].index.tolist()
                    if len(active) >= 2:
                        X_s = StandardScaler().fit_transform(sub_unique[active].to_numpy(dtype=np.float64))
                        nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=1).fit(X_s)
                        dists, _ = nn.kneighbors(X_s)
                        close_count = int((dists[:, 1] <= dcfg.near_dup_numeric_eps).sum()) // 2
                        if close_count > 0 and (close_count / len(sub_unique)) >= dcfg.duplicate_rate_warn:
                            n_near_num = close_count
                            issues.append(
                                Issue(
                                    category=self.category,
                                    code="NUMERIC_NEAR_DUPLICATES",
                                    severity=Severity.LOW,
                                    title="Near-duplicate numeric records detected",
                                    description=(
                                        f"Found ~{close_count} pair(s) of distinct records within standardized "
                                        f"Euclidean distance <= {dcfg.near_dup_numeric_eps}."
                                    ),
                                    affected_columns=active,
                                    metrics={"near_duplicate_pairs": close_count},
                                    recommendation="Inspect near-identical rows for floating-point jitter duplicates.",
                                )
                            )

        score = compute_category_score(issues)
        summary: Dict[str, Any] = {
            "exact_duplicates": n_exact,
            "exact_duplicate_rate": round(exact_rate, 4),
            "feature_duplicates": n_feature_dups,
            "conflicting_label_rows": n_conflicting,
            "near_duplicate_pairs": n_near_text + n_near_img + n_near_num,
        }
        return AnalyzerResult(category=self.category, score=score, issues=issues, summary_metrics=summary)
