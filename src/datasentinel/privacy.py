"""Privacy & security analyzer: PII detection, secret scanning, and configurable anonymization."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from .analyzers.base import BaseAnalyzer, compute_category_score
from .types import AnalyzerResult, ColumnRole, DatasetBundle, Issue, Severity

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_RE = re.compile(r"(?<!\.)\b(?:\d[ -]?){13,19}\b(?!\.)")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")
SECRET_RE = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}|-----BEGIN (?:RSA |EC |)PRIVATE KEY-----)"
)
SENSITIVE_COL_RE = re.compile(
    r"(?:^|_)(?:ssn|social_security|passport|password|passwd|secret|api_key|token|credit_card|card_number|cvv|email|phone|mobile|dob|birth_date|address|ip_address)(?:$|_)",
    re.IGNORECASE,
)
GENERATED_HASH_COLS = {"md5_hash", "dhash", "seq_md5", "sample_index"}
HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class PrivacyAnalyzer(BaseAnalyzer):
    """Detects PII, exposed credentials/secrets, and unmasked sensitive identifiers."""

    category = "privacy"

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        df = bundle.df
        if df.empty:
            return AnalyzerResult(category=self.category, score=100.0, skipped=True, skip_reason="Dataset is empty.")

        pcfg = self.config.privacy
        issues: List[Issue] = []
        sample_df = df.head(pcfg.sample_rows)

        sensitive_named_cols = [c for c in df.columns if SENSITIVE_COL_RE.search(c)]
        if sensitive_named_cols:
            issues.append(
                Issue(
                    category=self.category,
                    code="SENSITIVE_COLUMN_NAMES",
                    severity=Severity.MEDIUM,
                    title="Columns with sensitive/PII naming detected",
                    description=f"{len(sensitive_named_cols)} column name(s) indicate potentially sensitive attributes.",
                    affected_columns=sensitive_named_cols,
                    recommendation="Verify whether sensitive columns should be hashed, masked, or excluded before sharing/training.",
                )
            )

        pii_hits: Dict[str, Dict[str, int]] = {}
        secret_hits: Dict[str, int] = {}

        for col, cs in bundle.schema.items():
            if col in GENERATED_HASH_COLS or cs.role in (ColumnRole.ARRAY, ColumnRole.BOOLEAN):
                continue
            if pd.api.types.is_float_dtype(sample_df[col]):
                continue
            s = sample_df[col].dropna().astype(str)
            s = s[~s.str.match(HEX_HASH_RE)]
            if s.empty:
                continue

            col_pii: Dict[str, int] = {}
            if pcfg.detect_emails:
                cnt = int(s.str.contains(EMAIL_RE, regex=True).sum())
                if cnt > 0:
                    col_pii["email"] = cnt
            if pcfg.detect_ssn:
                cnt = int(s.str.contains(SSN_RE, regex=True).sum())
                if cnt > 0:
                    col_pii["ssn"] = cnt
            if pcfg.detect_phones:
                cnt = int(s.str.contains(PHONE_RE, regex=True).sum())
                if cnt > 0:
                    col_pii["phone"] = cnt
            if pcfg.detect_ipv4:
                cnt = int(s.str.contains(IPV4_RE, regex=True).sum())
                if cnt > 0:
                    col_pii["ipv4"] = cnt
            if pcfg.detect_credit_cards:
                cc_cnt = 0
                for val in s:
                    for m in CC_RE.findall(val):
                        digits = re.sub(r"\D", "", m)
                        if _luhn_valid(digits):
                            cc_cnt += 1
                            break
                if cc_cnt > 0:
                    col_pii["credit_card"] = cc_cnt
            if pcfg.detect_secrets:
                sec_cnt = int(s.str.contains(SECRET_RE, regex=True).sum())
                if sec_cnt > 0:
                    secret_hits[col] = sec_cnt

            if col_pii:
                pii_hits[col] = col_pii

        if pii_hits:
            has_high_risk_pii = any(
                k in hits for hits in pii_hits.values() for k in ("ssn", "credit_card")
            )
            issues.append(
                Issue(
                    category=self.category,
                    code="PII_EXPOSURE_DETECTED",
                    severity=Severity.CRITICAL if has_high_risk_pii else Severity.HIGH,
                    title="Personally Identifiable Information (PII) detected in values",
                    description=f"Detected PII patterns across {len(pii_hits)} column(s): {list(pii_hits.keys())}.",
                    affected_columns=list(pii_hits.keys()),
                    metrics=pii_hits,
                    recommendation="Mask, tokenize, or SHA-256 hash PII fields using anonymize_dataframe() before modeling or export.",
                )
            )

        if secret_hits:
            issues.append(
                Issue(
                    category=self.category,
                    code="EXPOSED_SECRETS_OR_TOKENS",
                    severity=Severity.CRITICAL,
                    title="Potential API keys, JWT tokens, or private keys detected",
                    description=f"Detected credential/secret patterns in {len(secret_hits)} column(s).",
                    affected_columns=list(secret_hits.keys()),
                    metrics=secret_hits,
                    recommendation="Purge exposed credentials from the dataset immediately and rotate affected keys.",
                )
            )

        score = compute_category_score(issues)
        return AnalyzerResult(
            category=self.category,
            score=score,
            issues=issues,
            summary_metrics={
                "sensitive_named_cols": len(sensitive_named_cols),
                "pii_columns": len(pii_hits),
                "secret_columns": len(secret_hits),
            },
        )


def anonymize_dataframe(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    strategy: str = "hash",
    salt: str = "",
) -> pd.DataFrame:
    """Return a copy of `df` with specified (or auto-detected sensitive) columns anonymized.

    Strategies: ``'hash'`` (salted SHA-256 prefix), ``'mask'`` (partial redaction), ``'redact'`` (constant token).
    """
    out = df.copy(deep=True)
    target_cols = columns or [c for c in out.columns if SENSITIVE_COL_RE.search(str(c))]
    for col in target_cols:
        if col not in out.columns:
            continue
        if strategy == "redact":
            out[col] = out[col].where(out[col].isna(), "[REDACTED]")
        elif strategy == "mask":
            def _mask(val: Any) -> Any:
                if pd.isna(val):
                    return val
                s = str(val)
                if len(s) <= 4:
                    return "*" * len(s)
                return s[:2] + "*" * (len(s) - 4) + s[-2:]

            out[col] = out[col].apply(_mask)
        else:
            def _hash(val: Any) -> Any:
                if pd.isna(val):
                    return val
                return hashlib.sha256((salt + str(val)).encode("utf-8")).hexdigest()[:16]

            out[col] = out[col].apply(_hash)
    return out
