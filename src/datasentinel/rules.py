"""Declarative data validation rules engine for user-defined constraints and business rules."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from .analyzers.base import BaseAnalyzer, compute_category_score
from .ingest import build_bundle
from .types import AnalyzerResult, DatasetBundle, Issue, Severity


@dataclass
class RuleCheckOutcome:
    """Result of evaluating a single ValidationRule."""

    rule_name: str
    passed: bool
    failed_count: int = 0
    failing_indices: List[int] = field(default_factory=list)
    message: str = ""
    severity: Severity = Severity.HIGH

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "passed": self.passed,
            "failed_count": self.failed_count,
            "failing_indices_sample": self.failing_indices[:25],
            "message": self.message,
            "severity": self.severity.value,
        }


@dataclass
class ValidationRule:
    """A single declarative constraint evaluated against a DataFrame."""

    name: str
    description: str
    check_fn: Callable[[pd.DataFrame], RuleCheckOutcome]
    columns: List[str] = field(default_factory=list)
    severity: Severity = Severity.HIGH


@dataclass
class RuleValidationResult:
    """Aggregated result of running a RuleSuite."""

    passed: bool
    total_rules: int
    passed_rules: int
    failed_rules: int
    outcomes: List[RuleCheckOutcome]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "total_rules": self.total_rules,
            "passed_rules": self.passed_rules,
            "failed_rules": self.failed_rules,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


class RuleSuite(BaseAnalyzer):
    """Composable collection of custom data validation rules."""

    category = "rules"

    def __init__(self, rules: Optional[Sequence[ValidationRule]] = None) -> None:
        super().__init__()
        self.rules: List[ValidationRule] = list(rules or [])

    def add_rule(self, rule: ValidationRule) -> "RuleSuite":
        self.rules.append(rule)
        return self

    def required_columns(self, columns: Sequence[str], severity: Severity = Severity.CRITICAL) -> "RuleSuite":
        req = list(columns)

        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            missing = [c for c in req if c not in df.columns]
            return RuleCheckOutcome(
                rule_name="required_columns",
                passed=len(missing) == 0,
                failed_count=len(missing),
                message=f"Missing required columns: {missing}" if missing else "All required columns present.",
                severity=severity,
            )

        return self.add_rule(ValidationRule("required_columns", f"Require columns {req}", _check, req, severity))

    def not_null(self, column: str, severity: Severity = Severity.HIGH) -> "RuleSuite":
        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"not_null:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            mask = df[column].isna()
            cnt = int(mask.sum())
            return RuleCheckOutcome(
                rule_name=f"not_null:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=df.index[mask].tolist()[:100],
                message=f"{cnt} null value(s) in '{column}'." if cnt else "No nulls.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(f"not_null:{column}", f"{column} must not be null", _check, [column], severity))

    def numeric_range(
        self,
        column: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        severity: Severity = Severity.HIGH,
    ) -> "RuleSuite":
        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"numeric_range:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            vals = pd.to_numeric(df[column], errors="coerce")
            bad = vals.isna() & df[column].notna()
            if min_val is not None:
                bad = bad | (vals < min_val)
            if max_val is not None:
                bad = bad | (vals > max_val)
            cnt = int(bad.sum())
            return RuleCheckOutcome(
                rule_name=f"numeric_range:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=df.index[bad].tolist()[:100],
                message=f"{cnt} value(s) outside [{min_val}, {max_val}] in '{column}'." if cnt else "Within range.",
                severity=severity,
            )

        return self.add_rule(
            ValidationRule(f"numeric_range:{column}", f"{column} in [{min_val}, {max_val}]", _check, [column], severity)
        )

    def unique(self, column: str, severity: Severity = Severity.HIGH) -> "RuleSuite":
        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"unique:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            dup_mask = df[column].duplicated(keep=False) & df[column].notna()
            cnt = int(dup_mask.sum())
            return RuleCheckOutcome(
                rule_name=f"unique:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=df.index[dup_mask].tolist()[:100],
                message=f"{cnt} non-unique row(s) in '{column}'." if cnt else "All values unique.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(f"unique:{column}", f"{column} must be unique", _check, [column], severity))

    def regex_match(self, column: str, pattern: str, severity: Severity = Severity.MEDIUM) -> "RuleSuite":
        compiled = re.compile(pattern)

        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"regex:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            non_null = df[column].dropna().astype(str)
            mismatch = ~non_null.str.match(compiled)
            cnt = int(mismatch.sum())
            return RuleCheckOutcome(
                rule_name=f"regex:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=non_null.index[mismatch].tolist()[:100],
                message=f"{cnt} value(s) in '{column}' do not match /{pattern}/." if cnt else "Regex matched.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(f"regex:{column}", f"{column} matches /{pattern}/", _check, [column], severity))

    def allowed_values(self, column: str, allowed: Iterable[Any], severity: Severity = Severity.HIGH) -> "RuleSuite":
        allowed_set = set(allowed)

        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"allowed:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            non_null = df[column].dropna()
            bad = ~non_null.isin(allowed_set)
            cnt = int(bad.sum())
            return RuleCheckOutcome(
                rule_name=f"allowed:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=non_null.index[bad].tolist()[:100],
                message=f"{cnt} unexpected value(s) in '{column}'." if cnt else "All values allowed.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(f"allowed:{column}", f"{column} in {sorted(map(str, allowed_set))}", _check, [column], severity))

    def date_range(
        self,
        column: str,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        severity: Severity = Severity.MEDIUM,
    ) -> "RuleSuite":
        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            if column not in df.columns:
                return RuleCheckOutcome(f"date_range:{column}", False, len(df), [], f"Column '{column}' missing.", severity)
            dt = pd.to_datetime(df[column], errors="coerce")
            bad = dt.isna() & df[column].notna()
            if min_date is not None:
                bad = bad | (dt < pd.to_datetime(min_date))
            if max_date is not None:
                bad = bad | (dt > pd.to_datetime(max_date))
            cnt = int(bad.sum())
            return RuleCheckOutcome(
                rule_name=f"date_range:{column}",
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=df.index[bad].tolist()[:100],
                message=f"{cnt} date(s) outside [{min_date}, {max_date}] in '{column}'." if cnt else "Dates valid.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(f"date_range:{column}", f"{column} between {min_date} and {max_date}", _check, [column], severity))

    def custom(
        self,
        name: str,
        predicate: Callable[[pd.DataFrame], pd.Series],
        description: str = "",
        columns: Optional[List[str]] = None,
        severity: Severity = Severity.MEDIUM,
    ) -> "RuleSuite":
        """Register a custom row-level boolean predicate (True = valid row)."""

        def _check(df: pd.DataFrame) -> RuleCheckOutcome:
            valid_mask = pd.Series(predicate(df), index=df.index).fillna(False).astype(bool)
            bad = ~valid_mask
            cnt = int(bad.sum())
            return RuleCheckOutcome(
                rule_name=name,
                passed=cnt == 0,
                failed_count=cnt,
                failing_indices=df.index[bad].tolist()[:100],
                message=f"{cnt} row(s) violated rule '{name}'." if cnt else f"Rule '{name}' passed.",
                severity=severity,
            )

        return self.add_rule(ValidationRule(name, description or name, _check, columns or [], severity))

    def validate(self, data: Any) -> RuleValidationResult:
        df = data.df if isinstance(data, DatasetBundle) else build_bundle(data).df
        outcomes = [rule.check_fn(df) for rule in self.rules]
        passed_count = sum(1 for o in outcomes if o.passed)
        return RuleValidationResult(
            passed=(passed_count == len(outcomes)),
            total_rules=len(outcomes),
            passed_rules=passed_count,
            failed_rules=len(outcomes) - passed_count,
            outcomes=outcomes,
        )

    def analyze(self, bundle: DatasetBundle) -> AnalyzerResult:
        if not self.rules:
            return AnalyzerResult(category=self.category, score=100.0, skipped=True, skip_reason="No validation rules defined.")
        res = self.validate(bundle)
        issues: List[Issue] = []
        for rule, outcome in zip(self.rules, res.outcomes):
            if not outcome.passed:
                issues.append(
                    Issue(
                        category=self.category,
                        code=f"RULE_VIOLATION:{rule.name}",
                        severity=outcome.severity,
                        title=f"Validation rule failed: {rule.name}",
                        description=outcome.message,
                        affected_columns=rule.columns,
                        affected_indices=outcome.failing_indices,
                        metrics={"failed_count": outcome.failed_count},
                        recommendation=f"Fix rows violating constraint '{rule.description}'.",
                    )
                )
        return AnalyzerResult(
            category=self.category,
            score=compute_category_score(issues),
            issues=issues,
            summary_metrics=res.to_dict(),
        )
