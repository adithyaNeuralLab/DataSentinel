"""Continuous production monitoring, concept drift alerts, Slack/Email notifiers, and scheduled checks."""

from __future__ import annotations

import smtplib
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Callable, Dict, List, Optional

import requests

from .config import SentinelConfig
from .report import ReliabilityReport
from .sentinel import DataSentinel
from .types import Severity


@dataclass
class Alert:
    """Alert emitted when monitored data quality or drift breaches thresholds."""

    severity: Severity
    code: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
            "timestamp": self.timestamp,
            "metrics": self.metrics,
        }


@dataclass
class MonitorCheckResult:
    """Snapshot produced for a monitored batch."""

    batch_id: str
    timestamp: str
    overall_score: float
    shift_score: float
    quality_score: float
    alerts: List[Alert] = field(default_factory=list)
    report: Optional[ReliabilityReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "timestamp": self.timestamp,
            "overall_score": self.overall_score,
            "shift_score": self.shift_score,
            "quality_score": self.quality_score,
            "alerts": [a.to_dict() for a in self.alerts],
        }


class SlackNotifier:
    """Sends formatted reliability alerts to a Slack Incoming Webhook."""

    def __init__(self, webhook_url: str, timeout: float = 10.0) -> None:
        self.webhook_url = webhook_url
        self.timeout = timeout

    def build_payload(self, result: MonitorCheckResult) -> Dict[str, Any]:
        alert_lines = "\n".join(
            f"- *[{a.severity.value.upper()}]* `{a.code}`: {a.message}" for a in result.alerts
        )
        return {
            "text": (
                f":rotating_light: *DataSentinel Monitor Alert* (batch `{result.batch_id}`)\n"
                f"Overall Score: *{result.overall_score:.1f}/100* | Shift Score: *{result.shift_score:.1f}*\n"
                f"{alert_lines}"
            )
        }

    def send(self, result: MonitorCheckResult) -> bool:
        if not result.alerts:
            return False
        resp = requests.post(self.webhook_url, json=self.build_payload(result), timeout=self.timeout)
        resp.raise_for_status()
        return True


class EmailNotifier:
    """Sends reliability alerts via SMTP."""

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        sender: str,
        recipients: List[str],
        username: Optional[str] = None,
        password: Optional[str] = None,
        use_tls: bool = True,
    ) -> None:
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.sender = sender
        self.recipients = recipients
        self.username = username
        self.password = password
        self.use_tls = use_tls

    def build_message(self, result: MonitorCheckResult) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = f"[DataSentinel Alert] Batch {result.batch_id} score={result.overall_score:.1f}"
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        body = [
            f"Batch ID: {result.batch_id}",
            f"Timestamp: {result.timestamp}",
            f"Overall Score: {result.overall_score:.1f}/100",
            "",
            "Alerts:",
        ]
        for a in result.alerts:
            body.append(f"  - [{a.severity.value.upper()}] {a.code}: {a.message}")
        msg.set_content("\n".join(body))
        return msg

    def send(self, result: MonitorCheckResult) -> bool:
        if not result.alerts:
            return False
        msg = self.build_message(result)
        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
            if self.use_tls:
                server.starttls()
            if self.username and self.password:
                server.login(self.username, self.password)
            server.send_message(msg)
        return True


class ModelMonitor:
    """Continuously monitors production batches against a reference baseline."""

    def __init__(
        self,
        reference_data: Any,
        target: Optional[str] = None,
        time_col: Optional[str] = None,
        group_col: Optional[str] = None,
        min_overall_score: float = 75.0,
        min_shift_score: float = 70.0,
        config: Optional[SentinelConfig] = None,
        notifiers: Optional[List[Any]] = None,
    ) -> None:
        self.reference_data = reference_data
        self.target = target
        self.time_col = time_col
        self.group_col = group_col
        self.min_overall_score = min_overall_score
        self.min_shift_score = min_shift_score
        self.sentinel = DataSentinel(config=config)
        self.notifiers = list(notifiers or [])
        self.history: List[MonitorCheckResult] = []

    def monitor_batch(self, batch_data: Any, batch_id: Optional[str] = None) -> MonitorCheckResult:
        bid = batch_id or f"batch_{len(self.history) + 1:04d}"
        report = self.sentinel.analyze(
            data=batch_data,
            reference=self.reference_data,
            target=self.target,
            time_col=self.time_col,
            group_col=self.group_col,
        )
        shift_score = report.results["shift"].score if "shift" in report.results else 100.0
        quality_score = report.results["quality"].score if "quality" in report.results else 100.0
        alerts: List[Alert] = []

        if report.overall_score < self.min_overall_score:
            alerts.append(
                Alert(
                    severity=Severity.HIGH,
                    code="OVERALL_RELIABILITY_DROP",
                    message=f"Overall reliability {report.overall_score:.1f} dropped below {self.min_overall_score:.1f}.",
                    metrics={"overall_score": report.overall_score},
                )
            )
        if shift_score < self.min_shift_score:
            alerts.append(
                Alert(
                    severity=Severity.HIGH,
                    code="CONCEPT_OR_COVARIATE_DRIFT",
                    message=f"Distribution shift score {shift_score:.1f} dropped below {self.min_shift_score:.1f}.",
                    metrics={"shift_score": shift_score},
                )
            )
        for iss in report.issues:
            if iss.severity == Severity.CRITICAL or iss.code in ("SCHEMA_COLUMN_MISMATCH", "TARGET_PRIOR_SHIFT", "TARGET_DISTRIBUTION_SHIFT"):
                alerts.append(
                    Alert(
                        severity=iss.severity,
                        code=iss.code,
                        message=iss.description,
                        metrics=iss.metrics,
                    )
                )

        res = MonitorCheckResult(
            batch_id=bid,
            timestamp=datetime.now(timezone.utc).isoformat(),
            overall_score=report.overall_score,
            shift_score=shift_score,
            quality_score=quality_score,
            alerts=alerts,
            report=report,
        )
        self.history.append(res)

        if alerts:
            for notifier in self.notifiers:
                try:
                    notifier.send(res)
                except Exception:
                    pass

        return res


class ScheduledMonitor:
    """Runs periodic monitoring checks on a data-loader callback."""

    def __init__(
        self,
        monitor: ModelMonitor,
        data_loader_fn: Callable[[], Any],
        interval_seconds: float = 3600.0,
    ) -> None:
        self.monitor = monitor
        self.data_loader_fn = data_loader_fn
        self.interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def run_once(self) -> MonitorCheckResult:
        batch = self.data_loader_fn()
        return self.monitor.monitor_batch(batch)

    def start(self, max_runs: Optional[int] = None) -> None:
        self._stop_event.clear()

        def _loop() -> None:
            runs = 0
            while not self._stop_event.is_set():
                self.run_once()
                runs += 1
                if max_runs is not None and runs >= max_runs:
                    break
                self._stop_event.wait(self.interval_seconds)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
