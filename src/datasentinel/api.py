"""REST API server for external applications and CI/CD pipelines (FastAPI or built-in HTTP fallback)."""

from __future__ import annotations

import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from .benchmark import DataSentinelBenchmark
from .sentinel import analyze


class ReportStore:
    """In-memory store of generated reports accessible via REST endpoints."""

    def __init__(self) -> None:
        self._reports: Dict[str, Any] = {}

    def put(self, report: Any) -> str:
        rid = uuid.uuid4().hex[:12]
        self._reports[rid] = report
        return rid

    def get(self, rid: str) -> Optional[Any]:
        return self._reports.get(rid)


def handle_analyze_payload(payload: Dict[str, Any], store: ReportStore) -> Tuple[int, Dict[str, Any]]:
    """Process an /analyze JSON request payload."""
    data = payload.get("data")
    if data is None:
        return 400, {"error": "Missing required 'data' field."}
    report = analyze(
        data=data,
        reference=payload.get("reference"),
        target=payload.get("target"),
        time_col=payload.get("time_col"),
        group_col=payload.get("group_col"),
        modality=payload.get("modality", "auto"),
        checks=payload.get("checks"),
    )
    rid = store.put(report)
    res = report.to_dict()
    res["report_id"] = rid
    return 200, res


def handle_benchmark_payload(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Process a /benchmark JSON request payload."""
    datasets = payload.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        return 400, {"error": "Missing non-empty 'datasets' mapping."}
    bench = DataSentinelBenchmark().evaluate(datasets, targets=payload.get("targets"))
    return 200, bench.to_dict()


def create_rest_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a zero-dependency REST HTTP server exposing /health, /analyze, /benchmark, /reports/{id}."""
    store = ReportStore()

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "service": "datasentinel"})
                return
            if self.path.startswith("/reports/"):
                parts = self.path.strip("/").split("/")
                rid = parts[1] if len(parts) >= 2 else ""
                rep = store.get(rid)
                if rep is None:
                    self._send_json(404, {"error": f"Report '{rid}' not found."})
                    return
                if len(parts) >= 3 and parts[2] == "html":
                    raw = rep.to_html().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(200, rep.to_dict())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body."})
                return

            if self.path == "/analyze":
                code, resp = handle_analyze_payload(payload, store)
                self._send_json(code, resp)
            elif self.path == "/validate":
                code, resp = handle_analyze_payload(payload, store)
                threshold = float(payload.get("threshold", 75.0))
                if code == 200:
                    resp["passed"] = resp["overall_score"] >= threshold and resp["issue_counts"].get("critical", 0) == 0
                self._send_json(code, resp)
            elif self.path == "/benchmark":
                code, resp = handle_benchmark_payload(payload)
                self._send_json(code, resp)
            else:
                self._send_json(404, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), _Handler)


def create_fastapi_app() -> Any:
    """Create a FastAPI application when `fastapi` is installed."""
    from fastapi import FastAPI, HTTPException  # type: ignore
    from fastapi.responses import HTMLResponse  # type: ignore

    app = FastAPI(title="DataSentinel Reliability API", version="0.2.0")
    store = ReportStore()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "service": "datasentinel"}

    @app.post("/analyze")
    def api_analyze(payload: Dict[str, Any]) -> Dict[str, Any]:
        code, resp = handle_analyze_payload(payload, store)
        if code != 200:
            raise HTTPException(status_code=code, detail=resp["error"])
        return resp

    @app.post("/benchmark")
    def api_benchmark(payload: Dict[str, Any]) -> Dict[str, Any]:
        code, resp = handle_benchmark_payload(payload)
        if code != 200:
            raise HTTPException(status_code=code, detail=resp["error"])
        return resp

    @app.get("/reports/{report_id}")
    def get_report(report_id: str) -> Dict[str, Any]:
        rep = store.get(report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return rep.to_dict()

    @app.get("/reports/{report_id}/html", response_class=HTMLResponse)
    def get_report_html(report_id: str) -> str:
        rep = store.get(report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return rep.to_html()

    return app
