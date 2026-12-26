"""Thin stdlib ThreadingHTTPServer wrapper for the rfauto · Contract Loop Bench v4.0 Workbench."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.ui import build_workbench_html

MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MB upload guard
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_REPO_DATASETS = Path(__file__).resolve().parents[3] / "datasets" / "real_world"

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _resolve_datasets_dir(datasets_dir: str | Path) -> Path:
    ds_root = Path(datasets_dir)
    if (
        not ds_root.exists()
        and ds_root == Path("datasets/real_world")
        and _DEFAULT_REPO_DATASETS.exists()
    ):
        return _DEFAULT_REPO_DATASETS
    return ds_root


def _resolve_static_file(url_path: str) -> Path | None:
    if not url_path.startswith("/static/"):
        return None
    rel = unquote(url_path.removeprefix("/static/")).lstrip("/")
    if not rel or ".." in rel.split("/") or "\\" in rel:
        return None
    root = _STATIC_DIR.resolve()
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def create_workbench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    datasets_dir: str | Path = Path("datasets/real_world"),
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance without blocking."""
    ds_root = _resolve_datasets_dir(datasets_dir)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'",
            )
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html_bytes = build_workbench_html().encode("utf-8")
                self._send(200, "text/html; charset=utf-8", html_bytes)
                return
            if parsed.path.startswith("/static/"):
                target = _resolve_static_file(parsed.path)
                if target is None:
                    self._send(404, "text/plain; charset=utf-8", b"Not Found")
                    return
                ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self._send(200, ctype, target.read_bytes())
                return
            if parsed.path.startswith("/api/"):
                try:
                    code, ctype, body = handle_api_request(
                        "GET", parsed.path, parsed.query, b"", datasets_dir=ds_root
                    )
                except Exception as exc:  # noqa: BLE001
                    code = 500
                    ctype = "application/json; charset=utf-8"
                    body = json.dumps({"error": f"Internal server error: {exc}"}).encode("utf-8")
                self._send(code, ctype, body)
                return
            self._send(404, "text/plain; charset=utf-8", b"Not Found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            raw_len = self.headers.get("Content-Length", "0") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                err = json.dumps({"error": "Invalid Content-Length header."}).encode("utf-8")
                self._send(400, "application/json; charset=utf-8", err)
                return
            if length < 0:
                err = json.dumps({"error": "Negative Content-Length header."}).encode("utf-8")
                self._send(400, "application/json; charset=utf-8", err)
                return
            if length > MAX_REQUEST_BODY_BYTES:
                err = json.dumps(
                    {"error": f"Payload exceeds {MAX_REQUEST_BODY_BYTES} byte limit."}
                ).encode("utf-8")
                self._send(413, "application/json; charset=utf-8", err)
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                code, ctype, body = handle_api_request(
                    "POST",
                    parsed.path,
                    parsed.query,
                    raw,
                    datasets_dir=ds_root,
                    content_type=self.headers.get("Content-Type", ""),
                )
            except Exception as exc:  # noqa: BLE001
                code = 500
                ctype = "application/json; charset=utf-8"
                body = json.dumps({"error": f"Internal server error: {exc}"}).encode("utf-8")
            self._send(code, ctype, body)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_workbench(
    host: str = "127.0.0.1",
    port: int = 8765,
    datasets_dir: str | Path = Path("datasets/real_world"),
) -> None:
    """Start the local Web Workbench and block until interrupted."""
    from rfauto_contract import __version__

    srv = create_workbench_server(host=host, port=port, datasets_dir=datasets_dir)
    actual_port = srv.server_address[1]
    print(
        f"rfauto · Contract v{__version__} (Loop Bench · Bench Dark / Lab Paper) "
        f"at http://{host}:{actual_port}"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
