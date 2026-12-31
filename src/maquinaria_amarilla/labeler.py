"""Local review page for the agent's pre-labels of candidate crops.

Run with ``uv run python -m maquinaria_amarilla.labeler [--port 8770] [--dir training/oam_crops]``.
The server binds to 127.0.0.1 only and writes reviewed labels to ``labels.json`` in the crops dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

CLASSES = ("maquina", "bus", "camion", "otro")
HOST = "127.0.0.1"
STATIC = Path(__file__).resolve().parent / "labeler_static"
DEFAULT_DIR = Path("training/oam_crops")
MAX_BODY = 64 * 1024
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


def _read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".labels-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class LabelStore:
    """Index rows, agent pre-labels and reviewed labels for one crops dir."""

    def __init__(self, crops_dir: Path):
        self.dir = Path(crops_dir).resolve()
        self.labels_path = self.dir / "labels.json"
        self.lock = threading.Lock()

    def rows(self) -> list[dict]:
        try:
            with (self.dir / "index.csv").open(newline="", encoding="utf-8") as fh:
                return [row for row in csv.DictReader(fh) if row.get("id")]
        except FileNotFoundError:
            return []

    def prelabels(self) -> dict:
        return _read_json(self.dir / "prelabels.json")

    def labels(self) -> dict:
        return _read_json(self.labels_path)

    def items(self) -> list[dict]:
        pre = self.prelabels()
        labels = self.labels()
        out = []
        for row in self.rows():
            p = pre.get(row["id"]) or {}
            lab = labels.get(row["id"]) or {}
            out.append(
                {
                    **row,
                    "prelabel": p.get("label") if p.get("label") in CLASSES else None,
                    "note": p.get("note") or "",
                    "label": lab.get("label"),
                    "reviewed": bool(lab.get("reviewed")),
                }
            )
        return out

    def set_label(self, item_id: str, label: str) -> dict:
        """Validate and merge one reviewed label; raise ValueError on invalid input."""
        if label not in CLASSES:
            raise ValueError(f"etiqueta inválida: {label!r}")
        if not isinstance(item_id, str) or item_id not in {r["id"] for r in self.rows()}:
            raise ValueError(f"id desconocido: {item_id!r}")
        prelabel = (self.prelabels().get(item_id) or {}).get("label")
        entry = {"label": label, "reviewed": True, "prelabel": prelabel if prelabel in CLASSES else None}
        with self.lock:
            labels = self.labels()
            labels[item_id] = entry
            _write_json_atomic(self.labels_path, labels)
        return entry

    def crop_path(self, name: str) -> Path | None:
        """Resolve a crop filename strictly inside the crops dir, else None."""
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            return None
        path = (self.dir / name).resolve()
        if path.parent != self.dir or not path.is_file():
            return None
        return path


class Handler(BaseHTTPRequestHandler):
    store: LabelStore  # set by make_server
    server_version = "MaquinaLabeler/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, path: Path) -> None:
        ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        self._send(HTTPStatus.OK, path.read_bytes(), ctype)

    def _not_found(self) -> None:
        self._json(HTTPStatus.NOT_FOUND, {"error": "no encontrado"})

    def do_GET(self):
        raw = urlsplit(self.path).path
        if raw in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if raw == "/api/items":
            return self._json(HTTPStatus.OK, self.store.items())
        if raw == "/api/export":
            return self._json(HTTPStatus.OK, self.store.labels())
        if raw.startswith("/crops/"):
            path = self.store.crop_path(unquote(raw[len("/crops/"):]))
            return self._file(path) if path else self._not_found()
        if raw.startswith("/static/"):
            name = unquote(raw[len("/static/"):])
            path = (STATIC / name).resolve()
            if "/" not in name and "\\" not in name and path.parent == STATIC and path.is_file():
                return self._file(path)
        return self._not_found()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/label":
            return self._not_found()
        # Same-origin: the Host must be this loopback server, and any Origin must equal it.
        port = self.server.server_address[1]
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self._json(HTTPStatus.FORBIDDEN, {"error": "host no permitido"})
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            return self._json(HTTPStatus.FORBIDDEN, {"error": "origen no permitido"})
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and site not in ("same-origin", "none"):
            return self._json(HTTPStatus.FORBIDDEN, {"error": "origen no permitido"})
        if self.headers.get_content_type() != "application/json":
            return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "se requiere application/json"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "cuerpo inválido"})
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("se esperaba un objeto JSON")
            entry = self.store.set_label(payload.get("id"), payload.get("label"))
        except (ValueError, TypeError) as err:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
        return self._json(HTTPStatus.OK, {"id": payload["id"], **entry})


def make_server(crops_dir, port: int = 8770) -> ThreadingHTTPServer:
    """Build (not start) the labeler server bound to 127.0.0.1."""
    store = LabelStore(Path(crops_dir))
    handler = type("BoundHandler", (Handler,), {"store": store})
    srv = ThreadingHTTPServer((HOST, port), handler)
    srv.daemon_threads = True
    return srv


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Página local para revisar pre-etiquetas de recortes.")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="directorio con index.csv y los recortes")
    args = ap.parse_args(argv)
    if not (args.dir / "index.csv").is_file():
        raise SystemExit(f"No existe {args.dir / 'index.csv'}")
    srv = make_server(args.dir, args.port)
    host, port = srv.server_address[:2]
    print(f"Revisión de etiquetas: http://{host}:{port}/  (Ctrl+C para salir)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
