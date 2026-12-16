"""Serve the RS Caco2 Permeability prediction dashboard on loopback."""
import argparse
from collections import Counter
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
from secrets import compare_digest, token_urlsafe
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from chemistry import MAX_BYTES
from predict import export_pair, load_model, predict

WEB = Path(__file__).resolve().parent / "web"
TOKEN = token_urlsafe(32)
DOWNLOAD = re.compile(r"/download/([a-f0-9]{32})\.(csv|sdf)")
CONTENT_TYPES = {"csv": "text/csv; charset=utf-8", "sdf": "chemical/x-mdl-sdfile"}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def as_json(self, status, value):
        self.respond(status, json.dumps(value, allow_nan=False).encode(), "application/json")

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

    def do_GET(self):
        if not self.local():
            self.as_json(403, {"error": "Open the dashboard on localhost."})
            return
        path = urlsplit(self.path).path
        assets = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
        }
        if path in assets:
            name, content_type = assets[path]
            body = (WEB / name).read_bytes().replace(b"__TOKEN__", TOKEN.encode())
            self.respond(200, body, content_type)
            return
        match = DOWNLOAD.fullmatch(path)
        if match:
            run_id, suffix = match.groups()
            file = self.server.outputs / run_id / f"RS_caco2.{suffix}"
            if file.is_file():
                self.respond(200, file.read_bytes(), CONTENT_TYPES[suffix], file.name)
                return
        self.as_json(404, {"error": "File not found."})

    def do_POST(self):
        if (not self.local() or not compare_digest(self.headers.get("X-RS-Token", ""), TOKEN)
                or self.headers.get("Origin") not in {None, "http://" + self.headers.get("Host", "")}):
            self.as_json(403, {"error": "Reload the dashboard to submit a local prediction."})
            return
        if self.path != "/predict":
            self.as_json(404, {"error": "Unknown request."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (self.headers.get("Content-Type") != "application/octet-stream"
                    or self.headers.get("Transfer-Encoding") or not 0 < size <= MAX_BYTES):
                raise ValueError("Choose a file between 1 byte and 20 MiB.")
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("The upload ended early.")
            records, rows = predict(unquote(self.headers.get("X-Filename", "")), data,
                                    unquote(self.headers.get("X-Smiles-Column", "")) or None)
            run_id = uuid4().hex
            export_pair(records, rows, self.server.outputs / run_id, "RS_caco2")
            fields = ("input_row", "compound_id", "pred_log10_papp_cm_s", "pi90_lower_log10",
                      "pi90_upper_log10", "max_tanimoto", "status", "reason")
            self.as_json(200, {
                "total": len(rows), "counts": Counter(row["status"] for row in rows),
                "preview": [{field: row[field] for field in fields} for row in rows[:100]],
                "download": {kind: f"/download/{run_id}.{kind}" for kind in CONTENT_TYPES},
            })
        except (ValueError, OSError, RuntimeError, csv.Error) as error:
            self.as_json(422, {"error": str(error)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8771)
    args = cli.parse_args()
    try:
        with HTTPServer(("127.0.0.1", args.port), Handler) as server, TemporaryDirectory(
                prefix="rs-caco2-dashboard-") as outputs:
            version, _ = load_model()
            server.outputs = Path(outputs)
            print(f"RS Caco2 Permeability · {version} · http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError) as error:
        cli.exit(1, f"Dashboard failed: {error}\n")


if __name__ == "__main__":
    main()
