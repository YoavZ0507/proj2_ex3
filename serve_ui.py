"""Serve the local video analyzer interface."""

import argparse
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from string import Template
from urllib.parse import unquote, urlsplit

from analysis_runs import AnalysisRuns, VIDEO_TYPES


ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "data" / "recordings.json"
UI = ROOT / "ui"
ASSETS = {
    "/selection.css": ("selection.css", "text/css"),
    "/selection.js": ("selection.js", "text/javascript"),
    "/demo-analysis.mjs": ("demo-analysis.mjs", "text/javascript"),
    "/shot-playback.mjs": ("shot-playback.mjs", "text/javascript"),
}
RUN_STATUS = re.compile(r"/api/runs/([0-9a-f]{32})")
RUN_OUTPUT = re.compile(
    r"/runs/([0-9a-f]{32})/(video\.(?:mp4|mov|webm)|report/(?:report\.html|shots\.csv|results\.json|pull-\d+\.png))"
)
REPORT_TYPES = {
    ".html": "text/html; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".png": "image/png",
    ".json": "application/json",
}
UPLOAD_LIMIT = 512 * 1024 * 1024


def render_selection(catalog: Path, video_dir: Path) -> str:
    data = json.loads(catalog.read_text(encoding="utf-8"))
    level = escape(data["level"])
    entries = []
    for recording in data["recordings"]:
        title = escape(recording.get("title", recording["id"]))
        filename = recording.get("local_file")
        available = bool(filename and (video_dir / filename).is_file())
        status = "זמין לניתוח" if available else "ממתין לקובץ מקומי"
        disabled = "" if available else " disabled"
        recording_id = escape(recording["id"], quote=True)
        entries.append(
            f'<li><button type="button" class="recording" data-recording="{recording_id}" '
            f'aria-pressed="false"{disabled}>'
            '<span class="recording-icon" aria-hidden="true">▶</span>'
            f'<span class="recording-info"><strong>{title}</strong><bdi>{level}</bdi></span>'
            f'<span class="recording-status">{status}</span></button></li>'
        )
    cards = "\n".join(entries) or '<li class="recording-empty">אין סרטונים במאגר</li>'
    return Template((UI / "selection.html").read_text(encoding="utf-8")).substitute(recordings=cards)


class SelectionHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, runs: AnalysisRuns, **kwargs):
        self.runs = runs
        super().__init__(*args, **kwargs)

    def _send_bytes(self, body, content_type, *, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload, *, status=200):
        self._send_bytes(json.dumps(payload).encode(), "application/json", status=status)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            page = render_selection(self.runs.catalog, self.runs.video_dir)
            self._send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
        elif path in ASSETS:
            filename, content_type = ASSETS[path]
            self._send_bytes((UI / filename).read_bytes(), f"{content_type}; charset=utf-8")
        elif match := RUN_STATUS.fullmatch(path):
            job = self.runs.status(match[1])
            if job is None:
                self._send_json({"error": "ההרצה לא נמצאה."}, status=404)
            else:
                self._send_json(job)
        elif match := RUN_OUTPUT.fullmatch(path):
            self._send_artifact(self.runs.output_dir / match[1] / match[2])
        else:
            self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/api/runs", "/api/runs/upload"):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("יש לשלוח פרטי סרטון או קובץ שאינו ריק.")
            if path == "/api/runs":
                if size > 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("פרטי הסרטון שנשלחו אינם תקינים.")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict) or not isinstance(request.get("recordingId"), str):
                    raise ValueError("לא נשלח מזהה סרטון תקין.")
                run_id = self.runs.start_catalog(request["recordingId"])
            else:
                if size > UPLOAD_LIMIT:
                    self._send_json({"error": "גודל הקובץ המותר הוא עד 512 MB."}, status=413)
                    return
                filename = self.headers.get("X-Video-Name")
                if not filename or self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("לא התקבל קובץ וידאו תקין.")
                run_id = self.runs.start_upload(unquote(filename), self.rfile, size)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json({"error": "פרטי הסרטון שנשלחו אינם קריאים."}, status=400)
            return
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except OSError:
            self._send_json({"error": "לא ניתן לשמור את הסרטון להרצה."}, status=500)
            return
        self._send_json({"id": run_id}, status=202)

    def _send_artifact(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        if path.suffix not in VIDEO_TYPES:
            self._send_bytes(path.read_bytes(), REPORT_TYPES[path.suffix])
            return

        with path.open("rb") as file:
            size = path.stat().st_size
            request = self.headers.get("Range")
            start, end = 0, size - 1
            if request:
                match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", request)
                if match and match[1]:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                elif match and match[2]:
                    start = max(0, size - int(match[2]))
                if not match or start > end or not (match[1] or match[2]):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if request else 200)
            self.send_header("Content-Type", VIDEO_TYPES[path.suffix])
            self.send_header("Accept-Ranges", "bytes")
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            remaining = end - start + 1
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            if self.command == "HEAD":
                return
            file.seek(start)
            while remaining:
                chunk = file.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=Path.cwd(), help="Folder containing the catalog's videos")
    parser.add_argument("--output-dir", type=Path, default=Path("output/runs"))
    parser.add_argument("--reference-frames", type=Path, help="Use pre-extracted development frames")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if args.reference_frames is not None and not args.reference_frames.is_dir():
        parser.error("--reference-frames must point to a directory containing development frames")
    runs = AnalysisRuns(CATALOG, args.video_dir.resolve(), output_dir, args.reference_frames or output_dir / "references")
    try:
        with ThreadingHTTPServer((args.host, args.port), partial(SelectionHandler, runs=runs)) as server:
            print(f"Video analysis at http://{args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runs.executor.shutdown()


if __name__ == "__main__":
    main()
