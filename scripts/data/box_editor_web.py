"""
Browser version of scripts/data/box_editor.py, for editing over VSCode Remote-SSH (no X11 needed).

    python scripts/data/box_editor_web.py --suite libero_90
    python scripts/data/box_editor_web.py --suite libero_90 --filter cabinet
    python scripts/data/box_editor_web.py --eval --suite libero_10

then open the printed http://localhost:<port> (VSCode forwards the port). Reads and writes the same files as
box_editor.py (manual_points.json, opened_frames.json). The server only listens on localhost, and each save is merged
into the file on disk one episode at a time. Stop it with Ctrl+C.
"""

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_editor import BOX, MARGIN, MIN_CROP, load_items

MIN_SIZE, MAX_SIZE = 0.06, 0.8
HTML = Path(__file__).resolve().with_name("box_editor_web.html")


class Store:
    """manual_points.json / opened_frames.json; re-read before every write so other writers are not lost"""

    def __init__(self, items, path):
        self.items = {it["id"]: it for it in items}
        self.path, self.opened_path = path, path.with_name("opened_frames.json")
        self.lock = threading.Lock()

    @staticmethod
    def read(path, default):
        return json.loads(path.read_text()) if path.exists() else default

    @staticmethod
    def write(path, data):
        tmp = path.with_suffix(".webtmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)

    def save(self, records, overwrite=False):
        """copied records never replace confirmed ones unless `overwrite`, which backs the file up first"""
        new = {k: self.check(k, r) for k, r in records.items()}  # all valid, or nothing is written
        with self.lock:
            manual = self.read(self.path, {})
            if overwrite and manual:
                self.write(self.path.with_name(f"manual_points.{time.strftime('%Y%m%d_%H%M%S')}.bak.json"), manual)
            for k, r in new.items():
                if not overwrite and r["status"] == "copied" and manual.get(k, {}).get("status") == "confirmed":
                    continue
                manual[k] = r
            self.write(self.path, manual)
            return {k: manual[k] for k in new}

    def check(self, k, r):
        if k not in self.items:
            raise ValueError(f"unknown frame {k}")
        points, sizes, status = r["points"], r["sizes"], r["status"]
        if status not in ("confirmed", "copied"):
            raise ValueError(f"bad status {status}")
        n = max(len(self.items[k]["targets"]), len(self.items[k]["points"]), 1)
        if len(points) != n or len(sizes) != n:
            raise ValueError(f"{k}: expected {n} targets")
        for p, s in zip(points, sizes):
            if p is not None and (len(p) != 2 or not all(0 <= v <= 1 for v in p)):
                raise ValueError(f"{k}: bad point {p}")
            if not MIN_SIZE - 1e-6 <= s <= MAX_SIZE + 1e-6:
                raise ValueError(f"{k}: bad size {s}")
        it = self.items[k]
        return {"instruction": it["instruction"], "targets": it["targets"], "status": status,
                "points": [None if p is None else [round(p[0], 4), round(p[1], 4)] for p in points],
                "sizes": [round(s, 4) for s in sizes]}

    def mark_opened(self, k):
        if k not in self.items:
            raise ValueError(f"unknown frame {k}")
        with self.lock:
            opened = set(self.read(self.opened_path, []))
            if k not in opened:
                self.write(self.opened_path, sorted(opened | {k}))


def make_handler(items, store, per_instruction):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self):
            # a web page on another host must not be able to drive this server (DNS rebinding)
            return self.headers.get("Host", "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1")

        def reply(self, code, body, ctype="application/json", cache="no-store"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.local():
                return self.reply(403, {"error": "localhost only"})
            if self.path == "/":
                return self.reply(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self.reply(200, {
                    "items": [{k: it[k] for k in ("id", "instruction", "targets", "points")} for it in items],
                    "manual": store.read(store.path, {}), "opened": store.read(store.opened_path, []),
                    "per_instruction": per_instruction, "path": str(store.path),
                    "box": BOX, "margin": MARGIN, "min_crop": MIN_CROP, "min_size": MIN_SIZE, "max_size": MAX_SIZE})
            if self.path.startswith("/img/"):
                try:
                    data = Path(items[int(self.path[5:])]["image"]).read_bytes()
                except (ValueError, IndexError, OSError) as e:
                    return self.reply(404, {"error": str(e)})
                return self.reply(200, data, "image/png")
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            # requiring json makes browsers preflight cross-site requests, which this server never allows
            if not self.local() or self.headers.get("Content-Type") != "application/json":
                return self.reply(403, {"error": "localhost json only"})
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/api/save":
                    return self.reply(200, store.save(data))
                if self.path == "/api/overwrite":
                    return self.reply(200, store.save(data, overwrite=True))
                if self.path == "/api/opened":
                    store.mark_opened(data["id"])
                    return self.reply(200, {})
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                return self.reply(400, {"error": str(e)})
            except OSError as e:
                return self.reply(500, {"error": str(e)})
            self.reply(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--eval", action="store_true", help="edit the evaluation boxes instead of the training ones")
    ap.add_argument("--annot_dir", default="/home/kist/vla_data/annot")
    ap.add_argument("--eval_dir", default="/home/kist/vla_data/eval_frames")
    ap.add_argument("--eval_targets", default="config/target_bbox/eval_molmo.json")
    ap.add_argument("--filter", default=None, help="only instructions containing this text")
    ap.add_argument("--per_instruction", action="store_true", help="one frame per instruction; Enter copies to all")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    items, path = load_items(args)
    if args.filter:
        items = [it for it in items if args.filter.lower() in it["instruction"].lower()]
    if not items:
        raise SystemExit("no frames match")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                     make_handler(items, Store(items, path), args.per_instruction))
    except OSError as e:
        raise SystemExit(f"port {args.port}: {e.strerror} (another editor running? try --port {args.port + 1})")
    server.daemon_threads = True
    print(f"{len(items)} frames, saving to {path}\nopen http://localhost:{args.port}   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
