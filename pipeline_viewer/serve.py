"""Serve the precomputed viewer: a small read-only static server on localhost (default port 8001).

    uv run python -m pipeline_viewer.serve              # http://127.0.0.1:8001
    uv run python -m pipeline_viewer.serve --port 8002

Only two folders are reachable: ``web/`` (the page) and ``outputs/`` (the precomputed stages, under
``/outputs/``). Paths that resolve outside them get 404. It binds to 127.0.0.1 by default because the
images may show real team members; it makes no network calls of its own and needs no extra package
(stdlib ``http.server``), so it runs next to the nurse dashboard (port 8000) without touching it.
"""

from __future__ import annotations

import argparse
import posixpath
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pipeline_viewer import OUTPUT_DIR, VIEWER_DIR, WEB_DIR


def resolve_path(url_path: str, web_dir: Path, out_dir: Path) -> Path | None:
    """URL path → file inside ``web_dir`` or ``out_dir``; None if it would leave them."""
    path = urllib.parse.unquote(urllib.parse.urlsplit(url_path).path)
    norm = posixpath.normpath(path)
    if ".." in Path(path).parts or "\x00" in path:
        return None
    if norm in ("/", "."):
        return web_dir / "index.html"
    if norm == "/outputs" or norm.startswith("/outputs/"):
        base, rest = out_dir, norm[len("/outputs") :].lstrip("/")
    else:
        base, rest = web_dir, norm.lstrip("/")
    target = (base / rest).resolve()
    base_r = base.resolve()
    if target != base_r and not target.is_relative_to(base_r):
        return None
    return target


class ViewerHandler(SimpleHTTPRequestHandler):
    web_dir: Path = WEB_DIR
    out_dir: Path = OUTPUT_DIR

    def __init__(self, *args: Any, web_dir: Path, out_dir: Path, **kwargs: Any) -> None:
        self.web_dir, self.out_dir = web_dir, out_dir
        super().__init__(*args, directory=str(web_dir), **kwargs)

    def translate_path(self, path: str) -> str:
        target = resolve_path(path, self.web_dir, self.out_dir)
        if target is None or target.is_dir():
            return str(self.web_dir / "__not_found__")
        return str(target)

    def list_directory(self, path: Any) -> None:
        self.send_error(404)
        return None

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass  # quiet: the demo terminal stays readable


def make_server(
    host: str, port: int, web_dir: Path = WEB_DIR, out_dir: Path = OUTPUT_DIR
) -> ThreadingHTTPServer:
    handler = partial(ViewerHandler, web_dir=web_dir, out_dir=out_dir)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    import yaml

    cfg = yaml.safe_load((VIEWER_DIR / "config.yaml").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=cfg["host"])
    ap.add_argument("--port", type=int, default=int(cfg["port"]))
    args = ap.parse_args()
    if not (OUTPUT_DIR / "index.json").is_file():
        print("No precomputed outputs yet: run `uv run python -m pipeline_viewer.precompute` first.")
    srv = make_server(args.host, args.port)
    print(
        f"Pipeline viewer (PIPELINE TEST — NOT RESEARCH RESULTS / demo) on http://{args.host}:{args.port}  "
        "(Ctrl+C to stop)"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
