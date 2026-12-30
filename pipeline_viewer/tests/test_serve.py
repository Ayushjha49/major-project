from __future__ import annotations

import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from pipeline_viewer import WEB_DIR
from pipeline_viewer.serve import make_server, resolve_path


@pytest.fixture
def server(tmp_path: Path):
    (tmp_path / "index.json").write_text('{"clips": []}')
    (tmp_path / "c1").mkdir()
    (tmp_path / "c1" / "stages.json").write_text("{}")
    srv = make_server("127.0.0.1", 0, out_dir=tmp_path)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_serves_page_and_outputs(server):
    with urllib.request.urlopen(server + "/", timeout=5) as r:
        assert b"PIPELINE TEST" in r.read()
    assert _status(server + "/app.js") == 200
    assert _status(server + "/style.css") == 200
    assert _status(server + "/outputs/index.json") == 200
    assert _status(server + "/outputs/c1/stages.json") == 200


@pytest.mark.parametrize("path", ["/outputs/", "/outputs/c1/", "/outputs/missing.json", "/nope.html"])
def test_no_listing_or_missing(server, path):
    assert _status(server + path) == 404


@pytest.mark.parametrize(
    "path",
    [
        "/../pyproject.toml",
        "/outputs/../../pyproject.toml",
        "/%2e%2e/pyproject.toml",
        "/outputs/%2e%2e/%2e%2e/PROJECT_RULES.md",
        "/outputs/c1/../../../triage/__init__.py",
    ],
)
def test_path_traversal_refused(tmp_path, path):
    assert resolve_path(path, WEB_DIR, tmp_path) is None


def test_binds_localhost_by_default():
    import yaml

    from pipeline_viewer import VIEWER_DIR

    cfg = yaml.safe_load((VIEWER_DIR / "config.yaml").read_text())
    assert cfg["host"] == "127.0.0.1" and cfg["port"] == 8001
