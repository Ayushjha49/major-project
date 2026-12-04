"""M14: LaTeX exporter (ADR-058) and static checks of the report and docs (ADR-059)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from triage.core.paths import PROJECT_ROOT
from triage.evaluation.latex_export import (
    FIGURE_NAMES,
    LATENCY_KEYS,
    MARKER,
    RESULT_KEYS,
    TABLE_NAMES,
    adr_appendix,
    export_report,
    fmt_ci,
    latency_values,
    tex_escape,
)
from triage.evaluation.report import EvalConfig, ProvenanceError, evaluate, write_report

REPORT = PROJECT_ROOT / "report"
DOCS = PROJECT_ROOT / "docs"


# ------------------------------------------------------------------ fixtures: a real evaluation folder
def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _meta(y: np.ndarray, rng: np.random.Generator, source: str) -> pd.DataFrame:
    n = len(y)
    return pd.DataFrame(
        {
            "clip_id": [f"c{i}" for i in range(n)],
            "patient_id": [f"P{i // 2}" for i in range(n)],
            "source": source,
            "age": rng.integers(18, 90, n),
            "sex": rng.choice(["M", "F"], n),
            "arrival_ts": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 60 * 24 * 30, n), "m"),
            "camera": "entry",
            "activity_tag": rng.choice(["walking", "lying"], n),
            "nurse_triage": [["GREEN", "YELLOW", "RED"][v] if rng.random() < 0.6 else "GREEN" for v in y],
        }
    )


def _reports_dir(
    root: Path, rng: np.random.Generator, sources: dict[str, str], n: int = 240, figures: bool = False
) -> Path:
    """An evaluate_runs-shaped folder: summary.json + <model>/metrics.json, from real evaluate() calls."""
    y = rng.choice(3, n, p=[0.6, 0.3, 0.1])
    cfg = EvalConfig(tau_red=0.3, n_bootstrap=30, make_plots=False)
    for name, source in sources.items():
        logits = rng.normal(0, 1, (n, 3))
        logits[np.arange(n), y] += 1.5
        res = evaluate(
            y,
            _softmax(logits),
            _meta(y, rng, source),
            cfg,
            model_name=name,
            research=source == "pahs",
            probs_uncalibrated=_softmax(2 * logits),
            dataset_red_patients=int((y == 2).sum()),
        )
        write_report(res, root / name)
        if figures:
            (root / name / "figures").mkdir(exist_ok=True)
            (root / name / "figures" / "roc.png").write_bytes(b"png")
    summary = {"reference": next(iter(sources)), "models": {k: {} for k in sources}}
    (root / "summary.json").write_text(json.dumps(summary))
    return root


def _results(out: Path) -> dict[str, str]:
    pat = re.compile(r"^\\setresult\{([^}]*)\}\{(.*)\}$")
    return {m[1]: m[2] for line in (out / "results.tex").read_text().splitlines() if (m := pat.match(line))}


# ------------------------------------------------------------------ exporter
def test_pipeline_test_export_is_watermarked_and_matches_metrics(tmp_path, rng):
    reports = _reports_dir(
        tmp_path / "rep", rng, {"fusion": "synthetic", "pose_lr": "synthetic"}, figures=True
    )
    out = tmp_path / "gen"
    manifest = export_report(reports, out, research=False, git="abc")
    text = (out / "results.tex").read_text()
    assert "\\pipelinetesttrue" in text and "\\pipelinetestfalse" not in text
    vals = _results(out)
    metrics = json.loads((reports / "fusion" / "metrics.json").read_text())["metrics"]
    assert vals["ref/macro_auc"] == vals["fusion/macro_auc"] == fmt_ci(metrics["bootstrap_ci"]["macro_auc"])
    assert vals["pose_lr/model_name"] == "pose\\_lr"  # escaped
    assert "pose_lr/macro_auc" in vals and "ref/model_name" in vals
    assert vals["export/sources"] == "synthetic" and vals["export/git"] == "abc"
    for t in TABLE_NAMES:
        assert (out / "tables" / f"{t}.tex").is_file() == (t != "latency"), t
    assert (out / "figures" / "ref" / "roc.png").is_file() and (
        out / "figures" / "pose_lr" / "roc.png"
    ).is_file()
    assert manifest["mode"] == "pipeline_test" and set(manifest["metrics_sha256"]) == {"fusion", "pose_lr"}
    table = (out / "tables" / "model_comparison.tex").read_text()
    assert table.count("\\\\") == 3 and "\\toprule" in table  # header + 2 models


def test_every_result_key_is_found_in_a_full_evaluation(tmp_path, rng):
    reports = _reports_dir(tmp_path / "rep", rng, {"m": "synthetic"}, n=400)
    metrics = json.loads((reports / "m" / "metrics.json").read_text())["metrics"]
    missing = [k for k, fn in RESULT_KEYS.items() if fn(metrics) is None]
    assert not missing, missing


def test_missing_values_are_not_written(tmp_path, rng):
    reports = _reports_dir(tmp_path / "rep", rng, {"m": "synthetic"})
    mpath = reports / "m" / "metrics.json"
    payload = json.loads(mpath.read_text())
    del payload["metrics"]["nurse_baseline"]
    payload["metrics"]["calibration"]["ece"] = float("nan")
    mpath.write_text(json.dumps(payload))
    vals = _results(export_report(reports, tmp_path / "gen", research=False) and tmp_path / "gen")
    assert not any(k.startswith("ref/nurse") for k in vals)
    assert "ref/ece" not in vals and "ref/macro_auc" in vals


def test_research_export_requires_pahs_and_plain_export_refuses_pahs(tmp_path, rng):
    syn = _reports_dir(tmp_path / "syn", rng, {"m": "synthetic"})
    with pytest.raises(ProvenanceError, match="not PAHS"):
        export_report(syn, tmp_path / "gen", research=True)
    assert not (tmp_path / "gen").exists()  # refused before anything is written
    pahs = _reports_dir(tmp_path / "pahs", rng, {"m": "pahs"})
    with pytest.raises(ProvenanceError, match="--research"):
        export_report(pahs, tmp_path / "gen", research=False)
    export_report(pahs, tmp_path / "gen", research=True)
    assert "\\pipelinetestfalse" in (tmp_path / "gen" / "results.tex").read_text()


def test_mixed_sources_are_refused(tmp_path, rng):
    mixed = _reports_dir(tmp_path / "rep", rng, {"a": "synthetic", "b": "mock_ed"})
    with pytest.raises(ProvenanceError, match="mix"):
        export_report(mixed, tmp_path / "gen", research=False)


def test_exporter_replaces_only_its_own_output(tmp_path, rng):
    reports = _reports_dir(tmp_path / "rep", rng, {"m": "synthetic"})
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        export_report(reports, foreign, research=False)
    assert (foreign / "notes.txt").read_text() == "keep"
    out = tmp_path / "gen"
    export_report(reports, out, research=False)
    (out / "tables" / "stale.tex").write_text("old")
    export_report(reports, out, research=False)
    assert not (out / "tables" / "stale.tex").exists() and (out / MARKER).is_file()


def test_latency_export(tmp_path, rng):
    reports = _reports_dir(tmp_path / "rep", rng, {"m": "synthetic"})
    lat = {
        "machine": {"platform": "macOS-arm64"},
        "engine": {"device": "mps"},
        "clips": {"kind": "synthetic (painted boxes)"},
        "stage_ms": {
            "decode": {"n": 3, "p50": 10.0, "p95": 12.5},
            "total": {"n": 3, "p50": 50.0, "p95": 61.25},
        },
        "peak_rss_mb": 1000.4,
        "target": "≤ 2000 ms per clip on the lab RTX 3060 (proposal)",
    }
    (tmp_path / "latency.json").write_text(json.dumps(lat))
    out = tmp_path / "gen"
    export_report(reports, out, research=False, latency_json=tmp_path / "latency.json")
    vals = _results(out)
    assert vals["latency/device"] == "mps" and vals["latency/total_p95"] == "61.2"
    assert vals["latency/target"].startswith("$\\leq$ 2000 ms")
    assert set(latency_values(lat)) <= set(LATENCY_KEYS)
    assert "decode & 10.0 & 12.5 & 3" in (out / "tables" / "latency.tex").read_text()


def test_tex_escape():
    assert tex_escape("a_b & 5% #1 {x}") == r"a\_b \& 5\% \#1 \{x\}"
    assert tex_escape("RED if p_RED ≥ 0.3 — τ") == r"RED if p\_RED $\geq$ 0.3 --- $\tau$"
    with pytest.raises(ValueError, match="no LaTeX mapping"):
        tex_escape("☃")


# ------------------------------------------------------------------ static report checks (ADR-059)
def _strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def _tex_files() -> list[Path]:
    return sorted(p for p in REPORT.rglob("*.tex") if "generated" not in p.parts)


def _content_files() -> list[Path]:
    return [p for p in _tex_files() if p.name != "preamble.tex"]


def test_report_inputs_resolve():
    seen: set[Path] = set()

    def walk(path: Path) -> None:
        seen.add(path)
        for target in re.findall(r"\\input\{([^}#]+)\}", _strip_comments(path.read_text())):
            if target.startswith("generated/"):
                continue  # written by the exporter; guarded by \IfFileExists
            child = REPORT / (target if target.endswith(".tex") else f"{target}.tex")
            assert child.is_file(), f"{path.name}: \\input{{{target}}} does not exist"
            walk(child)

    walk(REPORT / "main.tex")
    assert {p.resolve() for p in _tex_files()} == {p.resolve() for p in seen}, "a .tex file is never \\input"


def test_report_citations_exist():
    bib = (REPORT / "references.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = set()
    for p in _tex_files():
        for group in re.findall(r"\\cite\{([^}]+)\}", _strip_comments(p.read_text())):
            cited |= {k.strip() for k in group.split(",")}
    assert cited and cited <= keys, cited - keys
    assert "doi     = {10.1038/s41746-024-01375-3}" in bib  # the verified reference (ADR-010)


def test_report_braces_and_environments_balance():
    for p in _tex_files():
        tex = _strip_comments(p.read_text())
        tex = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", tex, flags=re.S)
        plain = re.sub(r"\\[{}]", "", tex.replace("\\\\", ""))
        depth = 0
        for ch in plain:
            depth += {"{": 1, "}": -1}.get(ch, 0)
            assert depth >= 0, f"{p.name}: unmatched }}"
        assert depth == 0, f"{p.name}: unmatched {{"
        stack: list[str] = []
        for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", tex):
            if kind == "begin":
                stack.append(env)
            else:
                assert stack and stack.pop() == env, f"{p.name}: \\end{{{env}}} does not close its \\begin"
        assert not stack, f"{p.name}: unclosed {stack}"


def test_report_references_have_labels():
    texts = "\n".join(_strip_comments(p.read_text()) for p in _tex_files())
    labels = set(re.findall(r"\\label\{([^}#]+)\}", texts))
    refs = set(re.findall(r"\\(?:ref|pageref|eqref)\{([^}]+)\}", texts))
    assert refs and refs <= labels, refs - labels


def test_report_uses_only_exported_keys_tables_and_figures():
    allowed = {f"ref/{k}" for k in RESULT_KEYS} | {f"latency/{k}" for k in LATENCY_KEYS}
    allowed |= {f"export/{k}" for k in ("sources", "reference", "git", "created")}
    used_keys, tables, figures = set(), set(), set()
    for p in _content_files():
        tex = _strip_comments(p.read_text())
        used_keys |= set(re.findall(r"\\result\{([^}]+)\}", tex))
        tables |= set(re.findall(r"\\resulttable\{([^}]+)\}", tex))
        figures |= set(re.findall(r"\\resultfigure\{([^}]+)\}", tex))
    assert used_keys and used_keys <= allowed, used_keys - allowed
    assert tables and tables <= set(TABLE_NAMES), tables - set(TABLE_NAMES)
    assert figures and figures <= {f"ref/{f}" for f in FIGURE_NAMES}, figures


def test_results_chapter_has_no_typed_numbers():
    """ADR-058: every number in the results chapter comes from the exporter."""
    tex = _strip_comments((REPORT / "chapters" / "06_results.tex").read_text())
    layout = re.compile(r"\s*(\\linewidth|\\textwidth|em\b|ex\b|pt\b|cm\b|mm\b|in\b)")  # lengths, not results
    typed = [m.group() for m in re.finditer(r"\d*\.\d+", tex) if not layout.match(tex, m.end())]
    assert not typed, typed


def test_report_targets_match_eval_config():
    cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "eval" / "default.yaml")
    pre = (REPORT / "preamble.tex").read_text()

    def macro(name: str) -> float:
        m = re.search(rf"\\newcommand\{{\\{name}\}}\{{([^}}]+)\}}", pre)
        assert m, name
        return float(m[1])

    assert macro("TargetMacroAUC") == cfg.targets.macro_auc
    assert macro("TargetRedSensitivity") == cfg.targets.red_sensitivity == cfg.target_red_sensitivity
    assert macro("TargetECE") == cfg.targets.ece
    assert macro("RedPatientGate") == cfg.red_patient_gate == EvalConfig().red_patient_gate


def test_adr_appendix_is_current():
    expected = adr_appendix((DOCS / "design_decisions.md").read_text())
    current = (REPORT / "appendices" / "a_design_decisions.tex").read_text()
    assert current == expected, "run: uv run python scripts/make_adr_appendix.py"


# ------------------------------------------------------------------ docs completeness (M14 gate)
def test_every_package_has_a_module_doc():
    titles = " ".join(p.read_text().splitlines()[0] for p in (DOCS / "modules").glob("*.md"))
    packages = sorted(p.parent.name for p in (PROJECT_ROOT / "triage").glob("*/__init__.py"))
    missing = [pkg for pkg in packages if f"triage.{pkg}" not in titles]
    assert not missing, f"no docs/modules page titled with: {missing}"


def test_every_referenced_adr_exists():
    defined = set(re.findall(r"^## (ADR-\d{3})", (DOCS / "design_decisions.md").read_text(), re.M))
    numbers = sorted(int(a[4:]) for a in defined)
    assert numbers == list(range(1, len(numbers) + 1)), "ADR numbers must be contiguous"
    texts = [p.read_text() for p in DOCS.rglob("*.md")] + [p.read_text() for p in _tex_files()]
    texts.append((PROJECT_ROOT / "README.md").read_text())
    referenced = set(re.findall(r"ADR-\d{3}", "\n".join(texts)))
    assert referenced <= defined, referenced - defined


def test_defence_guide_covers_every_milestone():
    guide = (DOCS / "defence_guide.md").read_text()
    for m in range(15):
        assert re.search(rf"^## .*\bM{m}\b", guide, re.M), f"defence guide has no section for M{m}"
    assert "To do: backfill" not in guide
