"""Export evaluation outputs to LaTeX for the report (M14, ADR-058).

The LaTeX report never contains a typed-in result. Every number, table and figure in it comes from
this exporter, which reads the folder written by ``triage.experiments.evaluate_runs`` (the one-time
test evaluation, ADR-035): ``summary.json`` plus ``<model>/metrics.json`` and ``<model>/figures``.

Output (``report/generated/`` by default, gitignored)::

    results.tex            \\setresult{<model>/<key>}{value} for every key in RESULT_KEYS, the same
                           keys again under ``ref/`` for the reference model, and the provenance flag
    tables/*.tex           booktabs tables (model comparison, reference model's per-class metrics,
                           confusion matrix, targets, triage errors; latency if given)
    figures/<model>/*.png  copies of the evaluation figures (``figures/ref/`` = reference model)
    export.json            what was exported, from where, with SHA-256 of every metrics.json

Provenance (ADR-004): ``research=True`` refuses unless every model's test data is PAHS only.
``research=False`` refuses PAHS reports, so real results are never exported under the pipeline-test
watermark by mistake. Reports that mix sources are always refused. A pipeline-test export sets
``\\pipelinetesttrue``, which prints the watermark on every page of the report.

A value that a report does not contain is not written, so the report shows "[not yet measured]"
for it instead of a guessed value. No torch import (``evaluation`` rule).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from triage.core.types import CLASS_NAMES
from triage.evaluation.report import ProvenanceError

REF = "ref"
FIGURE_NAMES = ("roc", "pr", "confusion", "reliability", "decision_curve", "red_scores")
TABLE_NAMES = (
    "model_comparison",
    "ref_per_class",
    "ref_confusion",
    "ref_targets",
    "ref_triage_errors",
    "ref_subgroups",
    "ref_errors_by_activity",
    "latency",
)
MARKER = "export.json"

KeyPath = tuple[str, ...]
Extractor = Callable[[Mapping[str, Any]], "str | None"]


def _get(d: Mapping[str, Any], path: KeyPath) -> Any:
    cur: Any = d
    for part in path:
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    f = float(v)
    return None if math.isnan(f) or math.isinf(f) else f


def fmt_num(v: Any, digits: int = 3) -> str | None:
    f = _num(v)
    return None if f is None else f"{f:.{digits}f}"


def fmt_int(v: Any) -> str | None:
    f = _num(v)
    return None if f is None else str(int(round(f)))


def fmt_ci(ci: Any, digits: int = 3) -> str | None:
    """'point [lo, hi]' from a ``{"point", "lo", "hi"}`` dict; None if any part is missing."""
    if not isinstance(ci, Mapping):
        return None
    parts = [fmt_num(ci.get(k), digits) for k in ("point", "lo", "hi")]
    if any(p is None for p in parts):
        return None
    return f"{parts[0]} [{parts[1]}, {parts[2]}]"


def _point(*path: str, digits: int = 3) -> Extractor:
    return lambda m: fmt_num(_get(m, path), digits)


def _ci(*path: str) -> Extractor:
    return lambda m: fmt_ci(_get(m, path))


def _int(*path: str) -> Extractor:
    return lambda m: fmt_int(_get(m, path))


def _text(*path: str) -> Extractor:
    def fn(m: Mapping[str, Any]) -> str | None:
        v = _get(m, path)
        return None if v is None else str(v)

    return fn


def _wilson(m: Mapping[str, Any]) -> str | None:
    w = _get(m, ("red_sensitivity_wilson",))
    if not isinstance(w, Mapping):
        return None
    k, n = fmt_int(w.get("k")), fmt_int(w.get("n"))
    lo, hi = fmt_num(w.get("lo")), fmt_num(w.get("hi"))
    if k is None or n is None or lo is None or hi is None:
        return None
    return f"{k}/{n} [{lo}, {hi}]"


# key -> extractor over the ``metrics`` dict of one metrics.json. The report may use only these keys
# (checked by tests/unit/test_report.py). Key names: lower-case letters, digits and '_'.
RESULT_KEYS: dict[str, Extractor] = {
    "model_name": _text("model_name"),
    "sources": lambda m: (
        ", ".join(str(s) for s in src)
        if isinstance(src := _get(m, ("provenance", "sources")), list)
        else None
    ),
    "n_clips": _int("n_clips"),
    "n_patients": _int("n_patients"),
    "n_green": _int("class_counts", "GREEN"),
    "n_yellow": _int("class_counts", "YELLOW"),
    "n_red": _int("class_counts", "RED"),
    "test_red_patients": _int("sufficiency_gate", "test_red_patients"),
    "dataset_red_patients": _int("sufficiency_gate", "dataset_red_patients"),
    "red_patient_gate": _int("sufficiency_gate", "threshold"),
    "tier": _text("sufficiency_gate", "tier"),
    "decision_rule": _text("decision_rule"),
    "tau": _point("tau_red"),
    "macro_auc": _ci("bootstrap_ci", "macro_auc"),
    "micro_auc": _ci("bootstrap_ci", "micro_auc"),
    "auc_green": _ci("bootstrap_ci", "auc.GREEN"),
    "auc_yellow": _ci("bootstrap_ci", "auc.YELLOW"),
    "auc_red": _ci("bootstrap_ci", "auc.RED"),
    "red_auc_delong": lambda m: fmt_ci(
        {
            "point": _get(m, ("red_auc_delong", "auc")),
            "lo": _get(m, ("red_auc_delong", "lo")),
            "hi": _get(m, ("red_auc_delong", "hi")),
        }
    ),
    "pr_auc_red": _point("discrimination", "pr_auc", "RED"),
    "accuracy": _point("classification", "accuracy"),
    "balanced_accuracy": _point("classification", "balanced_accuracy"),
    "macro_f1": _point("classification", "macro_f1"),
    "mcc": _point("classification", "mcc"),
    "qwk": _point("classification", "quadratic_kappa"),
    "red_sensitivity": _point("per_class", "RED", "sensitivity"),
    "red_sensitivity_wilson": _wilson,
    "red_specificity": _point("per_class", "RED", "specificity"),
    "red_ppv": _point("per_class", "RED", "ppv"),
    "red_npv": _point("per_class", "RED", "npv"),
    "under_triage_rate": _point("triage_errors", "under_triage_rate"),
    "over_triage_rate": _point("triage_errors", "over_triage_rate"),
    "critical_under_triage_rate": _point("triage_errors", "critical_under_triage_rate"),
    "red_as_green_rate": _point("triage_errors", "red_as_green_rate"),
    "ece": _point("calibration", "ece"),
    "ece_uncalibrated": _point("calibration_uncalibrated", "ece"),
    "brier": _point("calibration", "brier"),
    "brier_uncalibrated": _point("calibration_uncalibrated", "brier"),
    "sens_at_spec80": _point("red_operating_points", "sensitivity_at_specificity_0.80"),
    "alerts_per_hour": _point("alert_burden", "alerts_per_hour", digits=2),
    "alerts_per_day": _point("alert_burden", "alerts_per_day", digits=1),
    "alert_rate": _point("alert_burden", "alert_rate"),
    "target_macro_auc_status": _text("targets", "macro_auc", "status"),
    "target_red_sensitivity_status": _text("targets", "red_sensitivity", "status"),
    "target_ece_status": _text("targets", "ece", "status"),
    "nurse_n": _int("nurse_baseline", "n"),
    "nurse_accuracy": _point("nurse_baseline", "nurse_accuracy"),
    "nurse_red_auc": _point("nurse_baseline", "delong_red_model_vs_nurse", "auc_b"),
    "nurse_delong_p": _point("nurse_baseline", "delong_red_model_vs_nurse", "p_value", digits=4),
    "nurse_macro_auc_diff": lambda m: fmt_ci(
        {
            "point": _get(m, ("nurse_baseline", "macro_auc_diff_model_minus_nurse", "diff")),
            "lo": _get(m, ("nurse_baseline", "macro_auc_diff_model_minus_nurse", "lo")),
            "hi": _get(m, ("nurse_baseline", "macro_auc_diff_model_minus_nurse", "hi")),
        }
    ),
}


# --------------------------------------------------------------------------- LaTeX text
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_TEX_UNICODE = {
    "—": "---",
    "–": "--",
    "≥": r"$\geq$",
    "≤": r"$\leq$",
    "τ": r"$\tau$",
    "×": r"$\times$",
    "±": r"$\pm$",
    "→": r"$\rightarrow$",
    "²": r"$^2$",
    "≈": r"$\approx$",
}


def tex_escape(text: str) -> str:
    """Escape for pdfLaTeX. Unknown non-ASCII raises, so nothing is silently dropped from a result."""
    out = []
    for ch in str(text):
        if ch in _TEX_SPECIAL:
            out.append(_TEX_SPECIAL[ch])
        elif ch in _TEX_UNICODE:
            out.append(_TEX_UNICODE[ch])
        elif ord(ch) > 127:
            raise ValueError(f"no LaTeX mapping for character {ch!r} in {text!r}")
        else:
            out.append(ch)
    return "".join(out)


def tabular(header: list[str], rows: list[list[str | None]], align: str | None = None) -> str:
    """A booktabs tabular; cells are escaped here; a missing cell prints as a dash."""
    align = align or ("l" + "r" * (len(header) - 1))
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(tex_escape(h) for h in header) + r" \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(" & ".join("--" if c is None else tex_escape(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- loading
@dataclass(frozen=True)
class ModelReport:
    name: str
    metrics: dict[str, Any]  # the ``metrics`` object of metrics.json
    report_dir: Path
    sha256: str

    @property
    def sources(self) -> list[str]:
        src = _get(self.metrics, ("provenance", "sources"))
        return [str(s) for s in src] if isinstance(src, list) else ["unknown"]

    @property
    def is_research(self) -> bool:
        return bool(_get(self.metrics, ("provenance", "is_research")))


def load_reports(reports_dir: Path | str) -> tuple[str, dict[str, ModelReport]]:
    """Read an ``evaluate_runs`` output folder. Returns (reference model, reports by model name)."""
    root = Path(reports_dir)
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"{summary_path} not found: pass the --out folder of scripts/evaluate.py")
    summary = json.loads(summary_path.read_text())
    models = summary.get("models") or {}
    if not models:
        raise ValueError(f"{summary_path} lists no models")
    reports: dict[str, ModelReport] = {}
    for name in models:
        mpath = root / name / "metrics.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"{mpath} missing (listed in summary.json)")
        raw = mpath.read_bytes()
        reports[name] = ModelReport(
            name=name,
            metrics=json.loads(raw)["metrics"],
            report_dir=mpath.parent,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
    ref = str(summary.get("reference") or next(iter(reports)))
    if ref not in reports:
        raise ValueError(f"reference model {ref!r} has no report")
    return ref, reports


def check_provenance(reports: Mapping[str, ModelReport], research: bool) -> list[str]:
    """Return the single source set of all reports, or raise ``ProvenanceError`` (ADR-004, ADR-058)."""
    source_sets = {tuple(r.sources) for r in reports.values()}
    if len(source_sets) != 1:
        raise ProvenanceError(f"reports mix data sources {sorted(source_sets)}; export one source at a time")
    sources = list(next(iter(source_sets)))
    all_research = all(r.is_research for r in reports.values())
    if research and not all_research:
        raise ProvenanceError(
            f"--research export refused: test data sources are {sources}, not PAHS only. "
            "Export without --research; the report will carry the pipeline-test watermark."
        )
    if not research and any(r.is_research for r in reports.values()):
        raise ProvenanceError("these are PAHS (research) reports: export them with --research")
    return sources


# --------------------------------------------------------------------------- tables
def _model_comparison(reports: Mapping[str, ModelReport]) -> str:
    keys = [
        ("Model", "model_name"),
        ("Macro AUC [95% CI]", "macro_auc"),
        ("RED AUC [95% CI]", "auc_red"),
        ("RED sens.", "red_sensitivity"),
        ("RED spec.", "red_specificity"),
        ("ECE", "ece"),
        ("QWK", "qwk"),
        ("tau", "tau"),
    ]
    rows = [[RESULT_KEYS[k](r.metrics) for _, k in keys] for r in reports.values()]
    return tabular([h for h, _ in keys], rows, "l" + "c" * (len(keys) - 1))


def _per_class(m: Mapping[str, Any]) -> str:
    cols = [("Sensitivity", "sensitivity"), ("Specificity", "specificity"), ("PPV", "ppv"), ("NPV", "npv"),
            ("F1", "f1")]  # fmt: skip
    rows: list[list[str | None]] = []
    for c in CLASS_NAMES:
        row: list[str | None] = [c]
        row += [fmt_num(_get(m, ("per_class", c, k))) for _, k in cols]
        row.append(fmt_int(_get(m, ("per_class", c, "support"))))
        rows.append(row)
    return tabular(["Class"] + [h for h, _ in cols] + ["n"], rows)


def _confusion(m: Mapping[str, Any]) -> str | None:
    cm = _get(m, ("confusion_matrix",))
    if not isinstance(cm, list) or len(cm) != len(CLASS_NAMES):
        return None
    rows: list[list[str | None]] = [
        [f"true {c}", *(fmt_int(v) for v in cm[i])] for i, c in enumerate(CLASS_NAMES)
    ]
    return tabular(["", *[f"pred {c}" for c in CLASS_NAMES]], rows)


def _targets(m: Mapping[str, Any]) -> str | None:
    t = _get(m, ("targets",))
    if not isinstance(t, Mapping) or not t:
        return None
    rows: list[list[str | None]] = []
    for name, v in t.items():
        if not isinstance(v, Mapping):
            continue
        rows.append([name, fmt_num(v.get("target"), 2), fmt_ci(v), str(v.get("ci_method", "")) or None,
                     str(v.get("status")) if v.get("status") is not None else None])  # fmt: skip
    return tabular(["Target", "Value", "Estimate [95% CI]", "CI method", "Status"], rows, "lrlll")


def _triage_errors(m: Mapping[str, Any]) -> str | None:
    keys = [("Under-triage rate", "under_triage_rate"), ("Over-triage rate", "over_triage_rate"),
            ("Critical under-triage (RED not flagged)", "critical_under_triage_rate"),
            ("RED predicted GREEN", "red_as_green_rate"), ("Quadratic-weighted kappa", "qwk")]  # fmt: skip
    rows: list[list[str | None]] = [[h, RESULT_KEYS[k](m)] for h, k in keys]
    if all(r[1] is None for r in rows):
        return None
    return tabular(["Measure", "Value"], rows)


def _latency(lat: Mapping[str, Any]) -> str:
    stages = _get(lat, ("stage_ms",)) or {}
    rows: list[list[str | None]] = [
        [str(s), fmt_num(v.get("p50"), 1), fmt_num(v.get("p95"), 1), fmt_int(v.get("n"))]
        for s, v in stages.items()
        if isinstance(v, Mapping)
    ]
    return tabular(["Stage", "p50 (ms)", "p95 (ms)", "n"], rows)


LATENCY_KEYS = ("device", "platform", "clips", "prepare_total_p95", "total_p95", "peak_rss_mb", "target")


def latency_values(lat: Mapping[str, Any]) -> dict[str, str]:
    """Context for the latency table: where it was measured matters as much as the numbers."""
    stages = _get(lat, ("stage_ms",)) or {}
    total = next((s for s in ("total", "end_to_end") if s in stages), None)
    vals: dict[str, str | None] = {
        "device": _text("engine", "device")(lat),
        "platform": _text("machine", "platform")(lat),
        "clips": _text("clips", "kind")(lat),
        "prepare_total_p95": _point("stage_ms", "prepare_total", "p95", digits=1)(lat),
        "total_p95": _point("stage_ms", total, "p95", digits=1)(lat) if total else None,
        "peak_rss_mb": _point("peak_rss_mb", digits=0)(lat),
        "target": _text("target")(lat),
    }
    return {k: v for k, v in vals.items() if v is not None}


def _csv_table(path: Path, columns: list[tuple[str, str]], digits: int = 3) -> str | None:
    """A table from one of the evaluation's CSVs (numbers re-formatted, text escaped)."""
    if not path.is_file():
        return None
    with path.open(newline="") as fh:
        records = list(csv.DictReader(fh))
    if not records:
        return None
    rows: list[list[str | None]] = []
    for rec in records:
        row: list[str | None] = []
        for _, col in columns:
            raw = (rec.get(col) or "").strip()
            try:
                f = float(raw)
            except ValueError:
                row.append(raw or None)
                continue
            if math.isnan(f):
                row.append(None)
            elif col.startswith("n") and f.is_integer():
                row.append(str(int(f)))
            else:
                row.append(f"{f:.{digits}f}")
        rows.append(row)
    return tabular([h for h, _ in columns], rows, "ll" + "r" * (len(columns) - 2))


SUBGROUP_COLUMNS = [("Subgroup", "subgroup"), ("Value", "value"), ("Patients", "n_patients"),
                    ("RED", "n_red"), ("Macro AUC", "macro_auc"), ("RED sens.", "red_sensitivity"),
                    ("RED spec.", "red_specificity"), ("Flag", "flag")]  # fmt: skip
ACTIVITY_COLUMNS = [("Activity", "activity_tag"), ("Clips", "n"), ("Error rate", "error_rate"),
                    ("Under-triage", "under_triage_rate")]  # fmt: skip


# --------------------------------------------------------------------------- export
def _prepare_out(out: Path) -> None:
    """Replace a previous export only; never delete a folder this exporter did not write."""
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).is_file():
            raise FileExistsError(f"{out} is not empty and holds no {MARKER}: refusing to overwrite it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def export_report(
    reports_dir: Path | str,
    out_dir: Path | str,
    *,
    research: bool,
    latency_json: Path | str | None = None,
    git: str = "unknown",
) -> dict[str, Any]:
    """Write ``results.tex``, tables, figures and ``export.json`` for the LaTeX report."""
    ref, reports = load_reports(reports_dir)
    sources = check_provenance(reports, research)  # before anything is written
    out = Path(out_dir)
    _prepare_out(out)
    (out / "tables").mkdir()

    lines = [
        "% Generated by scripts/export_report.py. Do not edit: re-export instead (ADR-058).",
        r"\pipelinetestfalse" if research else r"\pipelinetesttrue",
        rf"\setresult{{export/sources}}{{{tex_escape(', '.join(sources))}}}",
        rf"\setresult{{export/reference}}{{{tex_escape(ref)}}}",
        rf"\setresult{{export/git}}{{{tex_escape(git)}}}",
        rf"\setresult{{export/created}}{{{tex_escape(datetime.now().isoformat(timespec='seconds'))}}}",
    ]
    written: dict[str, list[str]] = {}
    for name, rep in reports.items():
        aliases = [name, REF] if name == ref else [name]
        keys: list[str] = []
        for key, fn in RESULT_KEYS.items():
            value = fn(rep.metrics)
            if value is None:
                continue  # the report shows "[not yet measured]"
            keys.append(key)
            for alias in aliases:
                lines.append(rf"\setresult{{{alias}/{key}}}{{{tex_escape(value)}}}")
        written[name] = keys
        for alias in aliases:
            fig_out = out / "figures" / alias
            fig_out.mkdir(parents=True, exist_ok=True)
            for fig in FIGURE_NAMES:
                src = rep.report_dir / "figures" / f"{fig}.png"
                if src.is_file():
                    shutil.copy2(src, fig_out / src.name)
    (out / "results.tex").write_text("\n".join(lines) + "\n")

    m_ref = reports[ref].metrics
    tables: dict[str, str | None] = {
        "model_comparison": _model_comparison(reports),
        "ref_per_class": _per_class(m_ref),
        "ref_confusion": _confusion(m_ref),
        "ref_targets": _targets(m_ref),
        "ref_triage_errors": _triage_errors(m_ref),
        "ref_subgroups": _csv_table(reports[ref].report_dir / "tables" / "subgroups.csv", SUBGROUP_COLUMNS),
        "ref_errors_by_activity": _csv_table(
            reports[ref].report_dir / "tables" / "errors_by_activity.csv", ACTIVITY_COLUMNS
        ),
    }
    latency_src = None
    if latency_json is not None:
        latency_src = Path(latency_json)
        lat = json.loads(latency_src.read_text())
        tables["latency"] = _latency(lat)
        for key, value in latency_values(lat).items():
            lines.append(rf"\setresult{{latency/{key}}}{{{tex_escape(value)}}}")
        (out / "results.tex").write_text("\n".join(lines) + "\n")
    for tname, body in tables.items():
        if body is not None:
            (out / "tables" / f"{tname}.tex").write_text(body)

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "mode": "research" if research else "pipeline_test",
        "sources": sources,
        "reference": ref,
        "reports_dir": str(Path(reports_dir).resolve()),
        "metrics_sha256": {n: r.sha256 for n, r in reports.items()},
        "keys_written": written,
        "tables": sorted(t for t, b in tables.items() if b is not None),
        "latency_json": str(latency_src.resolve()) if latency_src else None,
    }
    (out / MARKER).write_text(json.dumps(manifest, indent=2))
    return manifest


# --------------------------------------------------------------------------- ADR appendix
_ADR_HEADING = re.compile(r"^## (ADR-\d{3}) (.+?)\s*$", re.MULTILINE)


def adr_appendix(design_decisions_md: str) -> str:
    """Appendix A of the report: every ADR number and title, generated from docs/design_decisions.md."""
    rows = []
    for num, title in _ADR_HEADING.findall(design_decisions_md):
        title = re.sub(r"`([^`]*)`", r"\1", title)
        rows.append(f"{num} & {tex_escape(title)} \\\\")
    return "\n".join(
        [
            "% Generated by scripts/make_adr_appendix.py from docs/design_decisions.md. Do not edit.",
            r"\chapter{Design Decisions}\label{app:adr}",
            "Each decision is recorded in \\code{docs/design_decisions.md} as context, decision, reason and",
            "consequences. Departures from the proposal are among them.",
            "",
            r"\begin{longtable}{lp{0.78\linewidth}}",
            r"\toprule ADR & Decision \\ \midrule \endhead",
            *rows,
            r"\bottomrule",
            r"\end{longtable}",
            "",
        ]
    )
