"""One call → every metric, CI, figure and table, written as a reproducible report.

    result = evaluate(y_true, probs, meta, EvalConfig(tau_red=0.3))
    write_report(result, out_dir)          # metrics.json, tables/*.csv, figures/*.png, report.md, report.html

Provenance guard (ADR-004): if the test data is not 100 % ``source == "pahs"``, every
figure and the report carry the watermark "PIPELINE TEST — NOT RESEARCH RESULTS", and
``research=True`` raises :class:`ProvenanceError`.
"""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.core.types import CLASS_NAMES, NUM_CLASSES, RED, DataSource, TriageClass
from triage.evaluation import plots
from triage.evaluation.bootstrap import bootstrap_ci, wilson_ci
from triage.evaluation.calibration_metrics import calibration_report
from triage.evaluation.clinical import (
    alert_burden,
    net_benefit,
    sensitivity_at_alert_rate,
    triage_error_rates,
)
from triage.evaluation.compare import delong_ci, delong_test, paired_bootstrap_diff
from triage.evaluation.errors import error_analysis
from triage.evaluation.metrics import (
    binary_at_threshold,
    check_inputs,
    classification_summary,
    confusion_matrix,
    discrimination,
    per_class_stats,
    predict_labels,
    sensitivity_at_specificity,
    specificity_at_sensitivity,
)
from triage.evaluation.subgroups import subgroup_metrics

WATERMARK = "PIPELINE TEST — NOT RESEARCH RESULTS"

# External reference values. They come from DIFFERENT cohorts, tasks and labels, so they are
# context only, never a paired comparison (ADR-010). They go in their own column, never in
# ``macro_auc``: Ip et al. report a binary admission AUROC, not a 3-class macro AUC.
IP_2024_DOI = "doi:10.1038/s41746-024-01375-3"
LITERATURE: list[dict[str, Any]] = [
    {
        "name": "Ip et al. 2024 — video-only",
        "metric": "AUROC (binary: hospital admission)",
        "value": 0.693,
        "ci": (0.689, 0.696),
        "source": IP_2024_DOI,
        "note": "US ED (Stanford), short phone video after triage, admission target; not same cohort",
    },
    {
        "name": "Ip et al. 2024 — triage clinical data",
        "metric": "AUROC (binary: hospital admission)",
        "value": 0.678,
        "ci": None,
        "source": IP_2024_DOI,
        "note": "US ED (Stanford), triage clinical data only, admission target; not same cohort",
    },
    {
        "name": "Nurse triage ≈0.67 (proposal)",
        "metric": "AUC (unspecified)",
        "value": 0.67,
        "ci": None,
        "source": "uncited in proposal",
        "note": "uncited in proposal, not a nurse benchmark; same-cohort nurse comparison needs the "
        "nurse_triage column",
    },
]


class ProvenanceError(RuntimeError):
    pass


@dataclass
class EvalConfig:
    tau_red: float | None = None  # RED alert threshold (chosen on VALIDATION); None = argmax
    n_bootstrap: int = 1000
    alpha: float = 0.05
    ece_bins: int = 15
    min_subgroup_n: int = 30
    red_patient_gate: int = 300  # proposal: primary targets apply if >= 300 RED patients captured
    targets: dict[str, float] = field(
        default_factory=lambda: {"macro_auc": 0.80, "red_sensitivity": 0.85, "ece": 0.05}
    )
    fixed_specificity: float = 0.80
    fixed_alert_rate: float = 0.10
    dca_max_threshold: float = 0.5
    error_k: int = 10
    seed: int = 0
    make_plots: bool = True


@dataclass
class EvaluationResult:
    model_name: str
    metrics: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    arrays: dict[str, np.ndarray]
    config: EvalConfig
    provenance: dict[str, Any]


def provenance_info(meta: pd.DataFrame | None) -> dict[str, Any]:
    if meta is None or "source" not in meta:
        sources: list[str] = ["unknown"]
    else:
        sources = sorted(str(s) for s in meta["source"].dropna().unique()) or ["unknown"]
    is_research = sources == [DataSource.PAHS.value]
    return {"sources": sources, "is_research": is_research, "watermark": None if is_research else WATERMARK}


def _core_fn(tau: float | None, ece_bins: int):
    """Scalar metrics that get bootstrap CIs."""

    def fn(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
        d = discrimination(y, p)
        yhat = predict_labels(p, tau)
        cs = classification_summary(y, yhat)
        b = binary_at_threshold(y == RED, p[:, RED], tau if tau is not None else 0.5)
        if tau is None:  # argmax rule: report RED stats of the argmax decision
            st = per_class_stats(confusion_matrix(y, yhat))["RED"]
            b = {
                **b,
                "sensitivity": st["sensitivity"],
                "specificity": st["specificity"],
                "ppv": st["ppv"],
                "npv": st["npv"],
            }
        te = triage_error_rates(y, yhat)
        return {
            "macro_auc": d["macro_auc"],
            "micro_auc": d["micro_auc"],
            "auc": d["auc"],
            "pr_auc": d["pr_auc"],
            "red_sensitivity": b["sensitivity"],
            "red_specificity": b["specificity"],
            "red_ppv": b["ppv"],
            "red_npv": b["npv"],
            "macro_f1": cs["macro_f1"],
            "balanced_accuracy": cs["balanced_accuracy"],
            "accuracy": cs["accuracy"],
            "quadratic_kappa": cs["quadratic_kappa"],
            "under_triage_rate": te["under_triage_rate"],
            "over_triage_rate": te["over_triage_rate"],
            "ece": calibration_report(y, p, ece_bins)["ece"],
        }

    return fn


def _target_status(point: float, lo: float, hi: float, target: float, higher_is_better: bool) -> str:
    if not np.isfinite(point):
        return "not estimable"
    meets = point > target if higher_is_better else point < target
    if not meets:
        return "not met"
    bound = lo if higher_is_better else hi
    if np.isfinite(bound) and (bound > target if higher_is_better else bound < target):
        return "met (whole CI)"
    return "point estimate only (CI crosses target)"


def evaluate(
    y_true: Any,
    probs: Any,
    meta: pd.DataFrame | None = None,
    cfg: EvalConfig | None = None,
    *,
    model_name: str = "model",
    research: bool = False,
    probs_uncalibrated: Any | None = None,
    dataset_red_patients: int | None = None,
) -> EvaluationResult:
    cfg = cfg or EvalConfig()
    y, p = check_inputs(y_true, probs)
    if meta is not None:
        meta = meta.reset_index(drop=True)
        if len(meta) != len(y):
            raise ValueError("meta must have one row per prediction")
    prov = provenance_info(meta)
    if research and not prov["is_research"]:
        raise ProvenanceError(
            f"research=True but test data sources are {prov['sources']}; only 'pahs' data can "
            "produce research results (ADR-004)."
        )
    groups = meta["patient_id"].to_numpy() if meta is not None and "patient_id" in meta else None
    tau = cfg.tau_red
    yhat = predict_labels(p, tau)
    cm = confusion_matrix(y, yhat)

    m: dict[str, Any] = {
        "model_name": model_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "provenance": prov,
        "n_clips": int(len(y)),
        "n_patients": int(len(np.unique(groups))) if groups is not None else int(len(y)),
        "class_counts": {n: int((y == k).sum()) for k, n in enumerate(CLASS_NAMES)},
        "decision_rule": "argmax" if tau is None else f"RED if p_RED >= {tau:.4f} else argmax(GREEN, YELLOW)",
        "tau_red": tau,
        "discrimination": discrimination(y, p),
        "classification": classification_summary(y, yhat),
        "per_class": per_class_stats(cm),
        "confusion_matrix": cm.tolist(),
        "triage_errors": triage_error_rates(y, yhat),
        "calibration": calibration_report(y, p, cfg.ece_bins),
    }
    red = y == RED
    if red.any() and (~red).any():
        m["red_operating_points"] = {
            f"sensitivity_at_specificity_{cfg.fixed_specificity:.2f}": sensitivity_at_specificity(
                red, p[:, RED], cfg.fixed_specificity
            ),
            "specificity_at_sensitivity_0.85": specificity_at_sensitivity(red, p[:, RED], 0.85),
            "at_fixed_alert_rate": sensitivity_at_alert_rate(red, p[:, RED], cfg.fixed_alert_rate),
        }
        if red.sum() >= 2 and (~red).sum() >= 2:
            m["red_auc_delong"] = delong_ci(red, p[:, RED], cfg.alpha)
        k_sens = int(((yhat == RED) & red).sum())
        lo, hi = wilson_ci(k_sens, int(red.sum()), cfg.alpha)
        m["red_sensitivity_wilson"] = {"k": k_sens, "n": int(red.sum()), "lo": lo, "hi": hi}
    if probs_uncalibrated is not None:
        _, pu = check_inputs(y, probs_uncalibrated)
        m["calibration_uncalibrated"] = calibration_report(y, pu, cfg.ece_bins)
    m["alert_burden"] = alert_burden(
        yhat == RED, meta["arrival_ts"] if meta is not None and "arrival_ts" in meta else None
    )

    ci = bootstrap_ci(_core_fn(tau, cfg.ece_bins), y, p, groups, cfg.n_bootstrap, cfg.alpha, cfg.seed)
    m["bootstrap_ci"] = ci

    # Targets (proposal): macro AUC > 0.80, RED sensitivity >= 0.85, ECE < 0.05
    # RED sensitivity: the percentile bootstrap collapses when there are few RED patients (3 of 3
    # detected in every resample gives [1, 1]). Its target status uses the wider of the bootstrap and
    # the Wilson interval, so "met (whole CI)" cannot come from a degenerate bootstrap.
    targets = {}
    for key, thr in cfg.targets.items():
        c: dict[str, Any] = dict(ci.get(key, {"point": float("nan"), "lo": float("nan"), "hi": float("nan")}))
        c["ci_method"] = "patient bootstrap"
        if key == "red_sensitivity" and "red_sensitivity_wilson" in m:
            w = m["red_sensitivity_wilson"]
            c["lo"], c["hi"] = min(c["lo"], w["lo"]), max(c["hi"], w["hi"])
            c["ci_method"] = "wider of patient bootstrap and Wilson"
        targets[key] = {
            "target": thr,
            **c,
            "status": _target_status(c["point"], c["lo"], c["hi"], thr, key != "ece"),
        }
    m["targets"] = targets

    # Data sufficiency gate
    n_red_pat = (
        int(meta.loc[red, "patient_id"].nunique())
        if meta is not None and "patient_id" in meta
        else int(red.sum())
    )
    gate: dict[str, Any] = {"test_red_patients": n_red_pat, "threshold": cfg.red_patient_gate}
    if dataset_red_patients is not None:
        gate["dataset_red_patients"] = int(dataset_red_patients)
        gate["tier"] = (
            "primary targets apply"
            if dataset_red_patients >= cfg.red_patient_gate
            else "insufficient RED cases: report as baseline / protocol validation"
        )
    else:
        gate["tier"] = "unknown (pass dataset_red_patients)"
    if n_red_pat:
        s = ci["red_sensitivity"]["point"]
        lo, hi = wilson_ci(int(round(s * red.sum())), int(red.sum()))
        gate["red_sensitivity_ci_halfwidth"] = (hi - lo) / 2
    m["sufficiency_gate"] = gate

    tables: dict[str, pd.DataFrame] = {}
    tables["per_class"] = pd.DataFrame(m["per_class"]).T.reset_index(names="class")
    tables["confusion_matrix"] = pd.DataFrame(
        cm, index=[f"true {c}" for c in CLASS_NAMES], columns=[f"pred {c}" for c in CLASS_NAMES]
    ).reset_index(names="")
    tables["metrics_ci"] = pd.DataFrame([{"metric": k, **v} for k, v in ci.items()])
    tables["targets"] = pd.DataFrame([{"metric": k, **v} for k, v in targets.items()])
    if meta is not None:
        sg = subgroup_metrics(y, p, meta, tau, cfg.min_subgroup_n)
        if len(sg):
            tables["subgroups"] = sg
    for name, df in error_analysis(y, p, meta, tau, cfg.error_k).items():
        tables[f"errors_{name}"] = df
    if red.any():
        th = np.round(np.arange(0.01, cfg.dca_max_threshold + 1e-9, 0.01), 2)
        tables["decision_curve"] = net_benefit(red, p[:, RED], th)
    if meta is not None and "nurse_triage" in meta and meta["nurse_triage"].notna().any():
        m["nurse_baseline"], tables["nurse_vs_model"] = nurse_baseline(y, p, meta, tau, cfg)

    arrays = {"y_true": y, "probs": p, "y_pred": yhat}
    if probs_uncalibrated is not None:
        arrays["probs_uncalibrated"] = np.asarray(probs_uncalibrated, float)
    return EvaluationResult(model_name, m, tables, arrays, cfg, prov)


def nurse_baseline(
    y: np.ndarray, p: np.ndarray, meta: pd.DataFrame, tau: float | None, cfg: EvalConfig
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Same-cohort comparison with the nurse triage category (patients with a nurse label only).

    A nurse category is a hard label, so its "probabilities" are one-hot. Its AUC equals the
    balanced accuracy of the corresponding binary decision.
    """
    mask = meta["nurse_triage"].notna().to_numpy()
    yn = np.array([int(TriageClass.from_name(s)) for s in meta.loc[mask, "nurse_triage"]])
    pn = np.eye(NUM_CLASSES)[yn]
    ys, ps = y[mask], p[mask]
    yhat = predict_labels(ps, tau)
    rows = []
    for name, probs, pred in (("nurse triage", pn, yn), ("model", ps, yhat)):
        d = discrimination(ys, probs)
        te = triage_error_rates(ys, pred)
        st = per_class_stats(confusion_matrix(ys, pred))["RED"]
        rows.append(
            {
                "rater": name,
                "n": int(mask.sum()),
                "macro_auc": d["macro_auc"],
                "red_auc": d["red_auc"],
                "accuracy": float((pred == ys).mean()),
                "red_sensitivity": st["sensitivity"],
                "red_specificity": st["specificity"],
                "under_triage_rate": te["under_triage_rate"],
                "over_triage_rate": te["over_triage_rate"],
            }
        )
    out: dict[str, Any] = {"n": int(mask.sum()), "nurse_accuracy": rows[0]["accuracy"]}
    red = ys == RED
    if red.sum() >= 2 and (~red).sum() >= 2:
        out["delong_red_model_vs_nurse"] = delong_test(red, ps[:, RED], pn[:, RED])
    groups = meta.loc[mask, "patient_id"].to_numpy() if "patient_id" in meta else None
    out["macro_auc_diff_model_minus_nurse"] = paired_bootstrap_diff(
        _core_fn(None, cfg.ece_bins),
        "macro_auc",
        ys,
        ps,
        pn,
        groups,
        min(cfg.n_bootstrap, 500),
        cfg.alpha,
        cfg.seed,
    )
    return out, pd.DataFrame(rows)


def compare_models(
    y_true: Any,
    model_probs: dict[str, Any],
    meta: pd.DataFrame | None = None,
    reference: str | None = None,
    cfg: EvalConfig | None = None,
    taus: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    """Baseline comparison table on the same test clips, with literature rows appended (context only).

    ``taus``: each model's own RED threshold (chosen on *its* validation predictions); models not
    listed use ``cfg.tau_red``. Threshold-based columns (RED sensitivity / specificity) are at that
    model's τ; AUC and the DeLong / paired-bootstrap comparisons are threshold-free."""
    cfg = cfg or EvalConfig()
    taus = taus or {}
    y = np.asarray(y_true, int)
    groups = meta["patient_id"].to_numpy() if meta is not None and "patient_id" in meta else None
    reference = reference or next(iter(model_probs))
    fn_auc = _core_fn(cfg.tau_red, cfg.ece_bins)  # threshold-free keys only (paired AUC difference)
    rows = []
    for name, probs in model_probs.items():
        _, p = check_inputs(y, probs)
        tau = taus.get(name, cfg.tau_red)
        ci = bootstrap_ci(_core_fn(tau, cfg.ece_bins), y, p, groups, cfg.n_bootstrap, cfg.alpha, cfg.seed)
        row: dict[str, Any] = {"model": name, "cohort": "same test set", "tau_red": tau}
        for k in ("macro_auc", "red_sensitivity", "red_specificity", "ece"):
            row[k] = ci[k]["point"]
            row[f"{k}_ci"] = f"[{ci[k]['lo']:.3f}, {ci[k]['hi']:.3f}]"
        row["red_auc"] = ci["auc.RED"]["point"]
        red = y == RED
        if name != reference and red.sum() >= 2 and (~red).sum() >= 2:
            row["delong_p_vs_ref"] = delong_test(red, np.asarray(model_probs[reference])[:, RED], p[:, RED])[
                "p_value"
            ]
            row["macro_auc_diff_vs_ref"] = paired_bootstrap_diff(
                fn_auc,
                "macro_auc",
                y,
                np.asarray(model_probs[reference]),
                p,
                groups,
                min(cfg.n_bootstrap, 500),
                cfg.alpha,
                cfg.seed,
            )["diff"]
        rows.append(row)
    for lit in LITERATURE:
        lit_ci = f" [{lit['ci'][0]:.3f}, {lit['ci'][1]:.3f}]" if lit["ci"] else ""
        rows.append(
            {
                "model": lit["name"],
                "cohort": "literature (" + lit["note"] + ")",
                "reported_metric": lit["metric"],
                "reported_value": f"{lit['value']:.3f}{lit_ci}",
                "source": lit["source"],
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- rendering
def _fmt(v: Any) -> str:
    if isinstance(v, float | np.floating):
        return "—" if not np.isfinite(v) else f"{v:.3f}"
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return "—"
    return str(v)


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v).replace("|", "/") for v in r.tolist()) + " |")
    return "\n".join(lines)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp | datetime):
        return o.isoformat()
    return str(o)


def _clean_nan(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_nan(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def make_figures(res: EvaluationResult, fig_dir: Path) -> dict[str, Path]:
    y, p = res.arrays["y_true"], res.arrays["probs"]
    wm = res.provenance["watermark"]
    figs = {
        "roc": plots.plot_roc(y, p, fig_dir / "roc.png", wm),
        "pr": plots.plot_pr(y, p, fig_dir / "pr.png", wm),
        "confusion": plots.plot_confusion(
            np.array(res.metrics["confusion_matrix"]), fig_dir / "confusion.png", wm
        ),
    }
    curves = {"calibrated" if "probs_uncalibrated" in res.arrays else "model": (p.max(1), p.argmax(1) == y)}
    if "probs_uncalibrated" in res.arrays:
        pu = res.arrays["probs_uncalibrated"]
        curves = {"uncalibrated": (pu.max(1), pu.argmax(1) == y), **curves}
    figs["reliability"] = plots.plot_reliability(curves, fig_dir / "reliability.png", 10, wm)
    if "decision_curve" in res.tables:
        figs["decision_curve"] = plots.plot_decision_curve(
            res.tables["decision_curve"], fig_dir / "decision_curve.png", wm
        )
    figs["red_scores"] = plots.plot_red_score_distribution(
        y, p[:, RED], res.metrics["tau_red"], fig_dir / "red_scores.png", wm
    )
    return figs


def _summary_lines(m: dict[str, Any]) -> list[str]:
    ci = m["bootstrap_ci"]

    def c(k: str) -> str:
        v = ci[k]
        return f"{_fmt(v['point'])} (95% CI {_fmt(v['lo'])}–{_fmt(v['hi'])})"

    w = m.get("red_sensitivity_wilson")
    wilson = f", Wilson CI {_fmt(w['lo'])}–{_fmt(w['hi'])} ({w['k']}/{w['n']} RED)" if w else ""
    return [
        f"- Clips: {m['n_clips']}, patients: {m['n_patients']}, class counts: {m['class_counts']}",
        f"- Decision rule: {m['decision_rule']}",
        f"- Macro AUC (OvR): {c('macro_auc')}",
        f"- RED-vs-rest AUC: {c('auc.RED')}",
        f"- RED sensitivity: {c('red_sensitivity')}{wilson}; specificity: {c('red_specificity')}",
        f"- Under-triage rate: {c('under_triage_rate')}; over-triage rate: {c('over_triage_rate')}",
        f"- ECE (top-label, {m['calibration']['n_bins']} bins): {c('ece')}; "
        f"Brier: {_fmt(m['calibration']['brier'])}",
        f"- Quadratic-weighted κ: {c('quadratic_kappa')}",
    ]


def write_report(
    res: EvaluationResult,
    out_dir: Path | str,
    title: str | None = None,
    extra_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    m = res.metrics
    tables = {**res.tables, **(extra_tables or {})}
    paths: dict[str, Path] = {}
    payload = {"metrics": m, "eval_config": asdict(res.config)}
    (out / "metrics.json").write_text(
        json.dumps(_clean_nan(json.loads(json.dumps(payload, default=_json_default))), indent=2)
    )
    paths["metrics"] = out / "metrics.json"
    for name, df in tables.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
    pred = pd.DataFrame(res.arrays["probs"], columns=[f"p_{c.lower()}" for c in CLASS_NAMES])
    pred.insert(0, "y_true", [CLASS_NAMES[i] for i in res.arrays["y_true"]])
    pred.insert(1, "y_pred", [CLASS_NAMES[i] for i in res.arrays["y_pred"]])
    pred.to_csv(out / "predictions.csv", index=False)
    figs = make_figures(res, out / "figures") if res.config.make_plots else {}

    wm = res.provenance["watermark"]
    title = title or f"Evaluation report — {res.model_name}"
    sections: list[tuple[str, list[tuple[str, Any]]]] = []
    head: list[tuple[str, Any]] = []
    if wm:
        head.append(
            (
                "warn",
                f"{wm}. Test data sources: {res.provenance['sources']}. These numbers check that "
                "the pipeline works; they say nothing about clinical performance.",
            )
        )
    head.append(("p", "\n".join(_summary_lines(m))))
    sections.append(("Summary", head))
    sections.append(
        (
            "Targets (proposal)",
            [
                ("table", tables["targets"]),
                ("p", "Status: 'met (whole CI)' only if the entire 95% CI clears the target."),
            ],
        )
    )
    g = m["sufficiency_gate"]
    sections.append(("Data sufficiency gate", [("p", "\n".join(f"- {k}: {_fmt(v)}" for k, v in g.items()))]))
    sections.append(
        (
            "Discrimination",
            [("img", figs.get("roc")), ("img", figs.get("pr")), ("table", tables["per_class"])],
        )
    )
    sections.append(
        (
            "Confusion matrix and triage errors",
            [
                ("img", figs.get("confusion")),
                ("table", tables["confusion_matrix"]),
                ("p", "\n".join(f"- {k}: {_fmt(v)}" for k, v in m["triage_errors"].items())),
            ],
        )
    )
    cal = m["calibration"]
    cal_txt = [
        f"- ECE {_fmt(cal['ece'])}, adaptive ECE {_fmt(cal['ece_adaptive'])}, MCE {_fmt(cal['mce'])}, "
        f"Brier {_fmt(cal['brier'])}, NLL {_fmt(cal['nll'])}",
        f"- Class-wise ECE: { {k: round(v, 4) for k, v in cal['ece_classwise'].items()} }",
    ]
    if "calibration_uncalibrated" in m:
        cal_txt.append(
            f"- Before temperature scaling: ECE {_fmt(m['calibration_uncalibrated']['ece'])}, "
            f"NLL {_fmt(m['calibration_uncalibrated']['nll'])}"
        )
    sections.append(("Calibration", [("img", figs.get("reliability")), ("p", "\n".join(cal_txt))]))
    red_blocks: list[tuple[str, Any]] = [("img", figs.get("red_scores"))]
    if "red_operating_points" in m:
        red_blocks.append(
            (
                "p",
                "```\n"
                + json.dumps(_clean_nan(m["red_operating_points"]), indent=1, default=_json_default)
                + "\n```",
            )
        )
    red_blocks.append(("p", "\n".join(f"- {k}: {_fmt(v)}" for k, v in m["alert_burden"].items())))
    if "decision_curve" in tables:
        red_blocks.append(("img", figs.get("decision_curve")))
    sections.append(("RED alert operating point, alert burden, decision curve", red_blocks))
    sections.append(("All metrics with patient-level bootstrap 95% CIs", [("table", tables["metrics_ci"])]))
    if "nurse_vs_model" in tables:
        sections.append(
            (
                "Same-cohort comparison with nurse triage",
                [
                    ("table", tables["nurse_vs_model"]),
                    (
                        "p",
                        "```\n"
                        + json.dumps(_clean_nan(m["nurse_baseline"]), indent=1, default=_json_default)
                        + "\n```",
                    ),
                ],
            )
        )
    for name in ("model_comparison",):
        if name in tables:
            sections.append(
                (
                    "Baseline comparison",
                    [
                        ("table", tables[name]),
                        (
                            "p",
                            "Literature rows come from other cohorts and tasks; "
                            "they are context, not a paired comparison.",
                        ),
                    ],
                )
            )
    if "subgroups" in tables:
        sections.append(("Subgroup analysis", [("table", tables["subgroups"])]))
    err = [
        ("h3", "Missed RED (lowest p_RED first)"),
        ("table", tables["errors_missed_red"]),
        ("h3", "False RED alerts (highest p_RED first)"),
        ("table", tables["errors_false_alerts"]),
    ]
    if "errors_by_activity" in tables:
        err += [("h3", "Error rate by activity"), ("table", tables["errors_by_activity"])]
    sections.append(("Error analysis", err))
    sections.append(
        (
            "Reproducibility",
            [("p", f"- Evaluation config: `{json.dumps(asdict(res.config))}`\n- Generated: {m['created']}")],
        )
    )

    md = [f"# {title}", ""]
    for sec, blocks in sections:
        md += [f"## {sec}", ""]
        for kind, val in blocks:
            if val is None:
                continue
            if kind == "warn":
                md += [f"> **⚠ {val}**", ""]
            elif kind == "p":
                md += [val, ""]
            elif kind == "h3":
                md += [f"### {val}", ""]
            elif kind == "table":
                md += [df_to_markdown(val) if len(val) else "_none_", ""]
            elif kind == "img":
                md += [f"![{Path(val).stem}](figures/{Path(val).name})", ""]
    (out / "report.md").write_text("\n".join(md))
    paths["report_md"] = out / "report.md"
    (out / "report.html").write_text(_render_html(title, sections))
    paths["report_html"] = out / "report.html"
    paths.update({f"fig_{k}": v for k, v in figs.items()})
    return paths


def _render_html(title: str, sections: list[tuple[str, list[tuple[str, Any]]]]) -> str:
    css = """body{font:14px/1.5 system-ui,sans-serif;max-width:1050px;margin:2rem auto;color:#191919;
padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.15rem;border-bottom:1px solid #e6e6e6;padding-bottom:.2rem;margin-top:2rem}
table{border-collapse:collapse;font-size:12px;margin:.5rem 0;display:block;overflow-x:auto}
td,th{border:1px solid #e6e6e6;padding:3px 7px;text-align:right}th{background:#f6f6f6}
.warn{background:#fdecec;border-left:4px solid #dc3c3d;padding:.6rem 1rem;font-weight:600}
img{max-width:48%;margin:.3rem;vertical-align:top}pre{background:#f6f6f6;padding:.5rem;overflow-x:auto;font-size:12px}"""
    parts = [
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{css}</style></head><body><h1>{html.escape(title)}</h1>"
    ]
    for sec, blocks in sections:
        parts.append(f"<h2>{html.escape(sec)}</h2>")
        for kind, val in blocks:
            if val is None:
                continue
            if kind == "warn":
                parts.append(f"<div class='warn'>⚠ {html.escape(val)}</div>")
            elif kind == "h3":
                parts.append(f"<h3>{html.escape(val)}</h3>")
            elif kind == "p":
                if val.startswith("```"):
                    parts.append(f"<pre>{html.escape(val.strip('`').strip())}</pre>")
                else:
                    items = [ln[2:] for ln in val.splitlines() if ln.startswith("- ")]
                    if items:
                        parts.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>")
                    else:
                        parts.append(f"<p>{html.escape(val)}</p>")
            elif kind == "table":
                parts.append(
                    val.to_html(index=False, na_rep="—", float_format=lambda x: f"{x:.3f}")
                    if len(val)
                    else "<p><i>none</i></p>"
                )
            elif kind == "img":
                b64 = base64.b64encode(Path(val).read_bytes()).decode()
                parts.append(f"<img alt='{Path(val).stem}' src='data:image/png;base64,{b64}'>")
    parts.append("</body></html>")
    return "".join(parts)
