"""``make smoke``: the whole research pipeline on synthetic data in one command.

    data (synthetic, generated if missing)
      → for each model: train (train split) → select + calibrate (validation split)
      → one evaluation on the test split for all models (``final_eval``)
      → reports/<model>/report.{md,html} + model_comparison.csv + SUMMARY.md, all watermarked

The model list is ``configs/smoke/default.yaml``: a tiny randomly-initialised fusion model that
exercises the video, fusion, composite-loss and phased-training code paths, the pose MLP, both
classical pose baselines and the prevalence floor. The real TimeSformer is too slow for a CPU
smoke run; it runs through the same code with ``model=timesformer_pose`` (M6 smoke check).

Synthetic data: every number this produces is a pipeline test, never a result (ADR-004, ADR-007).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from triage.core.config import load_config
from triage.core.logging import add_file_handler, get_logger
from triage.core.paths import CONFIG_DIR, OUTPUT_DIR, git_revision
from triage.core.registry import _to_dict

log = get_logger(__name__)


@dataclass
class SmokeResult:
    out_dir: Path
    runs: dict[str, Path]
    summary: dict[str, Any]
    seconds: dict[str, float]


def load_smoke_config(name: str = "default", overrides: list[str] | None = None) -> DictConfig:
    cfg: Any = OmegaConf.load(CONFIG_DIR / "smoke" / f"{name}.yaml")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    assert isinstance(cfg, DictConfig)
    return cfg


def _fmt_ci(d: dict[str, float]) -> str:
    return f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def write_summary(
    out_dir: Path, result: dict[str, Any], seconds: dict[str, float], explained: dict[str, Any] | None = None
) -> Path:
    wm = result["provenance"]
    lines = [f"# Smoke run — {wm or 'research data'}", ""]
    if wm:
        lines += [
            f"> **{wm}.** Synthetic data: these numbers show that the pipeline runs end to end. "
            "They say nothing about clinical performance.",
            "",
        ]
    lines += [
        f"- created: {datetime.now().isoformat(timespec='seconds')}, git {git_revision()}",
        f"- reference model: `{result['reference']}`",
        f"- total time: {sum(seconds.values()):.0f} s "
        f"({', '.join(f'{k} {v:.0f} s' for k, v in seconds.items())})",
        "",
        "| model | macro AUC [95% CI] | RED AUC | RED sens. at τ (k/n, Wilson CI) | RED spec. at τ | "
        "alert rate | ECE (calibrated) | T | τ (val) | τ stable |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in result["models"].items():
        w = m.get("red_sensitivity_wilson") or {}
        sens = (
            f"{m['red_sensitivity']['point']:.3f} ({w['k']}/{w['n']}, [{w['lo']:.3f}, {w['hi']:.3f}])"
            if w
            else _fmt_ci(m["red_sensitivity"])
        )
        lines.append(
            f"| {name} | {_fmt_ci(m['macro_auc'])} | {_fmt_ci(m['red_auc'])} | {sens} | "
            f"{_fmt_ci(m['red_specificity'])} | {m['alert_rate']:.3f} | {_fmt_ci(m['ece'])} | "
            f"{m['temperature']:.3f} | {m['tau']:.4f} | {m['tau_stable']} |"
        )
    first = next(iter(result["models"].values()))
    lines += [
        "",
        f"Data sufficiency: {first['sufficiency_tier']}. The proposal's targets apply only with "
        "≥ 300 RED patients.",
        "A model that gives every clip the same p_RED (prevalence) alerts on "
        "everyone at its τ: sensitivity 1, specificity 0. Read sensitivity together with specificity "
        "and alert rate.",
    ]
    lines += [
        "",
        f"Test set: {first['n_test_clips']} clips, {first['n_test_red']} RED. CIs: patient-level "
        "bootstrap. τ and T were chosen on the validation split; the test split was evaluated once "
        "(see each run's `test_access.json`).",
        "",
        "Reports: " + ", ".join(f"[{n}]({n}/report.html)" for n in result["models"]),
        "",
        "Model comparison (same test clips, DeLong / paired bootstrap): `model_comparison.csv`.",
    ]
    if explained:
        lines += ["", f"Explanations ({next(iter(explained.values()))['split']} clips, `../xai/<model>/`):"]
        for name, s in explained.items():
            what = (
                f"permutation importance ({s['classical']['metric']})"
                if "classical" in s
                else f"{len(s.get('selected', []))} clip sheets"
            )
            sanity = s.get("sanity")
            if sanity:
                last = {r["method"]: r["spearman"] for r in sanity if r["stage"] == sanity[-1]["stage"]}
                what += (
                    "; sanity check, Spearman ρ after randomising up to "
                    + sanity[-1]["stage"]
                    + ": "
                    + ", ".join(f"{k} {v:.2f}" for k, v in last.items())
                )
            lines.append(f"- {name}: {what}")
    path = out_dir / "SUMMARY.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def run_smoke(cfg: DictConfig, out_dir: Path | None = None) -> SmokeResult:
    from triage.data.sources.synthetic import prepare
    from triage.experiments.final_eval import evaluate_runs
    from triage.training.run import run_experiment

    out_dir = out_dir or OUTPUT_DIR / "smoke" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    add_file_handler(out_dir / "smoke.log")
    OmegaConf.save(cfg, out_dir / "smoke_config.yaml")
    seconds: dict[str, float] = {}

    t = time.perf_counter()
    data_over = [str(o) for o in cfg.get("data_overrides", [])]
    data_cfg = load_config(str(cfg.base_experiment), data_over).data
    if str(data_cfg.source) != "synthetic":
        raise ValueError("the smoke pipeline runs on synthetic data only")
    prepare(data_cfg, regenerate=bool(cfg.get("regenerate_data", False)))
    seconds["data"] = time.perf_counter() - t

    runs: dict[str, Path] = {}
    for name, overrides in dict(_to_dict(cfg.models)).items():
        t = time.perf_counter()
        exp = load_config(str(cfg.base_experiment), [*data_over, *[str(o) for o in overrides]])
        log.info("smoke: training %s", name)
        res = run_experiment(exp, run_dir=out_dir / "runs" / name)
        runs[name] = res.run_dir
        seconds[f"train_{name}"] = time.perf_counter() - t

    t = time.perf_counter()
    eval_cfg = load_config(str(cfg.base_experiment), data_over).get("eval")
    if cfg.get("eval_overrides"):
        eval_cfg = OmegaConf.merge(eval_cfg, cfg.eval_overrides)
    summary = evaluate_runs(runs, out_dir / "reports", eval_cfg=eval_cfg, reference=str(cfg.reference))
    seconds["evaluate"] = time.perf_counter() - t

    explained: dict[str, Any] = {}
    xc = cfg.get("explain")
    if xc:
        from triage.experiments.explain import explain_run

        t = time.perf_counter()
        over = OmegaConf.from_dotlist([str(o) for o in xc.get("overrides", [])])
        for name in xc.models:
            res_x = explain_run(
                runs[str(name)], split=str(xc.split), cfg=over, out_dir=out_dir / "xai" / str(name)
            )
            explained[str(name)] = res_x.summary
        seconds["explain"] = time.perf_counter() - t
    write_summary(out_dir / "reports", summary, seconds, explained)
    (out_dir / "smoke.json").write_text(
        json.dumps(
            {
                "runs": {k: str(v) for k, v in runs.items()},
                "seconds": seconds,
                "summary": summary,
                "explained": {k: str(out_dir / "xai" / k) for k in explained},
            },
            indent=2,
            default=str,
        )
    )
    log.info("smoke finished in %.0f s: %s", sum(seconds.values()), out_dir / "reports" / "SUMMARY.md")
    return SmokeResult(out_dir, runs, summary, seconds)
