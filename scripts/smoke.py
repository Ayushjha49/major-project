"""One command, whole pipeline, synthetic data: ``make smoke`` (ADR-036).

    uv run python scripts/smoke.py                              # configs/smoke/default.yaml
    uv run python scripts/smoke.py eval_overrides.n_bootstrap=200

Output: outputs/smoke/<timestamp>/ with runs/<model>/ (training + calibration) and
reports/<model>/report.{md,html}, reports/model_comparison.csv, reports/SUMMARY.md.
Every report is watermarked "PIPELINE TEST — NOT RESEARCH RESULTS".
"""

from __future__ import annotations

import argparse

from triage.experiments.smoke import load_smoke_config, run_smoke


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", help="dotted overrides of the smoke config")
    ap.add_argument("--config", default="default", help="name in configs/smoke/")
    args = ap.parse_args()
    res = run_smoke(load_smoke_config(args.config, args.overrides))
    print((res.out_dir / "reports" / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
