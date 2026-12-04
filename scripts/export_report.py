"""Export one test evaluation into the LaTeX report (M14, ADR-058).

    uv run python scripts/export_report.py outputs/eval/final --research   # PAHS reports only
    uv run python scripts/export_report.py outputs/smoke/<ts>/reports   # pipeline test, watermarked
    uv run python scripts/export_report.py <reports> --latency outputs/latency/<ts>/latency.json

<reports> is the --out folder of scripts/evaluate.py (summary.json + <model>/metrics.json). The result
goes to report/generated/ (gitignored), which the report reads; every value it does not find stays
"[not yet measured]" in the PDF. A previous export there is replaced; any other folder is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from triage.core.paths import PROJECT_ROOT, git_revision
from triage.evaluation.latex_export import export_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", type=Path, help="output folder of scripts/evaluate.py")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "report" / "generated")
    ap.add_argument("--research", action="store_true", help="PAHS reports only; anything else is refused")
    ap.add_argument("--latency", type=Path, help="latency.json from scripts/benchmark_latency.py")
    args = ap.parse_args()
    manifest = export_report(
        args.reports, args.out, research=args.research, latency_json=args.latency, git=git_revision()
    )
    print(json.dumps({k: manifest[k] for k in ("mode", "sources", "reference", "tables")}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
