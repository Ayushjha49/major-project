"""Regenerate report/appendices/a_design_decisions.tex from docs/design_decisions.md (M14).

    uv run python scripts/make_adr_appendix.py

tests/unit/test_report.py fails while the committed appendix differs from the ADR file.
"""

from __future__ import annotations

from triage.core.paths import PROJECT_ROOT
from triage.evaluation.latex_export import adr_appendix

APPENDIX = PROJECT_ROOT / "report" / "appendices" / "a_design_decisions.tex"


def main() -> None:
    APPENDIX.write_text(adr_appendix((PROJECT_ROOT / "docs" / "design_decisions.md").read_text()))
    print(f"wrote {APPENDIX}")


if __name__ == "__main__":
    main()
