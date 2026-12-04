# Report (LaTeX)

The BE major project report. **No result is typed into these files** (ADR-058): every number, table
and figure comes from `scripts/export_report.py`, which writes `generated/` (gitignored) from the
one-time test evaluation. Without an export, every result prints as a red **[not yet measured]**.

```bash
# 1. export a test evaluation (PAHS: --research; anything else is watermarked on every page)
uv run python scripts/export_report.py outputs/eval/final --research --latency outputs/latency/<ts>/latency.json
# 2. build (needs TeX Live with latexmk; not installed on the development Mac, ADR-059)
make report            # -> report/main.pdf
```

| Path | Content |
|---|---|
| `main.tex`, `preamble.tex` | document, packages, result macros, watermark |
| `frontmatter/` | title, declaration, approval, acknowledgement, abstract, abbreviations |
| `chapters/01…08` | introduction, literature, theory, methodology, system design, results, discussion, conclusion |
| `appendices/a_design_decisions.tex` | generated from `docs/design_decisions.md` (`scripts/make_adr_appendix.py`) |
| `references.bib` | only Ip et al. 2024 is verified; check every other entry before submission |
| `generated/` | exporter output; never edit by hand |

Markers in the text:
- `\result{ref/<key>}`, `\resulttable{…}`, `\resultfigure{…}`: values from the export only.
- `\teamtodo{…}` (blue): content only the team can write (names, supervisors, ethics approval,
  the proposal's literature review, interpretation of real results).

`tests/unit/test_report.py` checks the structure on every `make check`: inputs resolve, citations
exist, braces and environments balance, the results chapter has no typed decimals, and every key
the report uses is one the exporter can write.
