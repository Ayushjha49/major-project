# Module: LaTeX report and its exporter (`triage.evaluation.latex_export`, `report/`) (M14)

The final report is a LaTeX document in `report/`. **It holds no typed-in result.** The exporter reads
the one-time test evaluation and writes everything the results need. The report prints a red
**[not yet measured]** wherever no export holds a value (ADR-058).

```
scripts/evaluate.py --out DIR      (test split, once per run, ADR-035)
        │  DIR/summary.json, DIR/<model>/{metrics.json, figures/*.png, tables/*.csv}
        ▼
scripts/export_report.py DIR [--research] [--latency latency.json]
        │  provenance check first (ProvenanceError), then:
        ▼
report/generated/   results.tex  tables/*.tex  figures/<model>/*.png  export.json   (gitignored)
        ▼
make report         latexmk → report/main.pdf   (needs TeX Live; not on the development Mac, ADR-059)
```

## Interface
| Item | What it does |
|---|---|
| `export_report(reports_dir, out_dir, *, research, latency_json=None, git)` | writes the export and returns the `export.json` manifest |
| `load_reports(dir)` | reads `summary.json` and every `<model>/metrics.json` (with SHA-256) → reference name, `ModelReport`s |
| `check_provenance(reports, research)` | one source set for all models; `research=True` needs PAHS only; `research=False` refuses PAHS |
| `RESULT_KEYS` | the only keys the report may use: `key → extractor(metrics)`. Values absent from `metrics.json` (or NaN) are not written |
| `TABLE_NAMES`, `FIGURE_NAMES`, `LATENCY_KEYS` | the tables, figures and latency keys the report may use |
| `tex_escape(text)` | LaTeX special characters and the Unicode symbols the evaluation uses (≥, τ, —); any other non-ASCII raises |
| `adr_appendix(md)` | Appendix A from `docs/design_decisions.md` (`scripts/make_adr_appendix.py`) |

### LaTeX side (`report/preamble.tex`)
| Macro | Meaning |
|---|---|
| `\setresult{<model>/<key>}{value}` | written by the exporter only |
| `\result{ref/<key>}` | the value, or **[not yet measured]**. `ref` = reference model of the evaluation; `export/…` = sources, git, created, reference; `latency/…` = latency context |
| `\resulttable{<name>}{caption}{label}` | `generated/tables/<name>.tex`, or a framed placeholder |
| `\resultfigure{ref/<figure>}{caption}{label}` | `generated/figures/ref/<figure>.png`, or a framed placeholder |
| `\ifpipelinetest` | set by a non-PAHS export: watermark in every page header, the title page and the results chapter |
| `\ifresultsexported` | an export exists; the abstract, results and conclusion switch their wording |
| `\teamtodo{…}` | blue marker for content only the team can write |
| `\TargetMacroAUC` etc. | pre-specified targets; a test keeps them equal to `configs/eval/default.yaml` |

## Report structure
Front matter (title, declaration, approval, acknowledgement, abstract, abbreviations). Then the
chapters:
1. introduction
2. literature review (the team's, from the proposal)
3. related theory
4. methodology
5. system design
6. results (macros only)
7. discussion
8. conclusion

Then the bibliography, Appendix A (ADRs, generated), Appendix B (reproducibility) and Appendix C
(ethics and privacy).

What is written now: everything that describes the system and the protocol, taken from the docs and
ADRs. What is not: results (macros), the team's own parts (`\teamtodo`), and the interpretation of
real results.

## Tests (`tests/unit/test_report.py`)
* Exporter on real `evaluate()` output:
  * values equal the metrics they come from;
  * the watermark flag is set;
  * every `RESULT_KEYS` entry is found in a full evaluation;
  * missing or NaN values are not written;
  * research mode refuses synthetic data before writing anything;
  * a plain export refuses PAHS reports;
  * mixed sources are refused;
  * a folder the exporter did not write is never deleted, and a re-export removes stale files;
  * latency export and escaping work.
* Static report checks (ADR-059):
  * every `\input` resolves and every file is used;
  * citations exist in `references.bib`;
  * braces and environments balance;
  * only exported keys, tables and figures are used;
  * **no decimal number in the results chapter**;
  * targets equal the eval config;
  * Appendix A is current.
* Docs:
  * every `triage` package has a module doc;
  * every cited ADR exists and the numbering is contiguous;
  * the defence guide has a section for every milestone.

## Limitations
* The PDF has not been built (no TeX on the Mac). The static checks cannot catch an undefined macro or a
  missing package. Run `make report` on a machine with TeX Live before relying on the PDF.
* Explanation figures and the error gallery are not exported. They need face-blurred PAHS frames first
  (ADR-038).
* Bibliography: only Ip et al. 2024 is verified. Check the other entries before submission.
* Margins, fonts and title page are defaults, not the confirmed department template (`preamble.tex`).
