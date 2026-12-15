# Progress report: Video-Based AI Triage (BE Major Project)

LaTeX source of the progress-defence report, in the layout of the proposal-defence report.

## Compile on Overleaf
1. Overleaf → New Project → Upload Project → choose `progress_report.zip`.
2. Menu → Compiler: **pdfLaTeX**. Main document: `main.tex`.
3. Recompile. Overleaf runs BibTeX automatically. If the references show as `[?]`, recompile once more.

This folder has not been compiled yet: there is no TeX installation on the development Mac. Every
citation, `\ref` and brace was checked by a script. If Overleaf reports an error, it is most likely in
the TikZ architecture diagram (`sections/03_methodology.tex`) or the Gantt chart
(`sections/08_remaining_work.tex`).

## Before submission: items for the team
Search the sources for `\teamtodo`. These print in **blue** as `[TEAM: ...]`:
- `figures/tu_logo.png`: upload the TU logo used in the proposal. The title page shows a placeholder
  box until the file exists.
- Ethics application: submission date and current status (sections 1, 7 and 8).
- Lab GPU server: the driver version, which must support CUDA 13 (section 4).
- Target month for each remaining task (Table "Remaining tasks", section 8).

Also check before submission:
- **References.** Only Ip et al. 2024 has been checked against the paper. The other proposal references
  are transcribed as the proposal gave them. Check each one against the publisher.
- **59 % nurse accuracy.** The proposal cites [Yadav & Wagle], a study at Kanti *Children's* Hospital,
  for this figure. This project includes adults only. Check the figure against the paper, or drop it
  (see the comment in `sections/01_introduction.tex`).
- **Department format.** Margins, font and spacing copy the proposal (A4, Times, 1.5 spacing). Adjust
  them in `preamble.tex` if the department's progress-report template differs.

## Where the numbers come from
Every number in the report comes from a run folder in `outputs/` or from a gate entry in
`docs/PROGRESS.md`:

| Report item | Source |
|---|---|
| Test counts (314 Python + 20 dashboard) | `docs/PROGRESS.md`, M12–M14 gates (2026-12-04). **Not re-run for this report.** |
| Synthetic deterioration-scene plot | `outputs/serve_demo/20261207-130116/predictions.csv` |
| Server checks (422/200/409, 18 events, 244.7 MB) | `outputs/serve_demo/20261204-142513/` (via `docs/PROGRESS.md`, M11) |
| Dashboard screenshots | `outputs/dashboard_redesign/20261204/after_polish_1440x900/{1_pending,3_end}.png` |
| Latency table | `outputs/latency/20261204-1254*/latency.md`, `20261204-1256*`, `20261204-1257*` |
| XAI pointing accuracy | `outputs/xai_checks/20261204-115654/pointing.json` |
| ByteTrack check (6,531 boxes, 20 scenarios) | `outputs/segmentation_checks/20261204-122800/` |
| Head-box check | `outputs/head_box_check/20261203-232057/` |
| Smoke run (130 s) | `outputs/smoke/20261204-115843/` |
| Trainable parameters per phase | `docs/PROGRESS.md`, M6 (`outputs/runs/timesformer_pose/20261204-105905`) |

All of these are synthetic or engineering checks. None of them is a model performance result. The
report states this, and every synthetic figure carries the pipeline-test label.
