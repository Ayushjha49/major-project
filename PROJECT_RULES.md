# PROJECT_RULES.md — Video-Based AI Triage (BE Major Project)

CCTV-based RED / YELLOW / GREEN triage **decision support** for the PAHS Emergency Department.
Every alert requires nurse confirmation; never describe the system as autonomous.
Plan: milestones M0–M14 (see `docs/PROGRESS.md`). Architecture: `docs/architecture.md`.

## Research integrity (non-negotiable)
- **Never fabricate or estimate experimental results.** Every number in docs, reports, the
  LaTeX report or a commit message must come from a run whose outputs exist in `outputs/`.
  If a result does not exist yet, write "not yet measured".
- **Real data is not available yet** (ethics approval pending). Do not assume the PAHS data will
  match the expected structure. Check the actual export before you adapt to it.
- **Synthetic and mock data are for pipeline testing only.** They stay in `data/synthetic/`,
  `data/mock_ed/`, `data/public/`, separate from `data/pahs/`, and carry their `source` in the
  manifest. Never copy files between source trees and never mix sources in one manifest.
- Non-PAHS evaluation output must keep the watermark `PIPELINE TEST — NOT RESEARCH RESULTS`.
  Never remove or bypass the provenance guard (`ProvenanceError`, ADR-004).
- The test split is used once, for final reporting. Model selection, early stopping,
  temperature scaling and the RED threshold τ use the **validation** split only.
- Literature numbers are context from other cohorts, never a paired comparison. Ip et al. 2024
  (doi:10.1038/s41746-024-01375-3, binary admission AUROC 0.693) is verified. The proposal's
  "nurse ≈0.67" is uncited and must not be presented as a nurse benchmark (ADR-010).

## How to work
- **One module/milestone at a time.** Each milestone needs code + unit tests + a doc page
  (`docs/modules/<module>.md`) + ADRs for any decision, and its gate must pass
  (`make check`: ruff, mypy, pytest) before the next milestone starts.
- Plan before coding. Present what will be built and how it plugs in, then implement.
- Update `docs/PROGRESS.md` at the end of every milestone (status, gate result, test count, next step).
- When the implementation departs from the proposal, record why as an ADR in
  `docs/design_decisions.md` and add the likely examiner question to the defence guide.
- Commit only when the user asks.

## Modular design rules
- Modules talk only through the contracts in `triage/core/types.py` and the manifest schema
  (`triage/data/schema.py`, documented in `docs/data_contract.md`). No ad-hoc dicts across boundaries.
- Swappable components (sources, backbones, pose backends, losses) are chosen by name via
  `Registry` and YAML config (`configs/<group>/`). Do not hard-code choices in callers.
- Dependency direction follows the table in `docs/architecture.md`. `core`, `data` and
  `evaluation` must not import torch.
- New data source = a new adapter in `triage/data/sources/` + a YAML file. No other module changes.
- Everything configurable (paths, label map, split strategy, model and loss hyperparameters,
  thresholds) lives in config, not code.

## Evaluation requirements
All models, baselines and the nurse comparator go through `triage.evaluation` (one audited path).
Reports must include:
- discrimination: per-class, macro and micro ROC-AUC, PR-AUC
- confusion matrix
- sensitivity, specificity, PPV/precision, NPV, recall and F1 per class
- under- and over-triage rates, and quadratic-weighted κ
- calibration (ECE, Brier, reliability before and after temperature scaling)
- decision curve and alert burden
- subgroups, and error analysis
- patient-level bootstrap CIs, plus DeLong tests for model comparisons

Targets (macro AUC > 0.80, RED sensitivity ≥ 0.85, ECE < 0.05) apply only if ≥ 300 RED patients
are captured. Reports state the tier honestly.
Class indices are fixed: GREEN=0, YELLOW=1, RED=2 (ADR-001).

## Documentation
Documentation doubles as the defence study guide. Keep it current:
- `docs/architecture.md`
- `docs/data_contract.md`
- `docs/evaluation_protocol.md`
- `docs/design_decisions.md` (ADRs)
- `docs/modules/*.md`
- `docs/PROGRESS.md`
- later `docs/defence_guide.md`, `docs/sops/`, `report/` (LaTeX; figures and numbers generated
  from runs, never typed in)

Explain the *why* of each algorithm and decision, not only the *what*.

## Commands
```bash
make install     # uv sync, Python 3.11 (system python is too new for torch)
make test        # pytest
make check       # ruff + mypy + pytest (the milestone gate)
make format
uv run python scripts/make_synthetic.py [--regenerate]   # synthetic pipeline-test data
```
Environment: develop on the Mac M2 (CPU/MPS, smoke runs only); real training runs on the lab
CUDA GPU server. Line length is 110. Tests use the `rng` fixture, not the global numpy RNG.
