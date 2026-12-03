# Module: `triage.core`

**Purpose.** Shared contracts and infrastructure. It has no deep-learning dependencies.

| File | Responsibility |
|---|---|
| `types.py` | `TriageClass` (ordinal enum), `DataSource` (provenance), `Sample`, `Prediction`, COCO keypoint names |
| `registry.py` | `Registry` maps a name to a constructor; `build(cfg)` takes a config with a `name` key |
| `config.py` | `load_config(experiment, overrides)` composes YAML groups; `config_hash`, `save_config` |
| `paths.py` | Project/data/output roots (env-overridable: `TRIAGE_ROOT`, `TRIAGE_DATA_DIR`, `TRIAGE_OUTPUT_DIR`); `new_run_dir`; `git_revision` |
| `seed.py` | `seed_everything(seed, deterministic)` seeds Python, NumPy and Torch (if installed) |
| `logging.py` | `get_logger`, `add_file_handler` |

**Config composition example**
```bash
uv run python -c "from triage.core.config import load_config; print(load_config('smoke_synthetic', ['data=pahs']))"
```

**Tests:** `tests/unit/test_core.py` covers class order and parsing, registry errors, config
composition/swap/override/hash, separation of data folders, and seeding reproducibility.
