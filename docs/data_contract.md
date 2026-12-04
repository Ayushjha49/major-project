# Data Contract

The **manifest** is the only interface between raw data and the rest of the system: one row per
clip. Any data source becomes usable by writing an adapter that emits this table.

## Columns
| Column | Type | Required | Nullable | Meaning |
|---|---|---|---|---|
| `clip_id` | str | ✔ | ✘ | Unique clip id |
| `patient_id` | str | ✔ | ✘ | Pseudonymous encounter id; **the grouping key for splits** |
| `source` | str | ✔ | ✘ | `synthetic` / `mock_ed` / `pahs` / `public` (provenance, ADR-004) |
| `video_path` | str | ✔ | ✔ | Clip path relative to the source root (`.mp4`, `.avi`, `.npy`) |
| `pose_path` | str |  | ✔ | Cached pose: `.npz` from `scripts/extract_pose.py` (keypoints T×17×3 frame-normalised, boxes, frame indices, fps; `docs/modules/pose.md`) or a plain `.npy` (T×17×3) |
| `t_start`, `t_end` | float |  | ✔ | Seconds within the original recording |
| `fps` | float |  | ✔ | Clip frame rate |
| `camera` | str |  | ✔ | `entry` / `overhead` / … |
| `arrival_ts` | datetime |  | ✔ | Arrival time; needed for the temporal split and time-of-day subgroups |
| `label` | str | ✔ | ✔ | `GREEN` / `YELLOW` / `RED`; null = unlabelled |
| `outcome_raw` | str |  | ✔ | Raw EMR disposition, mapped to `label` via `data.label_map` |
| `nurse_triage` | str |  | ✔ | Nurse triage category, **needed for the nurse-baseline comparison** |
| `age`, `sex` | float, str |  | ✔ | Demographics for subgroup analysis |
| `activity_tag` | str |  | ✔ | `walking` / `sitting` / `lying` / `assisted` / `collapsed` / `stretcher` |
| `split` | str |  | ✔ | `train` / `val` / `test` (assigned by `triage.data.splits`) |

## Validation rules (`triage.data.schema.validate_manifest`)
Errors: missing required columns; empty manifest; nulls in non-nullable columns; duplicate
`clip_id`; invalid `source`/`label`/`nurse_triage`/`split`; `t_end ≤ t_start`; age outside
0–120; one patient with several labels or sources; **one patient in several splits (leakage)**.
Warnings: age < 18 (the protocol excludes paediatric patients); a class with no patients;
unknown activity tag; extra columns.

## Labels
The proposal labels by **outcome**: ICU / HDU / in-hospital death → RED, ward admission →
YELLOW, ED discharge → GREEN. The mapping is set in `configs/data/<source>.yaml: label_map`.
`apply_label_map` returns the raw outcomes it could not map (e.g. LAMA, referral, transfer),
so they are seen rather than silently dropped. *Decide how to handle these with the clinical
supervisors before training.*

> The target is **outcome-based acuity**, not the nurse's triage category. Report it that way.

## Mock-ED (M13)
`triage/data/sources/mock_ed.py` is the first adapter for real footage. Its input is:
- `recordings.csv`;
- the camera recordings;
- one "CVAT for video 1.1" XML per recording.

It emits: `clip_id` = `<recording>_t<track>`; `patient_id` = scripted `encounter_id`; `label` = scripted
acuity; `video_path` = `clips/<clip_id>.mp4`; `t_start` / `t_end` / `fps`; `camera`; `arrival_ts`
(recording start + entry); `activity_tag`. `outcome_raw`, `nurse_triage`, `age` and `sex` are empty: the
encounters are acted. Build it with `scripts/build_manifest.py --data mock_ed`. Protocol:
`docs/sops/mock_ed_annotation.md`. It is never research data (ADR-004, ADR-055).

## Adding the real PAHS data (checklist)
1. Inspect the delivered export: video layout (continuous recordings or pre-cut clips?), EMR
   fields, id linkage, timestamps, time zone.
2. Write `triage/data/sources/pahs.py` with `@SOURCES.register("pahs") def build_manifest(root, **kw)`.
   If recordings are continuous, cut clips with `scripts/segment.py --source pahs --start-time <ISO>`
   (`triage.segmentation`, M9). It writes `segments.csv` (`ClipSegment`: `video_path`, `t_start`,
   `t_end`, `camera`, `wall_start`, `entry_frame`, box sidecar) without patient ids or labels; the
   adapter links each clip to an EMR record by camera and arrival time. Draw the entrance polygon
   for each camera first (`configs/segmentation/`).
3. Fill in `configs/data/pahs.yaml` (`build:` kwargs, `label_map`, split strategy `temporal`). Then
   `scripts/build_manifest.py --data pahs` runs adapter → label map → split → leakage check → manifest
   (`triage.data.build`, M13).
4. Run `validate_manifest` and resolve every error. Read every warning.
5. Run `scripts/extract_pose.py` to fill `pose_path`.
6. Check `split_summary`: is the RED count in the test split enough? (The evaluation report's
   data-sufficiency gate reads the same numbers.)

No other module needs to change.
