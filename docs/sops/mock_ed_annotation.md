# SOP: Mock-ED recording and CVAT annotation (M13)

Mock-ED footage is students acting ED arrivals on campus. It is **not research data** (ADR-004).
Labels are the *scripted* acuity, not a clinical outcome. Its purposes:
- tune segmentation on a real camera (entrance polygon, gate settings);
- check face boxes, pose and latency on real footage;
- run the training phases on the lab GPU (the M13 gate);
- measure alert burden.

Importer: `triage/data/cvat.py` + `triage/data/sources/mock_ed.py` (ADR-054, ADR-055).

**Status:** no recording exists yet (`data/mock_ed/` is empty). The importer has been tested on
hand-written CVAT XML that follows CVAT's documentation. **Check it on the first real CVAT export**:
run `scripts/annotate_cvat_import.py` and look at one clip and its boxes before annotating more.

## 1. Consent and privacy
- Every actor signs the campus consent form before recording. Keep the forms outside the repository.
- Raw recordings stay in `data/mock_ed/raw/` (not in git). Faces are visible in raw footage. Footage
  leaves the access-controlled store only face-blurred (ADR-014).
- `actor_id` is a code (`A01`, `A02`, …), never a name. The list that links codes to names stays with
  the consent forms.

## 2. Recording
- Use the same camera position as the planned ED camera, if known. Record at 1080p, 25–30 fps, H.264
  mp4.
- One file per continuous recording. Note the wall-clock start time with its time zone
  (`2027-01-10T08:00:00+05:45`).
- Script **encounters**: one simulated patient arriving, with a scripted acuity (GREEN / YELLOW /
  RED) and an activity (`walking`, `sitting`, `lying`, `assisted`, `collapsed`, `stretcher`).
- Mix actors across acuities. Avoid an actor who always plays RED: the model could learn the actor
  instead of the presentation.
- Let each patient be visible on entry with ≥ 1 s of empty doorway before them. A patient already in
  view at frame 0 gets a warning, because the entry was not recorded.

`data/mock_ed/raw/recordings.csv`:
```csv
recording,annotations,camera,start_time
day1_cam1.mp4,day1_cam1.xml,entry,2027-01-10T08:00:00+05:45
```
Recordings go in `data/mock_ed/raw/recordings/`, CVAT exports in `data/mock_ed/raw/cvat/`.

## 3. CVAT task setup (one task per recording)
- Create the task from the **whole video**:
  - **start frame 0**;
  - **frame step 1** (no frame filter);
  - no stop frame.

  The importer refuses exports with a start frame or a frame filter. It also checks the task's frame
  count against the video. CVAT's documentation does not say how frame numbers are counted in those
  cases, so it refuses rather than guesses (ADR-054).
- One label `patient` (rectangle) with these attributes, all **immutable**:

| Attribute | Type | Values |
|---|---|---|
| `encounter_id` | text | `E001`, … (one per scripted encounter; becomes `patient_id`) |
| `actor_id` | text | `A01`, … |
| `acuity` | select | `GREEN`, `YELLOW`, `RED` |
| `activity` | select | `walking`, `sitting`, `lying`, `assisted`, `collapsed`, `stretcher` |

- Other labels (e.g. `staff`) may be used. The importer ignores them and prints a count.

## 4. Annotating
- Draw **one track per patient**, starting on the first frame where they are visible. Use keyframes
  where the motion changes; CVAT interpolates in between, and so does the importer.
- When the patient leaves the view, mark the track **outside** on that frame. If they come back, use a
  new keyframe (same track).
- Annotate at least the first 5 s after entry carefully: that is the training clip. Later frames are
  only used for re-score clips.
- A second annotator checks a random 10 % of the tracks: entry frame within ±2 frames, box on the
  correct person.

## 5. Export and import
1. CVAT → task → Export → format **"CVAT for video 1.1"** → save the XML as
   `data/mock_ed/raw/cvat/<recording stem>.xml`.
2. `uv run python scripts/annotate_cvat_import.py`. This step writes nothing to `processed/`. It
   checks:
   - frame count and frame size against the video;
   - the required attributes;
   - one acuity per encounter;
   - unknown activities, patients visible from frame 0, and actors in several encounters (warnings).

   It writes `data/mock_ed/interim/cvat_tracks.csv` for review and exits with status 1 on any error.
3. `uv run python scripts/build_manifest.py --data mock_ed`. For every patient track it cuts one
   clip: 5 s long, starting 1 s before the first visible frame. That is the same window as the live
   segmenter (ADR-042), and a test keeps the two configs equal. Each clip gets a box sidecar
   (`<clip_id>.boxes.npz`, the segmenter's format). The build then splits by encounter (stratified)
   and writes `data/mock_ed/processed/manifest.csv` and `build_info.json` (hashes of the inputs).
4. Before any footage is shown or exported, run the face-box check:
   `scripts/check_head_boxes.py data/mock_ed/processed/clips/` (ADR-022).

## 6. Known limits
- **Actor leakage (ADR-055).** The split groups clips by encounter, not by actor. An actor who plays
  several encounters can appear in train and test, and the model may recognise appearance. For the
  engineering purposes of mock-ED this is accepted and reported as a warning. Do not interpret mock-ED
  metrics as generalisation.
- Pose extraction does not yet read the box sidecar (`target_box`). It uses `iou_track` selection.
  With several people in view, check that pose follows the annotated patient.
