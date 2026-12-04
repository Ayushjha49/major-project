# Module: `triage.inference`

Live scoring for the emergency department. Each clip cut by segmentation is scored. Each waiting
patient is re-scored every 5 minutes while in view, and alerts are raised that **a named nurse must
confirm or dismiss**. The system is decision support. It never re-triages a patient by itself, and
no alert resolves without a nurse.

```
FrameSource ─► Segmenter ─ arrival clip, then a "rescore" clip every interval_s per visible track (ADR-044)
                  │ on_segment(ClipSegment)
                  ▼
           LiveTriage.submit ──(worker thread, bounded blocking queue)──► process(segment)
              InferenceEngine.predict ─► Prediction (calibrated p_RED, p_RED ≥ τ flag, stage latency)
              Rescorer.update ─► TrackState (history, trend, overdue)
              AlertManager.evaluate ─► create / update / escalate / suppress, needs nurse acknowledgement
              every step ─► TriageEvent ─► events.jsonl (audit trail) + on_event (M11 server)
```

| File | Responsibility |
|---|---|
| `bundle.py` | `load_bundle(run_dir)`: best model + `calibration.json` (T, τ from validation); `check_deployment` (`DeploymentError`) |
| `engine.py` | `InferenceEngine`: `ClipSegment` → `Prediction`; streaming decode; pose with the tracked box; shared train/serve transforms; per-stage timing; pose-settings check |
| `rescoring.py` | `Rescorer`: bounded per-track history, `trend` (rise over the window), `overdue`, patient `queue()` |
| `alerts.py` | `AlertManager`: rules, one card per patient, escalation in place, cooldown, `acknowledge` (named nurse only) |
| `live.py` | `LiveTriage`: connects the steps above; `predictions.csv`, `events.jsonl`, `live.json` |
| `latency.py` | p50 / p95 / max per stage; peak memory; machine info |
| `synthetic.py` | deterioration scene, `blob_skeleton` pose backend, synthetic posture model (**pipeline tests only**) |

Contracts (`core/types.py`): `Prediction` (existing), new `Alert`, `AlertStatus`, `TriageEvent`. M11 (`docs/modules/serve.md`)
stores `TriageEvent`s and serves `Alert`s, using only these types.

Config: `configs/inference/default.yaml` (real cameras) and `synthetic.yaml` (demo). The model, T and τ
come from the run folder, never from this config.

```bash
uv run python scripts/live.py --run outputs/runs/<exp>/<ts> --input rec.mp4 --source mock_ed --out outputs/live/cam1
uv run python scripts/live.py --demo                                   # synthetic scene, no weights
uv run python scripts/benchmark_latency.py --run <run_dir> [--device cpu|mps|cuda] [--segments segments.csv]
uv run python scripts/benchmark_latency.py --demo
```

## Engine

1. **One decoding pass.** The clip is decoded once (`iter_frames`). The video model needs only its
   sampled frames (e.g. 8), so only those are kept. Pose frames (fixed rate 15 fps) are sent to the
   detector in batches of `pose_batch` and then dropped. A 1080p clip is never held in memory whole.
2. **Pose of the tracked person.** Segmentation's box sidecar is the `target_box` for subject selection
   (ADR-018). With no usable box, selection falls back to `iou_track` and the clip is flagged
   `no_target_box`.
3. **Same preparation as training (ADR-045).** The sampler and transform come from
   `training.data.video_pipeline`, the pose input from `pose_pipeline`, and the classical features
   from `pose.features.clip_feature_row`. Training and evaluation call the same functions. Tests
   check that the engine's model input equals what training builds from the pose cache, for both
   video and pose.
4. **Validated operating point.** Calibrated probabilities are `softmax(logits / T)`. The flag is
   `p_RED >= τ`, the same rule used to choose τ and in the evaluation. T and τ are the run's own
   validation values (ADR-033). Nothing is re-tuned on live data.
5. **Quality flags never hide a score.** `low_pose_coverage` (< 30 % of pose frames with the person),
   `no_target_box`, `pose_settings_differ_from_training`, plus segmentation's flags. The score is still
   produced and shown, with the flag beside it.
6. **Provenance.** `pipeline_test` is true unless both the model and the stream are PAHS data. If so,
   the watermark `PIPELINE TEST — NOT RESEARCH RESULTS` is attached. A model calibrated on non-PAHS data
   may not score a PAHS stream (`DeploymentError`), because its alerts would reach nurses about real
   patients (ADR-046).

`Prediction.meta` holds the camera, stream times, `reason` (entry / rescore), flags, `stage_ms`, logits,
T, τ stability, the suggested class (the evaluation's rule at τ, not the argmax; ADR-051, fixed in M12), `pose_detected_frac`, `pose_rate_hz`, and the sampled frame indices with
`video_geometry` (where camera-frame pixels land in the model input: `resize_geometry`, needed for exact
face blur on explanation sheets, ADR-038).

## Re-scoring (ADR-044)

Segmentation cuts the re-score clips (`rescore.every_s`, set by `LiveTriage` from `rescore.interval_s`,
one value for both), because only segmentation has the frames and the track. The `Rescorer` keeps:

* **history**: the last `max_points` (48) scores per `(camera, track id)`; at most `max_tracks` tracks.
  Memory stays bounded over a long shift.
* **trend**: newest p_RED minus the *lowest* earlier p_RED within `window_s` (30 min). The lowest is
  used rather than the first, so a patient who improved and then worsened still shows the worsening.
* **overdue**: a track not scored for 1.5 × interval (the person left view, or the tracker gave them a
  new ID) is reported once as `rescore_overdue`. The dashboard can then say "not re-assessed since …"
  instead of showing an old score as if it were current.

## Alerts (ADR-046)

| Rule | When | Status of evidence |
|---|---|---|
| `red_threshold` | calibrated p_RED ≥ τ | validated operating point (clip level) |
| `rising_trend` | p_RED rose ≥ 0.15 within 30 min, below τ, ≥ 2 scores | **a prompt to look again; not yet measured** (no labelled serial data) |

* PENDING → CONFIRMED or DISMISSED only through `acknowledge(alert_id, nurse_id, decision)`. An empty
  nurse id is refused, and a second decision raises `AlertStateError`. The nurse may record their own
  triage category (a future nurse comparator).
* **One card per patient.** While a card is pending, new scores are appended (`alert_updated`), and a
  stronger rule escalates the same card (`alert_escalated`). If p_RED falls again, the card stays
  pending: the system does not decide that a patient is fine.
* After a **dismissal**: the same or a weaker rule is suppressed for 30 min, unless p_RED ≥ the
  dismissed value + 0.10 or a stronger rule fires. After a **confirmation**: only a stronger rule
  alerts again.
* Every decision, including each suppression and its reason, is a `TriageEvent` in `events.jsonl`.

## Live loop

`threaded: true` scores clips on one worker thread so capture continues. The queue (4) is bounded and
`submit` **blocks** when it is full: a clip is never dropped. The wait is recorded as `queue_ms`, and
`clip_ready_to_prediction` = queue wait + engine time. A worker error is re-raised by `close()`.
Acknowledgements may come from another thread (M11); alert state is shared under a lock.

## Latency (measured, Mac M2, synthetic clips; **not the deployment GPU**)

Clips: 1920 × 1080, 30 fps, 5 s, painted boxes, so YOLO runs at full cost but finds no person (every
clip is flagged `low_pose_coverage`). 10 timed clips after 2 warm-ups, one at a time.

| Run (`outputs/latency/…`) | Model, device, pose batch | total p50 / p95 ms | pose detect p50 | model p50 | peak RSS |
|---|---|---|---|---|---|
| `20261204-125429` | fusion_tiny, CPU, 16 | 2749 / 2843 | 2540 | 1.7 | 1664 MB |
| `20261204-125521` | fusion_tiny, CPU, 4 | 2786 / 2911 | 2580 | — | 929 MB |
| `20261204-125644` | TimeSformer-K400 fusion, CPU, 4 | 3483 / 3789 | 2612 | 576 | 1537 MB |
| `20261204-125742` | TimeSformer-K400 fusion, MPS, 4 | 1638 / 1666 | 1068 | 274 | 1407 MB |

Decoding takes about 0.2 s and video preparation about 0.1 s per clip. **Pose detection (75 frames)
is the largest stage everywhere.** Batch 4 instead of 16 cut peak memory by 44 % for +1.3 % latency,
so it is the live default. On the lab RTX 3060, the 2 s target is **not yet measured**
(`scripts/benchmark_latency.py --device cuda`). If it is missed, the first lever is pose: a lower pose
rate, or reusing segmentation's detections (which would change the training pose settings and needs
the pose cache rebuilt).

## Tests (`tests/unit/test_inference.py`, 17)

M10 gate. In a synthetic scene a person walks in, stands, then slowly slumps to lying (330 frames,
10 fps). The real segmenter (scripted truth boxes) cuts 1 arrival clip and re-score clips every 3 s
of the same track. The engine scores them (blob skeleton + fitted posture `pose_logreg`) on a worker
thread, and no clip is dropped. p_RED stays < 0.05 for the first clips and ends ≥ τ. Exactly one alert
card appears. It is still PENDING at the end of the stream, an empty nurse id is refused, and
confirmation by `N07` is logged. Latency is recorded for every clip. In this scene the calibrated
posture model jumps from p_RED 0.003 to 0.989 between two re-scores, so the card is raised by
`red_threshold`. The trend → escalation path is tested separately with controlled scores. Other tests:

* a control scene without the slump gives no alert;
* a track that leaves view gives exactly one `rescore_overdue`;
* the target box picks the patient rather than the bystander;
* parity with training (video and pose for a neural model, features for a classical model);
* `load_bundle` round trip; the deployment guard;
* dismissal cooldown and clear worsening;
* classical inference without importing torch;
* the real-YOLO plumbing (skipped without weights).

Related tests elsewhere:
* `test_segmentation`: re-score clips every interval, delivered through `on_segment`;
* `test_pose`: keypoint-rate regression (ADR-043);
* `test_preprocess`: `resize_geometry` matches every resize mode.

## Limitations

* The trend rule and every alert setting (δ = 0.15, cooldown 30 min, margin 0.10) have **no
  validation**: there are no labelled serial clips yet. Agree them with the clinical supervisors.
  Measure alert burden on mock-ED.
* Re-scoring follows one camera's track. A patient who leaves the view, or is re-identified with a
  new ID, is reported as overdue, not followed. Cross-camera re-identification is future work.
* `rescore_overdue` is checked when clips arrive, at the end of the stream, and (M11) on a timer by the
  server (ADR-047). Clips cut but not yet scored cap "now", so a scoring backlog is never reported as a
  missed re-score.
* `pose_settings_check` compares with the training pose cache only if the training data folder is on
  the inference machine; otherwise it reports `unknown`.
* The neural pose input assumes a camera rate ≥ 15 fps (the pose sampler's target). A slower camera
  gives a lower pose rate than in training.
* The posture model and the blob skeleton are pipeline-test tools. The demo numbers say nothing about
  clinical performance.
