# adaptive-switching: calibrated escalation thresholds for detector cascades

Offline study: can the "run the accurate detector on this frame?" threshold of a
fast/accurate detector cascade be set **automatically from a small calibration set,
with a statistical guarantee on quality loss**, and does that beat a hand-tuned
switching policy on energy?

Data: per-frame logs from my master's thesis on dynamic model switching (YOLOv8n vs
YOLOv8l). The thesis data itself is not in this repo.

- **Stage B** (offline calibration with guarantees): [RESULTS.md](RESULTS.md).
  The guarantee holds but is vacuous at this data size; why, and what it would take.
- **Stage B2** (online adaptive thresholds and an energy-budget controller):
  [RESULTS_B2.md](RESULTS_B2.md). Pre-registered separately: [PREREGISTRATION_B2.md](PREREGISTRATION_B2.md).
The study was pre-registered before any experiment ran: [PREREGISTRATION.md](PREREGISTRATION.md)
(first commit).

## Setting

```
frame -> YOLOv8n (always) -> score s -> s >= t ?  -- no --> use fast boxes
                                           |
                                          yes --> YOLOv8l on the same frame -> use accurate boxes
```

- **Loss** of not escalating frame *i*: `g_i = max(0, q_acc_i - q_fast_i)`.
  Anti-UAV: per-image F1 against human labels. Insulator videos (no human labels):
  `g_i = 1` if the accurate model found a box the fast model missed.
- **Risk** of threshold *t*: mean loss over the frames of a video, averaged over videos.
- **Energy** (projection): measured Jetson Nano TensorRT FP16 detector energy
  (YOLOv8n 0.31-0.33 J, YOLOv8l 3.27-3.32 J per frame) x how often each model runs.
  Texture-based scores also pay a proxy-energy lower bound (2.279 W idle x 17.7 ms).

## What is compared

| Method | What it is | Guarantee |
|---|---|---|
| random | escalate at the same rate as `conf_ema` (analytic expectation) | floor |
| `conf_ema` | the thesis' hand-tuned policy: fast-vs-slow EMA of fast-model confidence, hysteresis 0.007/0.02, min dwell 10 frames. Re-implemented here; reproduces all recorded thesis decisions exactly | none |
| plug-in threshold | smallest escalation rate whose calibration risk is <= epsilon | none |
| CRC | Conformal Risk Control (Angelopoulos et al., 2022) | `E[risk] <= epsilon` |
| LTT | Learn-then-Test (Angelopoulos et al., 2021) with Hoeffding-Bentkus p-values, fixed-sequence testing | `P(risk <= epsilon) >= 1 - delta` |
| oracle | knows the per-frame gain | ceiling |

Scores fed to the calibrators: `low_conf` (1 - fast mean confidence on this frame),
`conf_drop` (the thesis' lagged EMA signal), `lr_conf` (logistic regression on 7
confidence features) and `lr_conf_texture` (plus 9 scene-texture features).

## Design choices (and why)

- **Split by video, never by frame.** Neighbouring frames are near-duplicates. A
  frame-level split puts copies of the test frames into calibration, so the threshold
  looks better than it is, and the exchangeability assumption behind conformal
  guarantees is false. Videos (Anti-UAV: sequence id parsed from the file name) are the
  exchangeable unit; each split has disjoint train / calibration / test videos.
- **Video as the calibration unit.** The guarantee is about a new video. An ablation
  (`ltt_frame_units`) counts every calibration frame as independent, to show what
  happens when this is ignored.
- **Cascade, not switch.** The fast model runs on every frame, so its confidence on the
  current frame is free. The thesis policy used the previous frame's confidence; both
  are tested.
- **Monotone, bounded loss.** `max(0, .)` makes the per-frame loss non-increasing in the
  escalation set and bounded in [0, 1]. That is what CRC/LTT need (bound B = 1).
- **Fallback is safe by construction.** Escalating every frame has loss exactly 0, so
  LTT starts its fixed-sequence test there and the fallback is always valid.
- **Matched comparisons.** Methods are compared with `conf_ema` on the same test videos
  of the same split (paired), and ranking quality is compared at `conf_ema`'s own
  accurate-usage rate.
- **Energy is a projection**, not a measurement of a running policy: detector energies
  were measured, policy energies are computed from them.

## Layout

```
src/adaptive_switching/
  data.py       load thesis CSVs into one per-frame table (read-only; anonymised insulator video ids)
  conf_ema.py   exact re-implementation of the thesis policy (EMA + hysteresis + dwell limiter)
  scores.py     escalation scores (confidence, logistic regression, texture)
  risk.py       threshold grid, per-video loss curves, plug-in / CRC / LTT, Hoeffding-Bentkus
  study.py      repeated video-level splits and metrics
  report.py     curves, figures, pre-declared criteria check, sample-size table
  energy.py     Jetson energy model
  online.py     online risk controller (with probing) and energy-budget controller
  online_study.py  Stage B2 streams of unseen videos, criteria check
scripts/run_study.py, make_figures.py         Stage B
scripts/run_online.py, make_b2_figures.py     Stage B2
scripts/exploratory*.py                       exploratory analyses (not pre-registered)
tests/          pytest (synthetic + an integration test against the thesis data if present)
results/<dataset>/  Stage B: summary.csv, splits.csv.gz, criteria.json, reference.json, figures
results/b2/, results/exploratory/  Stage B2 and exploratory outputs
```

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
$env:DMS_THESIS_ROOT = "G:\Teja_Master_Thesis\dms_thesis"   # folder with the thesis results
.venv\Scripts\python scripts\run_study.py --dataset anti_uav_yolov8 --splits 500
.venv\Scripts\python scripts\run_study.py --dataset anti_uav_yolo26 --splits 500
.venv\Scripts\python scripts\run_study.py --dataset insulators --splits 300
.venv\Scripts\python scripts\run_online.py --dataset insulators            # B2, ~30 s each
.venv\Scripts\python scripts\run_online.py --dataset anti_uav_yolov8
.venv\Scripts\python scripts\exploratory.py --dataset anti_uav_yolov8
```

CPU only. Measured: 8-12 minutes per dataset on a laptop CPU (the three ran in parallel).
`scripts\make_figures.py` redraws all figures from the saved result files.

## Related work

[insulator-inspection-copilot](https://github.com/tejachirravuri/insulator-inspection-copilot)
is the application side: the thesis YOLO detectors behind an inspection assistant with vision
review, retrieval over standards documents and an MCP server.
