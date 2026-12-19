# Results

All numbers below come from `scripts/run_study.py` runs on 2026-12-19 (files in
`results/<dataset>/`). Energies are **projections** from measured Jetson Nano detector
energy (YOLOv8n 0.313 J, YOLOv8l 3.270 J per frame on Anti-UAV), not measurements of a
running policy. Quality on Anti-UAV is per-image F1 against human labels, averaged over
images (macro F1, the thesis metric). Quality on the insulator videos is "1 - miss rate
against the accurate model", because those videos have no human labels.

Splits: random, by video, disjoint train / calibration / test.
Anti-UAV: 67 sequences, 22 / 22 / 23, 500 splits. Insulators: 14 videos, 4 / 5 / 5, 300 splits.
delta = 0.05 everywhere.

## TL;DR

1. **The pre-registered method gives no usable guarantee at this data size.**
   Learn-then-Test (LTT) never certified any threshold below "escalate every frame", in
   any split, at any epsilon from 0.002 to 0.1, on any dataset. Its guarantee therefore
   held in 100% of splits, but only because it ran the accurate model on every frame
   (3.58 J/frame vs 0.85 J for the thesis' `conf_ema`). C1 passes trivially and C2 fails,
   on all three datasets (Anti-UAV YOLOv8, Anti-UAV YOLO26, insulator videos).
2. **The reason is sample size, not the method.** A distribution-free bound over videos
   needs roughly `ln(1/delta) / epsilon` *independent videos*, even with zero calibration
   error: 299 videos for epsilon = 0.01 and 1,497 for 0.002 (`sample_size.csv`). The
   accurate model adds only 0.0033 macro F1 on Anti-UAV, so useful targets are in the
   0.002-0.005 range, while 22 calibration sequences can only certify about 0.13.
3. **Counting frames instead of videos breaks the guarantee.** LTT with every
   calibration frame treated as an independent unit (thousands of "samples") gives
   non-trivial thresholds, but its guarantee held in only 43-50% of splits on the
   insulator videos (required: 95%) and in 92-95% on Anti-UAV. Neighbouring frames are
   not independent evidence.
4. **Without a guarantee, a simpler signal beats the hand-tuned policy.** The fast
   model's confidence on the *current* frame ranks "accurate model helps" frames far
   better than the thesis' lagged EMA drop (Anti-UAV AUROC 0.91 vs 0.55). A plug-in
   threshold on it, set on calibration videos to `conf_ema`'s calibration risk, used
   **31% less projected energy than `conf_ema` (0.58 vs 0.85 J/frame) at the same macro
   F1 (0.9795 vs 0.9792)**. But it missed its own risk target in 45% of splits, because
   a plug-in estimate is unbiased, not conservative.
5. **Texture features add nothing.** Adding 9 scene-texture features to the logistic
   regression lowered AUROC on both datasets (Anti-UAV 0.86 vs 0.90; insulators 0.61 vs
   0.66) and costs about 0.04 J/frame extra for the proxy computation.

## Pre-declared criteria (primary: LTT on the `lr_conf` score)

| Dataset | C1: guarantee holds in >= 95% of splits | C2: energy <= conf_ema and quality >= conf_ema | Why |
|---|---|---|---|
| Anti-UAV, YOLOv8 n/l | pass (100%), trivially | **fail**: 3.583 vs 0.847 J/frame; F1 0.9805 vs 0.9792 | LTT escalated every frame in 500/500 splits |
| Insulators, YOLOv8 n/l | pass (100%), trivially | **fail**: 3.644 vs 1.333 J/frame; quality 1.000 vs 0.917 | LTT escalated every frame in 300/300 splits |
| Anti-UAV, YOLO26 n/l (cost = usage) | pass (100%), trivially | **fail**: usage 100% vs 23.6%; F1 0.9748 vs 0.9778 | LTT escalated every frame in 500/500 splits |

Criteria and numbers: `results/*/criteria.json`.

## Anti-UAV (YOLOv8n / YOLOv8l, human labels)

Whole dataset (6,208 frames, 67 sequences): the accurate model helps on 68 frames
(1.1%) in 20 sequences and hurts on 28.

| Policy (whole dataset) | Accurate usage | Energy J/frame | Macro F1 |
|---|---:|---:|---:|
| fast only | 0% | 0.313 | 0.9772 |
| accurate only | 100% | 3.270 | 0.9805 |
| `conf_ema`, as run in the thesis | 16.4% | 0.850 | 0.9791 |
| `conf_ema`, EMA reset per video | 5.5% | 0.492 | 0.9782 |

Test-split means over 500 splits, threshold target epsilon = `conf_ema`'s risk on the
calibration videos (mean 0.0030):

| Method : score | Energy J/frame | Macro F1 | Splits where risk <= target | Cheaper and not worse than conf_ema |
|---|---:|---:|---:|---:|
| `conf_ema` (thesis) | 0.847 | 0.9792 | - | - |
| LTT : any score (primary) | 3.583 | 0.9805 | 100% (escalates every frame) | 0% |
| CRC : any score | 3.583 | 0.9805 | 100% (escalates every frame) | 0% |
| plug-in : `low_conf` | **0.581** | 0.9795 | 55% | 59% |
| plug-in : `lr_conf` | 0.722 | 0.9797 | 56% | 54% |
| plug-in : `lr_conf_texture` | 0.906 | 0.9796 | 52% | 40% |
| plug-in : `conf_drop` | 3.420 | 0.9804 | 95% | 1% |

Ranking quality at `conf_ema`'s own accurate usage on the same test videos (threshold set
on the test videos, so this measures the signal, not a deployable policy):

| Score | AUROC (accurate helps) | Macro F1 at same usage | Share of the random-to-oracle gap closed |
|---|---:|---:|---:|
| random | 0.50 | 0.9780 | 0% |
| `conf_ema` (hysteresis + dwell) | - | 0.9792 | 22% |
| `conf_drop` (thesis signal, plain threshold) | 0.55 | 0.9786 | 10% |
| `low_conf` (current frame) | **0.91** | **0.9812** | **56%** |
| `lr_conf` | 0.90 | 0.9807 | 47% |
| `lr_conf_texture` | 0.86 | 0.9802 | 38% |
| oracle | 1.00 | 0.9838 | 100% |

Figures: `results/anti_uav_yolov8/fig_tradeoff.png`, `fig_coverage.png`, `fig_paired_vs_conf_ema.png`.

## Insulator videos (YOLOv8n / YOLOv8l, agreement with the accurate model)

14 videos (9 glass, 5 porcelain; anonymised ids), 79,429 frames; the accurate model
finds a box the fast model missed on 13.5% of frames. Each thesis run was one video, so
`conf_ema` as run and the per-video replay are identical.

| Method : score (test means, 300 splits, target = conf_ema's calibration risk, mean 0.104) | Energy J/frame | 1 - miss rate | Splits where risk <= target |
|---|---:|---:|---:|
| `conf_ema` (thesis) | 1.333 | 0.917 | - |
| LTT : any score (primary) | 3.644 | 1.000 | 100% (escalates every frame) |
| CRC : `lr_conf` | 3.558 | 0.999 | 100% (escalates every frame in 91% of splits) |
| plug-in : `lr_conf` | 0.980 | 0.911 | 54% |
| plug-in : `low_conf` | 1.236 | 0.912 | 57% |

Ranking at `conf_ema`'s usage: `lr_conf` reaches 0.935 vs `conf_ema` 0.917 (random 0.904,
oracle 1.000), AUROC 0.66. All signals are weak here (AUROC <= 0.66), and with 5 test
videos per split the spread between splits is large (see `fig_paired_vs_conf_ema.png`).

## Ablation: frames as calibration units

Same LTT, same score, but every calibration frame counted as an independent unit
(n = thousands instead of 22 or 5). Share of splits where the test risk stayed within the target:

| epsilon | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| Anti-UAV | 0.95 | 0.93 | 0.92 | 1.00* | 1.00* | 1.00* |
| Insulators | 0.50 | 0.45 | 0.43 | 0.43 | 0.49 | 0.46 |

\* fast-only already meets these targets on every split. The frame-level bound is
anti-conservative because consecutive frames carry nearly the same information; the
violation is severe on the insulator videos (30 fps, every frame) and mild on Anti-UAV
(every 10th frame).

## YOLO26 n/l pair on Anti-UAV (replication; cost = accurate usage, no Jetson energy measured)

Whole dataset: the YOLO26 accurate model is **worse** than the fast one overall (macro F1
0.9746 vs 0.9777): it helps on 92 frames (37 sequences) and hurts on 143. The thesis
`conf_ema` ran it on 23.7% of frames for F1 0.9776.

| Method : score (test means, 500 splits, target = conf_ema's calibration risk) | Accurate usage | Macro F1 | Splits where risk <= target |
|---|---:|---:|---:|
| `conf_ema` (thesis) | 23.6% | 0.9778 | - |
| LTT / CRC : any score | 100% | 0.9748 | 100% (escalates every frame) |
| plug-in : `low_conf` | **6.7%** | **0.9805** | 58% |
| plug-in : `lr_conf` | 2.5% | 0.9805 | 53% |
| fast only | 0% | 0.9779 | - |

AUROC for "accurate helps": `lr_conf` 0.95, `low_conf` 0.93, `lr_conf_texture` 0.93,
`conf_drop` 0.53. Frames-as-units LTT: guarantee held in 90-96% of splits for epsilon <= 0.01.

This run exposes a limit of the pre-registered loss: `max(0, q_acc - q_fast)` does not
penalise frames where the accurate model is worse, so a guarantee on it is not a
guarantee on F1, and the "safe" fallback (escalate everything) lowers F1 here.

## Deviations from the pre-registration

1. `conf_ema` baseline: the thesis' recorded decisions instead of a per-video replay
   (reason and timing in PREREGISTRATION.md; made before any split result was read). The
   per-video replay is reported as `conf_ema_reset`.
2. The YOLO26 run first borrowed YOLOv8 Jetson energies by mistake. It was fixed to
   report accurate usage only, as pre-registered, and re-run.

## Limitations

- Energy is projected from per-detector measurements; switching overheads, memory for two
  resident engines and the scheduling of a fast+accurate cascade on a Jetson are not measured.
- The cascade latency on escalated frames is fast + accurate (sequential); latency
  budgets are not modelled.
- Anti-UAV visible at stride 10 is near-saturated (fast F1 0.977); absolute differences
  between policies are a few thousandths of F1, and split-to-split spread is of the same size.
- Insulator quality is agreement with the accurate model, not human-label accuracy.
- The loss `max(0, q_acc - q_fast)` ignores frames where the accurate model is worse
  (28 such frames on Anti-UAV YOLOv8; for YOLO26 the accurate model is worse overall).
  A signed loss would need a different (non-monotone) calibration procedure.
- 14 insulator videos are far too few for any video-level guarantee (n_cal = 5).
- "Test risk <= epsilon" is checked on finite test sets (23 or 5 videos), so the coverage
  rate itself is noisy.
- The plug-in result (31% saving) has no guarantee and missed its target in 45% of splits;
  it is a promising signal, not a certified policy.

## What this means for Stage C (counter-drone, track-aware switching)

- Use the fast model's current-frame confidence (and later track state) as the escalation
  signal; drop scene-texture proxies.
- Distribution-free guarantees are only realistic with hundreds of independent sequences
  per calibration set, or with a loss that is not tiny (e.g. per-sequence track-loss
  events rather than a 0.003 F1 difference). Plan the dataset (for example a 400+
  sequence benchmark) around `ln(1/delta) / epsilon`, or report empirical calibration
  honestly as "no guarantee".
- Always calibrate and test by sequence, never by frame; the frame-unit ablation shows how
  badly a frame-level guarantee can fail.
