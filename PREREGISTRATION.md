# Pre-registration: calibrated escalation thresholds for dynamic model switching

Written on 2026-12-19, before any split-level experiment was run. Data exploration done
before writing it: column inspection, sequence counts and the count of frames where the
accurate model helps (Anti-UAV: 68 of 6,208 frames, in 20 of 67 sequences). No method was
fitted or evaluated before this file was written.

## Question

Can the per-frame "escalate to the accurate detector?" threshold be set automatically
from a small calibration set, with a statistical guarantee on quality loss? Does it match
or beat the thesis' hand-tuned `conf_ema` policy on energy at equal quality?

## Setting

- Cascade: the fast detector (YOLOv8n) runs on every frame. The policy decides per frame
  whether to also run the accurate detector (YOLOv8l) and use its output. This is the
  runtime model the thesis used for `conf_ema` (`T_fast + T_ctrl + I[accurate] * T_accurate`).
- Loss of not escalating frame i: `g_i = max(0, q_acc_i - q_fast_i)`.
  - Anti-UAV (human labels): `q = per-image F1 vs ground truth`.
  - Insulators (no human labels): `g_i = benefit_positive` (the accurate model found a box
    that the fast model missed).
- Risk of a threshold t (escalate if score >= t): `R(t) = E_video[ mean over frames of
  g_i * 1[s_i < t] ]`. The unit is the video, because frames inside a video are not
  exchangeable. Every video has equal weight.
- Energy (projection, not a measurement of the policy): Jetson Nano TensorRT FP16
  detector energy from the thesis telemetry. Per frame: `E_fast + 1[escalate] * E_acc`.
  Scorers that need scene-texture features also pay the proxy energy lower bound
  (idle input power 2.279 W x 17.67 ms measured proxy time).

## Splits

Random splits by video (Anti-UAV: by sequence id, derived from `image_file`). Three
disjoint parts: train (for the logistic regression only), calibration, test.
Anti-UAV: 22 / 22 / 23 sequences, 500 splits. Insulators: 14 videos, 4 / 5 / 5, 300 splits.
Fixed seeds.

## Methods compared

1. Random escalation at the same accurate-usage rate (floor, analytic expectation).
2. Thesis `conf_ema` with the thresholds the thesis actually ran (recorded in the CSVs:
   c_low 0.007, c_high 0.02, betas 0.30/0.02, warmup 5, min dwell 10, max 12 switches/100).
   Reimplemented and checked against the recorded choices; replayed per test video.
3. Single-signal thresholds: lagged `conf_drop` (the thesis signal, no hysteresis) and
   current-frame fast-model mean confidence (the fast model already ran on this frame).
4. Logistic regression on confidence features (fit on train videos).
5. Logistic regression on confidence + texture features (pays proxy energy).
6. Threshold selection on the calibration videos for each score:
   a. plug-in (empirical risk <= epsilon, no guarantee),
   b. Conformal Risk Control (expectation guarantee, B = 1),
   c. Learn-then-Test with Hoeffding-Bentkus p-values and fixed-sequence testing
      (P(R <= epsilon) >= 1 - delta, delta = 0.05).
7. Oracle ceiling (knows the per-frame gain).

## Primary method and pre-declared success criteria

Primary method: Learn-then-Test (delta = 0.05) on the logistic-regression score from
confidence features.

- C1 (guarantee): for each epsilon in {0.002, 0.005, 0.01, 0.02, 0.05, 0.1} and for the
  conf_ema-matched epsilon below, the test risk (video-weighted) is <= epsilon in at
  least 95% of splits.
- C2 (efficiency): with epsilon set per split to conf_ema's risk on the calibration
  videos, the primary method's mean test energy over splits is <= conf_ema's mean test
  energy, and its mean test quality (Anti-UAV macro F1; insulators benefit-miss rate) is
  equal or better.

If a criterion fails, the result is reported as a failure, with the reason.

## Secondary analyses (reported, not used for the criteria)

- Ranking quality at matched usage: test loss of each score at conf_ema's test usage.
- AUROC for predicting "accurate helps" (g > 0).
- Ablation: calibrating with frames instead of videos as units, to show what breaks.
- Sample-size analysis: how many calibration videos the bound needs for a given epsilon.
- YOLO26 n/l pair on Anti-UAV (usage only; no Jetson energy measured for it).

## Deviation 1 (2026-12-19, before any split result was read)

The pre-registered `conf_ema` baseline was "replayed per test video". On Anti-UAV that
replay resets both EMAs to 0 at every sequence start. The slow EMA (beta 0.02) then needs
about 100 frames to settle, which is the length of a whole Anti-UAV sequence, so the
policy hardly fires (5.5% accurate usage instead of the thesis' 16.4%). That is an
artefact of the replay, not the thesis policy. The baseline is therefore the thesis'
recorded decisions (one stream over all sequences, as the thesis ran it; the
re-implementation reproduces them exactly). The per-video-reset variant is kept as a
secondary row (`conf_ema_reset`). Only fast-model confidences carry over between
sequences in the recorded stream, never labels, so no test label leaks into the
baseline. Insulators are unaffected: each thesis run was one video, so the two
variants are identical there. A first launch of the full runs was stopped before it
wrote any results.
