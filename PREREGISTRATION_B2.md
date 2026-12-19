# Pre-registration, Stage B2: online adaptive thresholds

Written on 2026-12-19, after Stage B (see RESULTS.md) and before any B2 code was run.

## Why B2

Stage B: offline calibration with a distribution-free guarantee over videos needs about
ln(1/delta)/epsilon independent videos; with 5-22 calibration videos it was vacuous. B2
tests two methods that need no exchangeability between videos:

1. **Online risk controller** (adaptive conformal style, Gibbs & Candes 2021; online risk
   control as in Feldman et al. 2023 and Angelopoulos et al. 2023). The threshold is
   updated after every frame from an unbiased estimate of the loss.
2. **Online energy-budget controller.** Accurate-model usage is observable without labels,
   so the threshold tracks a usage (= energy) budget directly. Quality is measured, not
   controlled.

## Setting (unchanged from Stage B unless stated)

- Cascade: fast model on every frame, accurate model when escalated. Loss of a frame
  without accurate output: g = max(0, q_acc - q_fast) (Anti-UAV: F1 vs human labels;
  insulators: accurate model found a box the fast one missed). Energy = projected Jetson
  numbers; YOLO26: accurate usage only.
- Score in quantile space: u_t = empirical CDF of the score on the offline videos (so the
  threshold tau is roughly 1 - usage and one step size fits every score). Escalate iff u_t >= tau_t.

## Online risk controller

- Probing: on a frame that is not escalated, run the accurate model anyway with
  probability q (independent coin). Its output is used, so the probed frame has no loss.
- Loss estimate: L_t = 1[not escalated] * 1[probed] * g_t / q (unbiased for the loss the
  escalation rule alone would have).
- Update: tau_{t+1} = tau_t + gamma * (epsilon - L_t).
- Deterministic property (to be checked on every run): mean_t L_t <= epsilon + (tau_1 + gamma/q) / (gamma T).
- Warm start: tau_1 = the plug-in threshold (largest threshold with pooled frame loss <= epsilon)
  on the offline videos.
- Primary configuration: score `low_conf` (needs no training), q = 0.05, gamma = 0.002.
- Sensitivity: q in {0.02, 0.1} and gamma in {0.0005, 0.01} (each varied alone, at the
  conf_ema-matched epsilon); score `lr_conf` (trained on the offline videos only).
- Targets: epsilon = conf_ema's pooled frame loss on the offline videos ("conf_ema-matched"),
  plus Anti-UAV {0.002, 0.005, 0.01} and insulators {0.02, 0.05, 0.1}.

## Online energy-budget controller

- Update: tau_{t+1} = tau_t + gamma_u * (1[escalated_t] - u*), gamma_u = 0.01, no probing.
- Budget u* = conf_ema's accurate usage on the offline videos. tau_1 = 1 - u*.
- Score `low_conf` (primary) and `lr_conf`.

## Baselines on the same streams

conf_ema (thesis decisions as recorded), fixed plug-in threshold from the offline videos
(no adaptation, no probes), fixed quantile threshold 1 - u* (no adaptation), random at
conf_ema's usage (expectation), fast only, accurate only.

## Streams

- Anti-UAV (both pairs): 200 repetitions. Each: a random half of the 67 sequences (33) is
  "offline" (warm start, epsilon, lr_conf training); the other 34 are concatenated in a
  random order into one stream (about 3,100 frames), like one long mission.
- Insulators: leave one video out. Each of the 14 videos is a stream; the other 13 are
  offline. 20 probe seeds per video for the risk controller (280 runs); the deterministic
  methods run once per video.

## Pre-declared criteria (primary configuration, conf_ema-matched epsilon)

- B2-C0 (sanity): the deterministic property holds in 100% of runs.
- B2-C1 (risk tracking): the mean realised stream loss over runs is <= epsilon, and the
  share of streams with realised loss <= epsilon is at least the share achieved by the
  fixed plug-in threshold on the same streams.
- B2-C2 (efficiency): mean energy including probes <= conf_ema's mean energy on the same
  streams, and mean quality >= conf_ema's (Anti-UAV macro F1; insulators 1 - miss rate).
- B2-C3 (budget controller, `low_conf`): realised usage within +-10% (relative) of u* in
  >= 95% of streams, and mean quality >= conf_ema's on the same streams.

Expectation stated in advance: on Anti-UAV the loss is so rare (about 0.003 per frame)
that a probe sees a miss about once every 1/(q * epsilon) ~ 6,700 frames, longer than a
stream, so the risk controller is expected to add little there. Insulator videos (loss
about 0.1) are where it should work. Results are reported whatever they are.
