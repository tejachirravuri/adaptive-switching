# Results, Stage B2: online adaptive thresholds

Pre-registration: [PREREGISTRATION_B2.md](PREREGISTRATION_B2.md) (committed before any B2
code ran). Runs: `scripts/run_online.py` (pre-registered), `scripts/exploratory.py` and
`scripts/exploratory_signed.py` (exploratory, not pre-registered), all on 2026-12-19.
Files: `results/b2/`, `results/exploratory/`. Energies are projections from measured
Jetson Nano detector energy; YOLO26 reports accurate-model usage instead.

Streams: Anti-UAV, 200 repetitions of "33 random sequences offline, the other 34
concatenated into one stream" (about 3,100 frames). Insulators: leave one video out
(14 streams, 570-9,000 frames), 20 probe seeds each.

## TL;DR

1. **The online risk controller works where the loss is frequent and streams are long.**
   On the insulator videos it kept each video near its target: realised miss rate <= epsilon
   in 80% of runs, against 57% (8 of 14 videos) for both a fixed threshold calibrated on
   the other videos and `conf_ema`. On the 5 hardest videos `conf_ema`'s miss rate was
   1.5-4.4x the target; the controller stayed within 1.3x of it.
2. **That safety costs energy on hard videos.** On the insulators, mean energy was 1.85 J
   vs 1.43 J for `conf_ema`, at quality 0.953 vs 0.894. C2 fails on energy. The extra
   energy goes to the hard videos where `conf_ema` broke the target. At the same mean
   energy, a fixed threshold reaches only 0.930.
3. **On Anti-UAV the feedback is too sparse, as predicted.** A probe sees a miss about
   once per 6,700 frames, while a stream has about 3,100. The controller behaves like the
   fixed plug-in threshold (target met in 57% vs 57.5% of streams) and pays about 0.15
   J/frame for probing. It still beats `conf_ema`: 0.719 vs 0.854 J/frame (-16%) at
   F1 0.9787 vs 0.9783.
4. **The energy-budget controller delivers exactly the budget it is given.** Anti-UAV:
   usage within +-10% of the budget in 97.5% (YOLOv8) and 100% (YOLO26) of streams.
   Insulators: 86%; only the two shortest videos (570 and 829 frames) missed. A fixed
   threshold, by contrast, missed the budget in most streams (exploratory sweep, figure
   below). Quality at `conf_ema`'s budget: better than `conf_ema` on Anti-UAV (0.9791 vs
   0.9783 at 0.833 vs 0.854 J), worse on the insulators (0.873 vs 0.894).
5. **Exploratory: why the thesis signal is weaker.** On Anti-UAV both design choices of
   `conf_ema` cost ranking quality: the confidence *level* beats the EMA *drop*
   (AUROC 0.91 vs 0.73, both on the current frame), and the current frame beats the
   previous one (0.91 vs 0.81). Stage B's `conf_drop` AUROC (0.55) was partly an
   artefact of resetting the EMA per video; with the thesis' continuous stream it is 0.67.
6. **Exploratory: score the signed benefit when the accurate model can hurt.** For
   YOLO26, ranking by P(helps) - P(hurts) instead of P(helps) cut harmful escalations from
   60 to 36 and raised F1 from 0.9793 to 0.9812 at 16.4% usage. No gain for YOLOv8, where
   harmful frames are rare.

## Pre-declared criteria (primary: `low_conf`, q = 0.05, gamma = 0.002, epsilon = conf_ema's offline loss)

| Dataset | C0 bound holds | C1 risk tracking | C2 efficiency vs conf_ema | C3 budget controller |
|---|---|---|---|---|
| Anti-UAV YOLOv8 | pass (100%) | **fail**: mean loss 0.00323 vs epsilon 0.00320; target met 57.0% vs fixed 57.5% | **pass**: 0.719 vs 0.854 J; F1 0.9787 vs 0.9783 | **pass**: 97.5% within 10%; F1 0.9791 vs 0.9783 |
| Anti-UAV YOLO26 | pass (100%) | **pass**: 0.00438 vs 0.00475; 61.5% vs 46.0% | **pass**: usage 11.8% vs 23.9%; F1 0.9790 vs 0.9772 | **pass**: 100%; F1 0.9784 vs 0.9772 |
| Insulators | pass (100%) | **pass**: 0.047 vs 0.081; 79.6% vs 57.1% | **fail**: 1.85 vs 1.43 J (quality 0.953 vs 0.894) | **fail**: 85.7% within 10%; quality 0.873 vs 0.894 |

C0 is a property of the update rule; checking it on every run guards against
implementation errors. "Target met" is the share of runs whose realised stream loss was
<= epsilon. The controller aims *at* epsilon, so about half of the runs land just above
it unless the stream is easy; it is not a 95% guarantee.

## Per-video view (insulators)

![per video](results/b2/insulators/fig_per_video.png)

Videos sorted by how often the fast model misses. Easy videos (left): every method is
under the target. The online controller then stops escalating except for the 5% probes,
and is cheaper than `conf_ema`. Hard videos (right): `conf_ema` and the fixed threshold
far exceed the target; the online controller holds it at higher energy. Short videos
(570, 634, 829 frames) don't give the controller time to move away from its warm start.

## Sensitivity (conf_ema-matched epsilon)

| Variant | Anti-UAV v8: loss / eps, J | Insulators: loss / eps, J, target met |
|---|---|---|
| primary q 0.05, gamma 0.002 | 0.0032 / 0.0032, 0.719 | 0.047 / 0.081, 1.85, 80% |
| q 0.02 | 0.0036 / 0.0032, 0.629 | 0.049 / 0.081, 1.80, 79% |
| q 0.10 | 0.0030 / 0.0032, 0.865 | 0.044 / 0.081, 1.94, 84% |
| gamma 0.0005 | 0.0032 / 0.0032, 0.715 | 0.056 / 0.081, 1.96, 62% |
| gamma 0.01 | 0.0033 / 0.0032, 0.767 | 0.043 / 0.081, 1.59, 86% |
| `lr_conf` score | 0.0035 / 0.0032, 0.576 | 0.050 / 0.081, 1.71, 74% |
| cold start (tau_1 = 0, exploratory) | 0.0000 / 0.0032, 3.533 | 0.012 / 0.081, 2.59, 100% |
| decaying step gamma_t = 0.05 / t^0.6 (exploratory) | 0.0033 / 0.0032, 0.714 | 0.054 / 0.081, 1.82, 65% |

The warm start matters: started from "escalate everything", the controller needs about
tau/(gamma * epsilon) frames to relax, which is longer than any Anti-UAV stream.

## Energy-budget sweep (exploratory)

![budget](results/b2/fig_budget_tracking.png)

| Budget | Anti-UAV v8 online: usage, within 10%, F1 | fixed threshold: usage, within 10%, F1 |
|---:|---|---|
| 0.05 | 0.047, 86%, 0.9782 | 0.068, 18%, 0.9782 |
| 0.10 | 0.097, 94%, 0.9787 | 0.110, 15%, 0.9798 |
| 0.20 | 0.197, 100%, 0.9793 | 0.208, 26%, 0.9805 |
| 0.30 | 0.298, 100%, 0.9797 | 0.308, 27%, 0.9806 |
| `conf_ema` | 0.166, -, 0.9783 | |

At the same mean usage, the fixed threshold gets slightly higher quality than the online
budget controller. It lets usage float with stream difficulty (more accurate calls on
hard streams); the controller forces the same usage on every stream. On the insulators,
where the fast-only miss rate varies 28x between videos (0.020 to 0.558), this effect is large (0.873 vs `conf_ema`'s
0.894 at about the same budget). A per-stream budget is the right tool when the energy
limit is hard (battery, thermal), not when average quality is the goal.

## Signal ablation (exploratory, whole dataset, AUROC for "accurate helps")

| Signal | Anti-UAV v8 | Anti-UAV YOLO26 | Insulators |
|---|---:|---:|---:|
| `low_conf`, current frame | **0.906** | **0.934** | 0.647 |
| `low_conf`, previous frame | 0.812 | 0.673 | 0.653 |
| `low_conf`, EMA incl. current | 0.897 | 0.895 | **0.659** |
| `conf_drop`, current frame | 0.726 | 0.768 | 0.529 |
| `conf_drop`, previous frame, thesis stream EMA | 0.671 | 0.584 | - |
| `conf_drop`, previous frame, EMA reset per video | 0.554 | 0.539 | 0.531 |

Full tables, including quality at fixed usage levels and with a 10-frame minimum dwell:
`results/exploratory/<dataset>/e1_signal_ablation.csv`.

## Risk controller under an energy cap (exploratory, `scripts/exploratory_combined.py`)

Escalate only if both the risk threshold and a usage-cap threshold agree (the cap
tracker is clipped to [0, 1]). Cap = k x `conf_ema`'s offline usage.

| | Insulators: miss rate, target met, quality, J | Anti-UAV v8: loss, target met, F1, J |
|---|---|---|
| `conf_ema` | 0.106, 57%, 0.894, 1.43 | 0.0033, 48%, 0.9783, 0.854 |
| risk under cap x1 | 0.120, 57%, 0.880, 1.25 | 0.0035, 49%, 0.9786, 0.711 |
| risk under cap x1.5 | 0.098, 63%, **0.903, 1.46** | 0.0034, 53%, 0.9786, 0.715 |
| risk under cap x2 | 0.078, 63%, 0.922, 1.63 | 0.0033, 55%, 0.9787, 0.718 |

On the insulators, a 1.5x cap matches `conf_ema`'s energy with higher quality and more
videos on target. On Anti-UAV the cap never binds (the risk side already escalates
less than `conf_ema`). The cap is approximate: probes count as accurate runs, and on
the shortest streams usage ended up to 96% above the cap.

## Limitations

- The online guarantee concerns the *estimated* loss and holds for the time average over a
  stream. It says nothing about short windows, and the realised loss scatters around
  epsilon (it aims at epsilon rather than below it).
- Probing assumes the accurate model can be run on any frame on demand (both engines
  resident). On a Jetson Nano that costs memory; not measured here.
- On Anti-UAV the streams are concatenations of short sequences; a real mission stream
  would be one continuous video.
- Insulator ground truth is the accurate model itself, so "loss" there is disagreement,
  not error against labels.
- The exploratory results (E1-E5) were not pre-registered and come from single analyses;
  treat them as hypotheses for Stage C.

## What this means for Stage C

- Two controllers, two jobs: an **energy-budget controller** (exact, label-free) when the
  limit is hard, and an **online risk controller with probing** when misses are frequent
  enough to be observed (long streams, loss >= about 1/(q * stream length)).
- Escalation signal: the fast model's confidence on the *current* frame (and, in Stage C,
  track state), not an EMA drop of the previous frame.
- If the accurate model can be worse than the fast one, score the signed benefit.
- Warm-start online controllers from offline calibration; a cold start wastes a whole stream.
