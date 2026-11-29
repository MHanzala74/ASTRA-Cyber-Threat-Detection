# Compute plan for step 3 (written before any final fit or test-fold number)

Machine: 1 CPU, 4 GB RAM. All timings below are scaled from fit times **logged during tuning and hard-fold
selection** (`results/tuning_trials*.jsonl`, `results/selection_hard_folds.jsonl`). Prediction time and DL
subprocess start-up/data-copy time were not logged, so real wall-clock will be higher than the fit-only sums.

Selection outcome (see `results/selection.json`): best overall = DL #7 (2-layer MLP, width 256, 20 epochs);
best TreeSHAP-compatible = XGBoost #4 (100 rounds, depth 6).

| stage | fits | logged fit s per fit (187k rows) | scaling | estimated fit s |
|---|---|---|---|---|
| final fit, DL #7 | 1 | 43.9 (tuning), 41.8-42.6 (hard folds) | x3.05 rows (570,093 final rows) | ~134 |
| final fit, XGBoost #4 | 1 | 11.8 (tuning), 11.1-12.8 | x3.05 | ~36 |
| test metrics + group bootstrap | 2 models | not logged | - | seconds to minutes |
| hard protocols, DL #7 | 9 (standard, 6 leave-one-out, 2 block) | ~42 | 187k-row subsample (60k per class cap) | ~380 |
| hard protocols, XGBoost #4 | 9 | ~12 | same | ~105 |
| **required total (fit time only)** | 20 | | | **~655 s (~0.2 h)** |
| optional: final fits LightGBM #3, LR #3, RF #7 | 3 | 44.0 / 15.4 / 91.0 | x3.05 (RF: fixed 187k-row bootstrap, not scaled) | ~134 / ~47 / ~91 |
| optional: shipped-config RF and XGBoost baselines | 2 | not logged | - | unknown |

Expected total, including unlogged prediction/start-up overhead: well under the ~2 h single-CPU limit, but I will
report actual times. Because the total is under 2 h, the rule "run protocol fits on the tuning subsample" is *not*
needed as a cut; the hard-protocol fits use the 60,000-per-class cap (about 187k rows) **by design**, whereas the final
model is trained on 570,093 rows (300,000-per-class cap). The report must state that the final model and the protocol
fits used different training sizes.

Cut order if time runs short (never cut the hard protocols, the confidence intervals or the unique-flow counts):
1. optional final fits (LightGBM, LR, RF, shipped-config baselines, fusion rule),
2. probes: feature ablation, then unseen-day benign false-positive rate, then TreeSHAP and out-of-scope flagging,
3. SSH-Patator / GoldenEye diagnostics unless the leave-one-out numbers differ strongly from the independent ones,
4. if still needed: reduce the bootstrap from 2,000 to 1,000 resamples.
