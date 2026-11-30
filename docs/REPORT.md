# ASTRA honest evaluation — report

Branch `wip/honest-evaluation-v2` (research artifacts only; the API and `artifacts/` were not changed). Every number below is read from a file in `results/` produced by code in `src/astra_ml/` and `scripts/`; nothing is estimated by hand. The done / not-done list is in `results/status.json`.

## 1. Summary

- **In distribution, most models are indistinguishable.** On the held-out test fold LightGBM, both XGBoost variants and the shipped-configuration RF+XGB fusion all score macro-F1 0.9947–0.9954 with heavily overlapping 95% CIs; hyper-parameter tuning bought no measurable gain over the shipped XGBoost settings.
- **Out of distribution, performance can drop sharply, but not uniformly.** For XGBoost #4 the change in macro-F1 versus the standard protocol is without FTP-Patator -0.166, without SSH-Patator -0.133, without DoS Hulk -0.264, without DoS GoldenEye -0.011, without DoS slowloris -0.001, without DoS Slowhttptest -0.010, block_classwise_last20 -0.141, block_subtype_last20 -0.121 (section 6). Leaving out a whole variant costs almost nothing for some variants and a lot for others; the flat in-distribution scores say little about that.
- **A flow-level split on the raw data is badly optimistic** mainly because of exact duplicates (section 3), not because of neighbouring-flow leakage after deduplication (chunk-grouping changed macro-F1 by less than seed noise).
- **Model choice:** the selection rule written before any test number picked DL #7 (hard score), but it is *worse* in distribution (higher false-alarm rate) and its lead rests on one fold. Preferring XGBoost for the explainability-coupled deployment path is a **post-hoc judgement made after seeing test numbers, not a selection result.**
- **PortScan uncertainty is large:** the test fold has 290 PortScan flows in 6 chunks and the distinct PortScan population is only 1,955 flows.

## 2. Data

Seven files were inspected (see `results/data_cleaning_report.json`): `mydata.csv` (raw CIC-IDS-2017 `MachineLearningCVE`, 78 features, 14 labels) was chosen because it is the only file containing all 51 deployed features and gives control over deduplication and splitting. `mydata_cleaned.csv` is the same rows minus the rare classes; `cicids2017_cleaned.csv` (deduplicated, 52 features) lacks 12 of the 51 deployed features; `astra_processed_dataset.csv` is a modified derivative of `cicids2017_cleaned.csv` (only 47.7% of its rows match the source on the 27 shared columns, so values were altered; it adds engineered ratio features); `my_data.csv`/`df_test.csv` are CIC-IoT-2023 (different dataset, no shared rows); `new_flow.csv` is empty.

| class | raw rows (after NaN drop) | after conflict drop | final (deduplicated) |
|---|---|---|---|
| benign | 1,982,961 | 1,982,803 | 1,677,285 |
| bruteforce | 13,832 | 13,832 | 9,150 |
| ddos | 128,025 | 128,023 | 128,012 |
| dos | 251,712 | 246,901 | 193,604 |
| portscan | 158,804 | 157,854 | 1,955 |

Final: 2,010,006 in-scope rows; 3,591 out-of-scope rows (Bot, Web Attack x3, Heartbleed) kept only as a probe. 129 feature vectors carry two different 5-class labels and were dropped. Deduplication is on float32-rounded feature vectors (a slightly stronger notion than float64 equality).

Findings: 20.8% of raw rows are exact duplicates on the 51 features and **PortScan is 98.8% redundant** (1,955 distinct vectors from 158,930 rows); 6 of the 51 deployed features (all Bulk features) are constant, so only 45 carry information, and `RST_Flag_Count` (binary, std 0.017) is never used by XGBoost #4 (TreeSHAP exactly zero); `Destination Port` is not among the deployed features; the file is a concatenation of capture-day files in which each attack type occupies a narrow contiguous window.

**Extra benign rows (interactive audit, not a reproducible script).** `cicids2017_cleaned.csv` contains 237,632 benign rows with no counterpart in `mydata.csv` (one contiguous block, rows 1,688,102–1,930,278 of that file); all of its attack rows match the raw file. Arithmetic identities of CICFlowMeter hold at similar rates for matched and extra rows, no column has >0.1% of extra values outside the matched-benign range, and the extras never exceed 10 significant digits, as for every attack day in the raw file itself (only the benign-only Monday block has up to 15 digits). This does **not** prove the extras are byte-identical to original CICFlowMeter output because the source rows are not in the bundle; the suspicion that one capture-day file is missing from `mydata.csv` is an inference, not a measurement. The audit helpers are in `src/astra_ml/audit.py`, but no single script reproduces every number above and no JSON of the audit is stored.

## 3. Evaluation design and leakage

Flows are grouped into 500-row chunks of file order (no timestamps or IPs exist in this release); every chunk goes wholly to train, validation or test (class-stratified, seed 42). Chunk-size sweep (LightGBM, 3 fold seeds, `results/chunk_size_sweep_summary.csv`):

| chunk size (rows) | groups | macro-F1 mean | sd |
|---|---|---|---|
| 1 | 2010006 | 0.9938 | 0.0014 |
| 20 | 100501 | 0.9913 | 0.0034 |
| 100 | 20101 | 0.9925 | 0.0024 |
| 500 | 4021 | 0.9933 | 0.0017 |
| 2000 | 1006 | 0.9942 | 0.0022 |
| 10000 | 202 | 0.9865 | 0.0060 |
| 50000 | 41 | 0.7202 | 0.1102 |
| 200000 | 11 | 0.3496 | 0.1865 |

Up to 2,000 rows the score is unchanged within seed noise; beyond 10,000 rows it collapses because whole attack windows move to the test fold (coverage loss, not leakage removal). 500 rows was chosen so every class occupies many chunks. Consequence: the chunk-grouped number measures mostly in-distribution performance, which is why section 6 adds harder protocols.

| split | rows | chunks | benign rows / chunks | bruteforce rows / chunks | ddos rows / chunks | dos rows / chunks | portscan rows / chunks |
|---|---|---|---|---|---|---|---|
| tr | 1,205,500 | 2411 | 1,000,723 / 2258 | 5,669 / 262 | 82,749 / 178 | 114,986 / 427 | 1,373 / 27 |
| val | 401,506 | 804 | 336,190 / 759 | 1,865 / 95 | 22,927 / 49 | 40,232 / 153 | 292 / 11 |
| dev | 1,607,006 | 3215 | 1,336,913 / 3017 | 7,534 / 357 | 105,676 / 227 | 155,218 / 580 | 1,665 / 38 |
| test | 403,000 | 806 | 340,372 / 766 | 1,616 / 83 | 22,336 / 49 | 38,386 / 141 | 290 / 6 |

Leakage scenarios (same models and split seed; `results/leakage_scenarios.json`): A = raw rows with duplicates, flow-level split; B = deduplicated, flow-level; C = deduplicated, chunk-grouped.

| scenario | model | macro-F1 | test rows with exact twin in train | PortScan test rows | PortScan F1 |
|---|---|---|---|---|---|
| A | lgbm | 0.9992 | 23.2% | 31,760 | 0.9998 |
| A | rf_shipped_style | 0.9979 | 23.2% | 31,760 | 0.9998 |
| B | lgbm | 0.9930 | 0.0% | 391 | 0.9703 |
| B | rf_shipped_style | 0.9934 | 0.0% | 391 | 0.9764 |
| C | lgbm | 0.9951 | 0.0% | 524 | 0.9866 |
| C | rf_shipped_style | 0.9924 | 0.0% | 524 | 0.9904 |

## 4. Tuning: 8 trials per family (not equal budgets)

Every family got **8 random-search trials** on the same class-capped training subsample (60,000 rows per class maximum, 187,042 rows) and the same 401,506 validation rows. The compute each family used is very different, so the budgets are **not equal**; ExtraTrees was dropped for compute and search spaces were trimmed (RF: 100/200 trees; XGBoost and LightGBM: 100–300 rounds). The shipped hyper-parameters were not candidates in the search.

| family | trials (aborted) | fit seconds (excl. validation prediction) | train rows / trial | best val macro-F1 | median |
|---|---|---|---|---|---|
| lr | 8 (0) | 89 | 187,042 | 0.8851 | 0.7793 |
| rf | 8 (0) | 1,506 | 187,042 | 0.9923 | 0.9899 |
| xgb | 8 (0) | 228 | 187,042 | 0.9912 | 0.9811 |
| lgbm | 8 (0) | 227 | 187,042 | 0.9919 | 0.9796 |
| dl | 8 (1) | 1,611 | 187,042 | 0.9714 | 0.9303 |

**DL cap.** The DL search had no time limit at first; trial 6 (a 4-block, width-512 residual network, 30 epochs) stalled, so a **600 s per-trial cap was added after trial 6 stalled** (a deviation introduced after seeing the stall). Trial 6 was aborted at exceeded 600.0s at epoch 17, step 1507/2730. The aborted trial was never evaluated in the original run; a re-run of the same config and seed under the same cap, stopped at step 1598/2730, scored 0.8254 validation macro-F1 (not used for ranking). **The DL conclusions hold only for the tested budget: one CPU, at most 600 s per trial, 8 trials.**

## 5. Selection (rule fixed in `docs/selection_rule.md` before any test number)

The rule: candidates = top-3 trials per family by in-distribution validation macro-F1; hard score = mean macro-F1 of leave-one-subtype-out on FTP-Patator, slowloris and Slowhttptest (these three are **selection folds**: their results are optimistic for the selected model); per family and overall the highest hard score wins, and **candidates within 0.002 of each other are decided by the higher in-distribution validation score** (the rule's tie-break). SSH-Patator, GoldenEye, Hulk and the block protocols were never used for selection.

| candidate | val F1 | hard score | Δ to top | F1 FTP-Patator | F1 DoS slowloris | F1 DoS Slowhttptest | held-out flagged FTP-Patator | held-out flagged DoS slowloris | held-out flagged DoS Slowhttptest |
|---|---|---|---|---|---|---|---|---|---|
| dl #7 | 0.9350 | 0.9405 | 0.0000 | 0.9594 | 0.9323 | 0.9299 | 0.95 | 0.70 | 0.33 |
| lgbm #3 | 0.9919 | 0.9369 | 0.0037 | 0.8350 | 0.9915 | 0.9841 | 0.01 | 1.00 | 0.34 |
| rf #4 | 0.9914 | 0.9352 | 0.0053 | 0.8333 | 0.9876 | 0.9848 | 0.00 | 0.65 | 0.34 |
| rf #1 | 0.9914 | 0.9349 | 0.0056 | 0.8331 | 0.9872 | 0.9845 | 0.00 | 0.64 | 0.33 |
| xgb #3 | 0.9902 | 0.9348 | 0.0057 | 0.8304 | 0.9911 | 0.9829 | 0.22 | 1.00 | 0.33 |
| rf #7 | 0.9923 | 0.9347 | 0.0058 | 0.8328 | 0.9877 | 0.9836 | 0.00 | 0.65 | 0.29 |
| xgb #4 | 0.9912 | 0.9345 | 0.0060 | 0.8329 | 0.9887 | 0.9819 | 0.00 | 0.88 | 0.30 |

Outcome: best overall = **dl** (hard score), best TreeSHAP-compatible = **XGBoost #4**; the in-distribution ranking alone would have chosen **rf**, so the two rankings disagree. Candidates within 0.002 are not distinguishable with three small folds. **The 0.0037 lead of DL #7 over the next candidate rests on one fold (FTP-Patator, where the tree candidates flag between 0% and 22% of the held-out flows); on slowloris the trees clearly beat it.** The detection columns (share of the held-out variant flagged as any threat) are report-only and were not used for selection.

## 6. Test-fold results and hard protocols

Final models are trained on **570,093 rows** (300,000-per-class cap of the dev chunks). The hard-protocol fits use the tuning-size subsample (60,000 per class, **about 187k rows**), so the final models and the protocol fits used different training sizes (e.g. DL #7 scores macro-F1 0.9740 as a final model but 0.9347 in the standard protocol). CIs are 95% percentile intervals from resampling 500-row chunks and capture data-sampling variability only, **not seed variability; every result is single-seed** (DL seed spread on GoldenEye detection was 6.8–11.8% in the diagnostics).

Test fold: 403,000 flows in 806 chunks; rows per class {'benign': 340372, 'bruteforce': 1616, 'ddos': 22336, 'dos': 38386, 'portscan': 290}; chunks per class {'benign': 766, 'bruteforce': 83, 'ddos': 49, 'dos': 141, 'portscan': 6}. **PortScan has only 6 chunks, so its intervals are very wide.**

| model | macro-F1 [95% CI] | MCC | benign FPR [CI] | PortScan recall [CI] | PortScan precision [CI] | bruteforce precision | final fit s |
|---|---|---|---|---|---|---|---|
| lgbm | 0.9954 [0.9838, 0.9989] | 0.9985 | 0.03% [0.02, 0.04] | 0.976 [0.918, 1.000] | 0.990 [0.915, 1.000] | 0.998 | 128 |
| xgb_shipped_cfg | 0.9951 [0.9865, 0.9987] | 0.9979 | 0.05% [0.04, 0.06] | 0.969 [0.895, 1.000] | 0.996 [0.970, 1.000] | 0.998 | 34 |
| xgb | 0.9949 [0.9861, 0.9989] | 0.9973 | 0.07% [0.06, 0.08] | 0.966 [0.882, 1.000] | 1.000 [1.000, 1.000] | 0.998 | 39 |
| fusion_shipped_cfg | 0.9947 [0.9861, 0.9984] | 0.9969 | 0.09% [0.07, 0.10] | 0.969 [0.895, 1.000] | 0.996 [0.970, 1.000] | 0.996 | - |
| rf_shipped_cfg | 0.9936 [0.9837, 0.9979] | 0.9947 | 0.06% [0.05, 0.08] | 0.966 [0.882, 1.000] | 0.996 [0.970, 1.000] | 0.999 | 60 |
| fusion_tuned_rf_xgb | 0.9883 [0.9699, 0.9974] | 0.9959 | 0.08% [0.07, 0.10] | 0.972 [0.906, 1.000] | 0.993 [0.948, 1.000] | 0.937 | - |
| rf | 0.9882 [0.9696, 0.9974] | 0.9953 | 0.05% [0.04, 0.07] | 0.972 [0.906, 1.000] | 0.993 [0.948, 1.000] | 0.938 | 131 |
| dl_cnn | 0.9777 [0.9415, 0.9858] | 0.9900 | 0.26% [0.23, 0.30] | 0.972 [0.906, 1.000] | 0.937 [0.650, 0.992] | 0.903 | 135 |
| dl | 0.9740 [0.9308, 0.9827] | 0.9885 | 0.34% [0.28, 0.40] | 0.976 [0.918, 1.000] | 0.919 [0.597, 0.983] | 0.892 | 128 |
| lr | 0.9444 [0.8686, 0.9633] | 0.9571 | 1.20% [1.11, 1.29] | 0.897 [0.636, 1.000] | 0.800 [0.349, 0.906] | 0.928 | 40 |

The 1D-CNN (`dl_cnn`) was **not part of the 8-trial tuning**: it is one hand-chosen configuration (16 channels, 2 conv layers over the 51 feature positions, no search) and did not take part in the selection rule.

### XGBoost #4

| protocol | test flows | macro-F1 [CI] | Δ vs standard | recall benign | recall bruteforce | recall ddos | recall dos | recall portscan | held-out variant: flagged-any / own class |
|---|---|---|---|---|---|---|---|---|---|
| standard_chunk_holdout | 403,000 | 0.9946 [0.986, 0.998] | +0.0000 | 0.999 | 0.997 | 0.998 | 1.000 | 0.972 |  |
| loso:FTP-Patator (selection fold) | 407,975 | 0.8290 [0.814, 0.843] | -0.1655 | 0.999 | 0.099 | 0.998 | 1.000 | 0.969 | 0.2% [0.0, 0.6] / 0.0% |
| loso:SSH-Patator | 405,559 | 0.8617 [0.810, 0.885] | -0.1328 | 0.999 | 0.232 | 0.998 | 1.000 | 0.969 | 1.0% [0.3, 1.9] / 0.4% |
| loso:DoS Hulk | 540,797 | 0.7303 [0.700, 0.770] | -0.2642 | 0.999 | 0.997 | 0.998 | 0.437 | 0.993 | 44.2% [43.1, 45.2] / 42.6% |
| loso:DoS GoldenEye | 411,586 | 0.9834 [0.973, 0.987] | -0.0112 | 0.999 | 0.997 | 0.998 | 0.903 | 0.976 | 55.9% [51.8, 59.9] / 55.9% |
| loso:DoS slowloris (selection fold) | 407,565 | 0.9935 [0.980, 0.997] | -0.0010 | 0.999 | 0.997 | 0.998 | 0.999 | 0.969 | 99.5% [99.0, 99.9] / 99.5% |
| loso:DoS Slowhttptest (selection fold) | 407,270 | 0.9845 [0.966, 0.991] | -0.0101 | 0.999 | 0.997 | 0.998 | 0.920 | 0.976 | 35.0% [21.0, 54.4] / 35.0% |
| block_classwise_last20 (confounded: all GoldenEye unseen) | 402,002 | 0.8533 [0.814, 0.904] | -0.1413 | 0.999 | 0.997 | 0.998 | 0.836 | 0.836 |  |
| block_subtype_last20 | 402,005 | 0.8739 [0.834, 0.930] | -0.1207 | 0.998 | 0.990 | 0.998 | 0.964 | 0.829 |  |

### DL #7

| protocol | test flows | macro-F1 [CI] | Δ vs standard | recall benign | recall bruteforce | recall ddos | recall dos | recall portscan | held-out variant: flagged-any / own class |
|---|---|---|---|---|---|---|---|---|---|
| standard_chunk_holdout | 403,000 | 0.9347 [0.869, 0.954] | +0.0000 | 0.994 | 0.989 | 0.998 | 0.994 | 0.972 |  |
| loso:FTP-Patator (selection fold) | 407,975 | 0.9173 [0.839, 0.935] | -0.0174 | 0.992 | 0.715 | 0.998 | 0.994 | 0.972 | 68.7% [66.9, 70.3] / 68.6% |
| loso:SSH-Patator | 405,559 | 0.8417 [0.761, 0.873] | -0.0930 | 0.996 | 0.231 | 0.998 | 0.994 | 0.972 | 1.1% [0.4, 2.0] / 0.3% |
| loso:DoS Hulk | 540,797 | 0.6191 [0.595, 0.650] | -0.3156 | 0.997 | 0.984 | 0.998 | 0.161 | 0.997 | 17.0% [15.6, 18.5] / 14.5% |
| loso:DoS GoldenEye | 411,586 | 0.8212 [0.755, 0.864] | -0.1135 | 0.994 | 0.988 | 0.998 | 0.783 | 0.972 | 10.1% [8.2, 12.2] / 3.4% |
| loso:DoS slowloris (selection fold) | 407,565 | 0.9240 [0.844, 0.944] | -0.0107 | 0.994 | 0.990 | 0.998 | 0.915 | 0.972 | 41.7% [37.8, 46.0] / 39.3% |
| loso:DoS Slowhttptest (selection fold) | 407,270 | 0.9285 [0.852, 0.949] | -0.0062 | 0.994 | 0.989 | 0.998 | 0.918 | 0.972 | 38.0% [23.4, 57.5] / 37.9% |
| block_classwise_last20 (confounded: all GoldenEye unseen) | 402,002 | 0.7668 [0.734, 0.802] | -0.1679 | 0.986 | 0.984 | 0.998 | 0.651 | 0.836 |  |
| block_subtype_last20 | 402,005 | 0.8140 [0.779, 0.866] | -0.1207 | 0.985 | 0.981 | 0.998 | 0.886 | 0.836 |  |

### 1D-CNN (untuned)

| protocol | test flows | macro-F1 [CI] | Δ vs standard | recall benign | recall bruteforce | recall ddos | recall dos | recall portscan | held-out variant: flagged-any / own class |
|---|---|---|---|---|---|---|---|---|---|
| standard_chunk_holdout | 403,000 | 0.9432 [0.872, 0.964] | +0.0000 | 0.995 | 0.999 | 0.998 | 0.995 | 0.972 |  |
| loso:FTP-Patator (selection fold) | 407,975 | 0.8753 [0.795, 0.895] | -0.0679 | 0.995 | 0.386 | 0.998 | 0.994 | 0.972 | 31.9% [30.4, 33.4] / 31.8% |
| loso:SSH-Patator | 405,559 | 0.8408 [0.758, 0.871] | -0.1023 | 0.997 | 0.232 | 0.998 | 0.994 | 0.972 | 0.9% [0.4, 1.6] / 0.4% |
| loso:DoS Hulk | 540,797 | 0.5732 [0.546, 0.605] | -0.3699 | 0.997 | 0.998 | 0.998 | 0.087 | 0.997 | 9.8% [8.7, 11.1] / 6.9% |
| loso:DoS GoldenEye | 411,586 | 0.7680 [0.748, 0.791] | -0.1751 | 0.995 | 0.999 | 0.998 | 0.787 | 0.972 | 54.5% [50.7, 58.1] / 4.7% |
| loso:DoS slowloris (selection fold) | 407,565 | 0.9292 [0.839, 0.950] | -0.0140 | 0.995 | 0.999 | 0.998 | 0.918 | 0.972 | 44.0% [39.0, 49.6] / 41.5% |
| loso:DoS Slowhttptest (selection fold) | 407,270 | 0.9337 [0.853, 0.955] | -0.0095 | 0.995 | 0.999 | 0.998 | 0.915 | 0.972 | 34.5% [23.1, 50.2] / 34.3% |
| block_classwise_last20 (confounded: all GoldenEye unseen) | 402,002 | 0.7418 [0.719, 0.761] | -0.2014 | 0.986 | 0.996 | 0.998 | 0.678 | 0.836 |  |
| block_subtype_last20 | 402,005 | 0.8078 [0.771, 0.861] | -0.1353 | 0.985 | 0.989 | 0.998 | 0.889 | 0.887 |  |

Unique test flows in `block_classwise_last20` (1401 chunks): per class {'benign': 335457, 'bruteforce': 1830, 'ddos': 25603, 'dos': 38721, 'portscan': 391}; per sub-type {'BENIGN': 335457, 'SSH-Patator': 1830, 'DDoS': 25603, 'DoS Hulk': 28439, 'DoS GoldenEye': 10282, 'PortScan': 391}. The dataset is deduplicated, so every flow is distinct. The class-wise 'last 20%' split is confounded for DoS: all 10,282 GoldenEye flows are in the test block and none in training (a disguised leave-one-subtype-out); the sub-type-wise split avoids this.

Unique test flows in `block_subtype_last20` (1254 chunks): per class {'benign': 335457, 'bruteforce': 1831, 'ddos': 25603, 'dos': 38723, 'portscan': 391}; per sub-type {'BENIGN': 335457, 'FTP-Patator': 1187, 'SSH-Patator': 644, 'DDoS': 25603, 'DoS Hulk': 34545, 'DoS GoldenEye': 2057, 'DoS slowloris': 1075, 'DoS Slowhttptest': 1046, 'PortScan': 391}. The dataset is deduplicated, so every flow is distinct. 

## 7. Matched benign false-alarm rate (variant detection, out-of-scope, unseen-day)

Raw flagged shares depend on each model's operating point. For each model the threshold on `1 − P(benign)` is set on the **held-out benign flows of the same protocol (never in training)** so that they produce 0.1%, 0.5% or 1% false alarms; `results/matched_fpr_*.json` store the thresholds, achieved rates and chunk-bootstrap CIs. Rates above 1% (e.g. the 2.0–2.4% of the independent MLP/CNN) were not evaluated.

| held-out variant | model | benign FPR at argmax | flagged at argmax | @0.1% FPR | @0.5% FPR | @1% FPR | 95% CI @0.5% |
|---|---|---|---|---|---|---|---|
| DoS GoldenEye | best_overall_dl | 0.57% | 10.1% | 3.7% | 10.0% | 13.2% | [8.2, 12.1] |
| DoS GoldenEye | best_xgb | 0.09% | 55.9% | 56.0% | 64.9% | 77.4% | [60.3, 69.4] |
| DoS GoldenEye | cnn_untuned | 0.46% | 54.5% | 44.0% | 56.9% | 70.1% | [53.1, 60.5] |
| SSH-Patator | best_overall_dl | 0.41% | 1.1% | 0.4% | 1.2% | 1.3% | [0.5, 2.1] |
| SSH-Patator | best_xgb | 0.11% | 1.0% | 1.0% | 1.3% | 1.4% | [0.5, 2.4] |
| SSH-Patator | cnn_untuned | 0.34% | 0.9% | 0.6% | 1.0% | 7.5% | [0.5, 1.7] |
| FTP-Patator (sel. fold) | best_overall_dl | 0.83% | 68.7% | 0.1% | 64.8% | 72.0% | [62.9, 66.5] |
| FTP-Patator (sel. fold) | best_xgb | 0.11% | 0.2% | 0.2% | 27.1% | 51.2% | [25.4, 29.1] |
| FTP-Patator (sel. fold) | cnn_untuned | 0.49% | 31.9% | 31.7% | 31.9% | 32.0% | [30.5, 33.4] |
| DoS Hulk | best_overall_dl | 0.29% | 17.0% | 5.3% | 20.3% | 24.6% | [18.8, 21.9] |
| DoS Hulk | best_xgb | 0.08% | 44.2% | 47.9% | 84.4% | 90.3% | [83.3, 85.5] |
| DoS Hulk | cnn_untuned | 0.27% | 9.8% | 3.1% | 14.3% | 22.2% | [13.2, 15.6] |
| DoS slowloris (sel. fold) | best_overall_dl | 0.58% | 41.7% | 40.3% | 41.7% | 72.2% | [37.8, 45.7] |
| DoS slowloris (sel. fold) | best_xgb | 0.10% | 99.5% | 90.5% | 99.7% | 99.8% | [99.4, 100.0] |
| DoS slowloris (sel. fold) | cnn_untuned | 0.46% | 44.0% | 41.5% | 44.0% | 79.1% | [39.4, 49.7] |
| DoS Slowhttptest (sel. fold) | best_overall_dl | 0.56% | 38.0% | 34.9% | 37.9% | 38.1% | [24.8, 57.5] |
| DoS Slowhttptest (sel. fold) | best_xgb | 0.08% | 35.0% | 35.5% | 39.1% | 92.7% | [26.0, 58.4] |
| DoS Slowhttptest (sel. fold) | cnn_untuned | 0.45% | 34.5% | 31.8% | 34.8% | 37.7% | [24.5, 50.6] |

Out-of-scope attack types (never trained on), detection at fixed benign FPR (threshold set on test-fold benign flows):

| out-of-scope type | model | @0.1% | @0.5% | @1% |
|---|---|---|---|---|
| Bot (n=1437) | lr | 0.0% | 0.0% | 0.9% |
| Bot (n=1437) | rf | 0.0% | 0.1% | 0.2% |
| Bot (n=1437) | xgb | 0.0% | 0.0% | 0.0% |
| Bot (n=1437) | lgbm | 0.0% | 0.5% | 0.5% |
| Bot (n=1437) | dl | 0.0% | 0.0% | 0.0% |
| Bot (n=1437) | rf_shipped_cfg | 0.0% | 0.1% | 0.3% |
| Bot (n=1437) | xgb_shipped_cfg | 0.0% | 0.0% | 0.0% |
| Bot (n=1437) | dl_cnn | 0.0% | 0.0% | 0.1% |
| Web Attack Brute Force (n=1470) | lr | 0.0% | 0.0% | 0.1% |
| Web Attack Brute Force (n=1470) | rf | 82.4% | 89.9% | 94.6% |
| Web Attack Brute Force (n=1470) | xgb | 14.2% | 90.6% | 91.6% |
| Web Attack Brute Force (n=1470) | lgbm | 91.6% | 91.8% | 91.9% |
| Web Attack Brute Force (n=1470) | dl | 82.4% | 86.6% | 86.6% |
| Web Attack Brute Force (n=1470) | rf_shipped_cfg | 35.1% | 88.4% | 91.1% |
| Web Attack Brute Force (n=1470) | xgb_shipped_cfg | 89.4% | 91.6% | 91.6% |
| Web Attack Brute Force (n=1470) | dl_cnn | 82.5% | 86.6% | 86.7% |
| Web Attack XSS (n=652) | lr | 0.0% | 0.2% | 0.5% |
| Web Attack XSS (n=652) | rf | 92.2% | 93.9% | 94.2% |
| Web Attack XSS (n=652) | xgb | 5.2% | 88.2% | 93.4% |
| Web Attack XSS (n=652) | lgbm | 93.9% | 94.3% | 94.6% |
| Web Attack XSS (n=652) | dl | 92.2% | 93.7% | 94.2% |
| Web Attack XSS (n=652) | rf_shipped_cfg | 43.9% | 93.9% | 94.5% |
| Web Attack XSS (n=652) | xgb_shipped_cfg | 87.3% | 93.4% | 93.9% |
| Web Attack XSS (n=652) | dl_cnn | 92.3% | 93.6% | 94.3% |
| Web Attack Sql Injection (n=21) | lr | 0.0% | 14.3% | 38.1% |
| Web Attack Sql Injection (n=21) | rf | 14.3% | 95.2% | 95.2% |
| Web Attack Sql Injection (n=21) | xgb | 81.0% | 100.0% | 100.0% |
| Web Attack Sql Injection (n=21) | lgbm | 100.0% | 100.0% | 100.0% |
| Web Attack Sql Injection (n=21) | dl | 9.5% | 52.4% | 61.9% |
| Web Attack Sql Injection (n=21) | rf_shipped_cfg | 9.5% | 85.7% | 95.2% |
| Web Attack Sql Injection (n=21) | xgb_shipped_cfg | 95.2% | 100.0% | 100.0% |
| Web Attack Sql Injection (n=21) | dl_cnn | 38.1% | 76.2% | 85.7% |
| Heartbleed (n=11) | lr | 0.0% | 0.0% | 0.0% |
| Heartbleed (n=11) | rf | 0.0% | 0.0% | 63.6% |
| Heartbleed (n=11) | xgb | 0.0% | 0.0% | 0.0% |
| Heartbleed (n=11) | lgbm | 0.0% | 63.6% | 63.6% |
| Heartbleed (n=11) | dl | 0.0% | 0.0% | 0.0% |
| Heartbleed (n=11) | rf_shipped_cfg | 0.0% | 0.0% | 36.4% |
| Heartbleed (n=11) | xgb_shipped_cfg | 0.0% | 0.0% | 0.0% |
| Heartbleed (n=11) | dl_cnn | 0.0% | 0.0% | 0.0% |

Unseen-day benign flows (the 184,874 benign flows that remain of the 237,632 extra rows in `cicids2017_cleaned.csv` after removing exact twins of training rows on the 39 shared features and duplicates among themselves, models retrained on those 39 features): false-alarm rate on them at thresholds that give 0.1/0.5/1% on in-distribution test benign flows.

| model | @0.1% | @0.5% [CI] | @1% | chunks |
|---|---|---|---|---|
| dl | 3.02% | 3.41% [2.65, 4.22] | 3.86% | 485 |
| dl_cnn | 2.96% | 3.41% [2.65, 4.21] | 3.84% | 485 |
| lgbm | 2.94% | 3.42% [2.66, 4.22] | 4.07% | 485 |
| lr | 2.63% | 3.61% [2.85, 4.39] | 4.49% | 485 |
| rf | 3.00% | 3.82% [3.06, 4.61] | 4.38% | 485 |
| rf_shipped_cfg | 2.95% | 3.70% [2.94, 4.52] | 4.29% | 485 |
| xgb | 0.23% | 3.37% [2.60, 4.16] | 3.95% | 485 |
| xgb_shipped_cfg | 0.24% | 3.48% [2.71, 4.29] | 3.92% | 485 |

Reading: at matched false-alarm rates the apparent robustness of XGBoost on out-of-scope Web attacks and on unseen-day benign traffic at its default threshold is mostly an operating-point effect; from 0.5% upward every model family raises about 3.4–4.5% false alarms on the unseen day, and the Bot flows are essentially undetectable for all models. Heartbleed has 11 flows and is inconclusive.

## 8. Comparison with the independent pipeline (SSH-Patator / GoldenEye)

Independent numbers supplied by the reviewer: SSH-Patator flagged ≈1%; GoldenEye 11–56% (trees), 70–81% (MLP, CNN+attention), 1D-CNN 60.7% at 0.35% benign false alarms. Mine: SSH-Patator matches (XGBoost 1.0%, DL 1.1% flagged). GoldenEye matches for trees (XGBoost 55.9%), **not for my MLP (DL #7: 10.1%)**. At matched false-alarm rates DL stays at 10.0% (0.5%) and 13.2% (1%), so the operating point (up to 1%) does not explain the gap; my untuned 1D-CNN flags 54.5% at its own 0.46% false-alarm rate, close to the independent 1D-CNN, so **architecture matters in my pipeline too**. Factor tests on DL (3 seeds each; `results/ssh_golden_diagnostics.jsonl`):

| family | held-out | variant | flagged mean (seeds) |
|---|---|---|---|
| dl | DoS GoldenEye | B0_all_rows_except_held | 8.5% (11.8, 6.9, 6.8) |
| dl | DoS GoldenEye | V1_cap50k | 8.5% (12.3, 4.1, 9.1) |
| dl | DoS GoldenEye | V2_first80pct_window | 25.7% (15.2, 26.0, 36.0) |
| dl | DoS GoldenEye | V3_keep_conflict_vectors | 11.3% (9.9, 12.1, 11.8) |
| dl | DoS GoldenEye | V4_8_epochs | 8.0% (12.7, 9.7, 1.6) |
| dl | DoS GoldenEye | V5_no_class_weights | 4.0% (5.7, 5.0, 1.3) |
| dl | DoS GoldenEye | V6_all_independent_factors | 4.3% (8.8, 2.7, 1.4) |
| xgb | DoS GoldenEye | B0_all_rows_except_held | 56.0% (55.4, 57.3, 55.4) |
| xgb | DoS GoldenEye | V2_first80pct_window | 57.3% (58.2, 58.3, 55.2) |
| xgb | DoS GoldenEye | V6_all_independent_factors | 56.8% (56.8, 54.9, 58.7) |
| dl | SSH-Patator | B0_all_rows_except_held | 1.2% (1.2, 1.1, 1.3) |
| dl | SSH-Patator | V2_first80pct_window | 1.0% (1.0, 0.9, 1.3) |
| dl | SSH-Patator | V6_all_independent_factors | 0.9% (1.1, 0.6, 1.1) |

None of the four factors named by the independent pipeline (50k cap, first-80% window, keeping the 129 conflict vectors, 8 epochs) or class weighting explains the MLP gap; the first-80% window raises it most (25.7% mean, range 15.2–36.0%). Untested hypotheses: input preprocessing (mine: signed-log, standardisation, clip ±10) and the exact architecture.

## 9. Why in-distribution validation was a poor guide

Hyper-parameter differences (tuned vs shipped; from `results/selection.json` and `src/astra_ml/models.py`):

- **RF #7 vs shipped RF** — `class_weight` sqrt vs balanced; `max_features` 0.3 vs sqrt; `min_samples_leaf` 2 vs 1 (and an unintended 1,000-row difference in per-tree bootstrap size, 186,000 vs 187,000, from how I derived `max_samples`). The number of trees and `max_depth` are identical.
- **XGBoost #4 vs shipped XGBoost** — `learning_rate` 0.079 vs 0.1; `subsample` 0.6 vs 0.8; `colsample_bytree` 0.5 vs 0.8. Rounds (100), depth (6), `min_child_weight` and `reg_lambda` are identical.

The tuned RF #7 scored the best validation macro-F1 of all candidates (0.9923) yet 0.9882 on the test fold versus 0.9936 for the shipped-style RF (bruteforce precision 0.938 vs 0.999). **All 103 of its DoS→bruteforce errors are DoS Slowhttptest flows in a single 500-row chunk of the test fold** (the shipped RF makes none; XGBoost makes none). One cluster of 103 flows in one chunk decides that difference, which validation chunks could not foresee; the CIs of the two RFs overlap. The tuned XGBoost #4 and the shipped XGBoost are indistinguishable on the test fold (0.9949 vs 0.9951). This is evidence that the in-distribution validation score is a poor guide; the selection rule was **not** changed.

## 10. Probes

Feature-group ablation (XGBoost #4 config, 187k-row training, single seed; removing the six constant Bulk features changed the score by −0.0005 / −0.0038, so differences below about 0.004 are noise):

| removed group | #features | standard macro-F1 | Δ | sub-type block macro-F1 | Δ |
|---|---|---|---|---|---|
| inter-arrival times (IAT) | 12 | 0.9939 | -0.0007 | 0.8674 | -0.0065 |
| active/idle times | 5 | 0.9946 | +0.0000 | 0.8718 | -0.0021 |
| packet-length statistics | 9 | 0.9931 | -0.0015 | 0.8614 | -0.0125 |
| TCP flag features | 6 | 0.9916 | -0.0029 | 0.8709 | -0.0030 |
| headers / TCP window / segment | 6 | 0.9837 | -0.0109 | 0.8496 | -0.0243 |
| duration, volume and rates | 7 | 0.9931 | -0.0014 | 0.8748 | +0.0009 |
| bulk features (constant here) | 6 | 0.9941 | -0.0005 | 0.8701 | -0.0038 |

Baselines (no group removed): standard 0.9946, sub-type block 0.8739.

TreeSHAP (exact, XGBoost #4, mean |SHAP| over true-class test flows): top features per class: benign: Init_Win_bytes_backward (0.42), Bwd_Packet_Length_Max (0.30), Bwd_Packet_Length_Min (0.29); bruteforce: Bwd_Header_Length (1.58), Packet_Length_Mean (0.68), Packet_Length_Variance (0.65); ddos: Fwd_Packet_Length_Max (1.86), Total_Length_of_Fwd_Packets (0.89), Fwd_Packet_Length_Mean (0.73); dos: Init_Win_bytes_backward (1.64), Flow_IAT_Max (0.96), Fwd_IAT_Std (0.32); portscan: Packet_Length_Mean (1.58), Fwd_Packet_Length_Mean (0.98), Bwd_Packet_Length_Min (0.54). Zero-importance features: ['RST_Flag_Count', 'Fwd_Avg_Bytes/Bulk', 'Fwd_Avg_Packets/Bulk', 'Fwd_Avg_Bulk_Rate', 'Bwd_Avg_Bytes/Bulk', 'Bwd_Avg_Packets/Bulk', 'Bwd_Avg_Bulk_Rate'].

## 11. Limitations and deployment notes

- Single seed everywhere; group-bootstrap CIs do not include training-seed variance. The test fold is one 20% fold; PortScan has 290 flows in 6 chunks.
- No timestamps or IPs: chunking by file order is only a proxy for time and sessions. Residual leakage between adjacent chunks cannot be excluded.
- CIC-IDS-2017 label noise is not corrected; 129 conflicting vectors were dropped, others may remain. The raw file appears to lack one capture day of benign traffic (inference, section 2).
- The hard protocols train on ~187k rows while the final models use 570,093 rows; hyper-parameters were selected on validation rows that overlap the hard-protocol test blocks (a mild selection effect) and the three selection folds are marked.
- The DL conclusions hold only for one CPU, ≤600 s per trial, 8 trials; the 1D-CNN was never tuned. The independent pipeline's CNN+attention was not reproduced.
- Shipped artifacts: the three scikit-learn pickles in `artifacts/` were written by scikit-learn 1.8.0 although `requirements.txt` pins 1.5.2 (loading works with warnings). `app/explain.py` is coupled to XGBoost TreeSHAP, so only XGBoost models are drop-in explainable; `THREAT_LABELS` in the API lists six classes while the shipped label encoder has five. DL/CNN weights (NumPy `.npz`) would need a new inference path in the API; nothing in the API was changed and the API tests were not run (a minimal load check of every exported model is in `results/export_load_check.json`).
- Exported models: `models/astra_v2/README.md` (sha256 of every file, hyper-parameters, regeneration script).
- Not done / not claimed: no novelty claim; the API test suite with `ARTIFACTS_DIR` was deliberately not run; the six numbered notebooks in `notebooks/honest_eval/` only display and plot the committed `results/` files (`RERUN = False` by default); recomputing a stage takes hours on one CPU (stage runner: `scripts/run_stage.py`, model regeneration: `scripts/regenerate_models.sh`).
