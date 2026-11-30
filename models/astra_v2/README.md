# models/astra_v2 — models of the honest-evaluation study (research artifacts, not deployed)

These files are **not** a replacement for `artifacts/` and the API was not changed. They exist so that every model compared in `docs/REPORT.md` can be reloaded.

## Training data

- Source: `mydata.csv` from the `data-v1` release (CIC-IDS-2017 `MachineLearningCVE`, 51 deployed CICFlowMeter features, 5 classes `benign, bruteforce, ddos, dos, portscan`).
- Cleaning (see `results/data_cleaning_report.json`): rows with NaN/Inf dropped, exact duplicate feature vectors dropped (first occurrence kept), 129 vectors carrying conflicting labels dropped, out-of-scope classes (Bot, Web Attack, Heartbleed) excluded. Result: 2,010,006 clean in-scope rows (benign 1,677,285; bruteforce 9,150; ddos 128,012; dos 193,604; portscan 1,955).
- Split: 500-row chunks, class-stratified grouped split (seed 42); the models were trained on the *dev* chunks only (80%); the test fold was never used for training or selection.
- **Final training set: 570,093 rows** (cap of 300,000 per class from the dev rows): benign 300,000, bruteforce 7,534, ddos 105,676, dos 155,218, portscan 1,665.

## Libraries

- scikit-learn: 1.5.2
- xgboost: 2.1.1
- lightgbm: 4.7.0
- numpy: 2.1.3
- deep learning: trained with jax 0.12.1 (CPU) in a separate venv; weights are plain NumPy arrays

All `.pkl` files were written with joblib under scikit-learn 1.5.2 / xgboost 2.1.1 (LightGBM 4.7.0 is not part of `requirements.txt`). **Correction:** an earlier commit shipped `label_encoder.pkl` as a byte copy of `artifacts/label_encoder.pkl`, which was pickled by scikit-learn 1.8.0 and raises `InconsistentVersionWarning` under 1.5.2; it was re-created from the five class names under scikit-learn 1.5.2 (new sha256 below). The DL/CNN `.npz` files contain no pickles.

## Input conventions

- Tree models (`xgb_*`, `rf_*`, `lgbm_*`) expect features **scaled with `scaler.pkl`** (RobustScaler fit on the dev rows), in the order of `app/models.py` `EXPECTED_COLS`.
- `dl7_weights.npz` and `cnn_weights.npz` take the **raw** 51 features and do their own preprocessing (signed log1p, standardisation, clipping to ±10); inference is plain NumPy (`src/astra_ml/dl_numpy.py`).
- Class order (label encoder / `classes_`): benign, bruteforce, ddos, dos, portscan.
- Only 45 of the 51 features vary (6 Bulk features are constant); XGBoost #4 additionally never uses `RST_Flag_Count`.

## Models and hyper-parameters

- **xgb_shipped_cfg.pkl** — `{"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1, "reg_lambda": 1.0, "class_weight": "none"}`
- **xgb_tuned_4.pkl** — `{"n_estimators": 100, "learning_rate": 0.07939780128071058, "max_depth": 6, "subsample": 0.6, "colsample_bytree": 0.5, "min_child_weight": 1, "reg_lambda": 1.0, "class_weight": "none"}`
- **rf_shipped_cfg.pkl** — `{"n_estimators": 100, "max_depth": null, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced", "max_samples": 187000}`  
  _shipped RF hyper-parameters, but each tree is grown on a bootstrap of 187,000 rows (`max_samples`) for compute; the shipped model had no such limit_
- **rf_tuned_7.pkl** — `{"n_estimators": 100, "max_depth": null, "min_samples_leaf": 2, "max_features": 0.3, "class_weight": "sqrt", "max_samples": 186000}`
- **lgbm_tuned.pkl** — `{"n_estimators": 300, "learning_rate": 0.04495488337454064, "num_leaves": 63, "min_child_samples": 10, "subsample": 1.0, "colsample_bytree": 0.5, "reg_lambda": 5.0, "class_weight": "none"}`
- **dl7_weights.npz** — `{"arch": "mlp", "n_layers": 2, "width": 256, "dropout": 0.1, "lr": 0.0036638767247688738, "weight_decay": 0.0, "batch_size": 2048, "epochs": 20, "class_weight": "sqrt"}`  
  _DL #7, chosen by the selection rule (docs/selection_rule.md)_
- **cnn_weights.npz** — `{"arch": "cnn", "channels": 16, "n_layers": 2, "kernel": 3, "width": 128, "dropout": 0.1, "lr": 0.002, "weight_decay": 0.0001, "batch_size": 1024, "epochs": 10, "class_weight": "sqrt"}`  
  _1D-CNN: **not part of the 8-trial tuning** (single hand-chosen configuration, no search)_

## Files and sha256

| file | MB | sha256 |
|---|---|---|
| cnn_weights.npz | 0.43 | `eecf6c19452f2cb7da2c70476a499026d706eb63db7dd4df5cc4f6cedc9b4094` |
| dl7_weights.npz | 0.34 | `b3882537993741ffd16adb0e59073e9e828b91833bd1fa420a9b8f4864706a72` |
| label_encoder.pkl | 0.0 | `794ca95212551b736447bc81890be91d3e35868fb0e92b5d0795528448375cbb` |
| lgbm_tuned.pkl | 3.88 | `8bd2c34673a7c6b269558171ab5b6b2da3b6fc1757e587d857cc8b1d97c1e8b0` |
| rf_shipped_cfg.pkl | 3.68 | `e5e57bcc6ffd431f4a92fa3eaa58c9f7cdf5bad3a7f6c4d66d45a36891253541` |
| rf_tuned_7.pkl | 2.81 | `5cf244fb267c3d82811b946892246ce55ead8e585269ab6d00985b8d01619c4b` |
| scaler.pkl | 0.0 | `4731308b142e78bb3f4f1ac4d3a65ac368f9471559f91811ba16a737c8cc3edf` |
| xgb_shipped_cfg.pkl | 0.4 | `ab5ca0124339ab696cec538f3772eae4f57f6a3541a9fc7ecdd46fe708fb375b` |
| xgb_tuned_4.pkl | 0.42 | `df482ead08587ecb031e127b279f42706ab260e91cba9701c1e180cd8001f9cb` |
| metadata.json | 0.004 | `a87b9f970cc4990c227b15d5ce4e5bf880b837e32b11c08c84cfcbb2aaa405a3` |

All files are far below the GitHub limit (largest ≈ 3.9 MB), so no release asset is needed.

## Regeneration

`scripts/regenerate_models.sh` rebuilds everything from the public data zip (about 15 minutes of single-CPU compute after the data is prepared). The DL/CNN refits use the same rows and seed 0 and are deterministic on CPU (the hard-protocol re-run reproduced earlier numbers exactly); sha256 of re-generated pickles may still differ because pickles embed library internals.

## Load check

`results/export_load_check.json`: every file loads, predicts on 5 test-fold rows, and keeps the class order; the NumPy DL/CNN inference matches the JAX probabilities to 5e-7 on 2,000 rows.
