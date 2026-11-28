# Notebooks

```
notebooks/
├── requirements.txt
├── pipeline/            reproducible experiments on CIC-IDS-2017 (5 classes, 51 features)
│   ├── astra_common.py                      shared helpers (data loading, protocols, models, gates)
│   ├── 01_data_preparation.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_evaluation.ipynb
│   ├── 04_explainability_and_robustness.ipynb
│   ├── 05_stricter_evaluation.ipynb
│   ├── 06_model_benchmark.ipynb
│   └── 07_training_mechanisms.ipynb
└── experiments/         earlier exploratory comparison (different data, not the shipped models)
    └── 01_model_comparison_7class.ipynb
```

Results and an honest discussion of their limits are in `results/notebooks_pipeline/` and
`docs/notebook_pipeline_evaluation.md`. The notebooks are committed without outputs.

## Running

```bash
pip install -r notebooks/requirements.txt
export ASTRA_DATA_DIR=/path/to/folder/with/mydata_cleaned.csv     # PowerShell: $env:ASTRA_DATA_DIR="C:\path\to\folder"
export ASTRA_PIPELINE_DIR=notebooks/pipeline                       # lets notebooks 06/07 import astra_common.py
export ASTRA_WORK_DIR=astra_run                                    # outputs go here (git-ignored)
jupyter lab notebooks/pipeline
```

**Dataset.** `mydata_cleaned.csv` is CIC-IDS-2017 restricted to the five ASTRA classes (benign, bruteforce, ddos, dos,
portscan). It is available as `MachineLearningCVE.zip` in the GitHub release `data-v1` (the zip also contains other
files that are *not* used here). Put **only** that CSV in `ASTRA_DATA_DIR`: the notebooks read every `*.csv` in the folder.

Useful environment variables: `ASTRA_SMOKE=1` (5% sample, dry run only), `ASTRA_MAX_TRAIN_PER_CLASS`
(cap on training rows per class, `0` = no cap), `ASTRA_DROP_DUPLICATES` (`1` default), `ASTRA_NN_EPOCHS`,
`ASTRA_MODELS` (comma-separated, notebook 06).

## What each notebook does

| Notebook | Purpose |
|---|---|
| `01_data_preparation` | chunked, float32 loading; keep the 51 features; map labels to 5 classes; drop NaN/Inf rows and exact duplicates; stratified 80/20 split; `RobustScaler` fitted on the training split |
| `02_model_training` | Random Forest and XGBoost with the hyperparameters of the shipped API models; saves the four pickles to the work folder |
| `03_evaluation` | accuracy, macro/weighted P/R/F1, per-class report, confusion matrix, fusion-rule ablation, LaTeX tables |
| `04_explainability_and_robustness` | exact TreeSHAP (XGBoost `pred_contribs`), robustness to jitter / Gaussian noise / feature masking, stability of top-5 SHAP features |
| `05_stricter_evaluation` | temporal split (per class first 80% of rows train, last 20% test) and unseen attack variants (DoS GoldenEye, SSH-Patator removed from training) |
| `06_model_benchmark` | RF, ExtraTrees, XGBoost, LightGBM, MLP, 1D-CNN and CNN + self-attention under three protocols (random, temporal, unseen variants) |
| `07_training_mechanisms` | robust augmentation (noise + masking) and novelty gates (Isolation Forest, autoencoder, confidence gate) |

## Caveats to read before quoting any number

* Exact duplicates are removed *before* splitting. PortScan shrinks from 158,930 to about 1,956 rows because its flows are
  identical in these 51 features, so its test sets are tiny and its metrics are uncertain.
* The temporal split of notebook 05 uses the file order of the CSV (capture order). The last 20% of a class can contain a
  different attack variant than the first 80% (this was not checked variant by variant), so the split can mix time drift with variant shift.
* Notebooks 06 and 07 cap training rows per class (default 50,000) to run on one CPU; neural networks get only 8 epochs
  and no tuning, so their ranking here is not a verdict on deep learning for this data.
* Notebook 04 and the TreeSHAP code explain the XGBoost model only.

## `experiments/01_model_comparison_7class.ipynb`

An earlier exploratory comparison of Random Forest, LightGBM, XGBoost and CatBoost on a 2,520,590-row, 7-class,
32-feature dataset (`astra_processed_dataset.csv`, not included). Saved outputs are kept. It is **not** the pipeline behind
`artifacts/` (different features, scaler, classes and hyperparameters), and how `astra_processed_dataset.csv` was
derived from the raw CIC-IDS-2017 files has not been verified (an independent audit of the data bundle reported that
its values differ from the raw files; this was not re-checked here). Its metrics must not be quoted as the
performance of the shipped models.
