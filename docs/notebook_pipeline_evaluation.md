# Evaluation of the notebook pipeline

All numbers in this document were produced by the notebooks in `notebooks/pipeline/` and are stored as JSON in
`results/notebooks_pipeline/`. Nothing here was estimated by hand. Read the limitations (section 7) before quoting any number.

## 1. Setup

* **Data:** `mydata_cleaned.csv` (CIC-IDS-2017, 2,537,984 rows, restricted to the five ASTRA classes), 51 CICFlowMeter features.
* **Cleaning:** 2,650 rows with NaN/Inf dropped, then 525,070 exact duplicate rows (features + class) dropped.
  Rows are kept in file (capture) order.
* **Libraries:** scikit-learn 1.5.2, xgboost 2.1.1, pandas 2.2.3, numpy 2.1.3, Python 3.12.3
  (the versions pinned by the API). Notebooks 06 and 07 additionally use LightGBM 4.7.0 and TensorFlow 2.21.0 (CPU).
* **Hardware:** one CPU core, 4 GB RAM, no GPU. Single run, single seed (42) for everything: **no confidence intervals**.

| class | rows after cleaning |
|---|---|
| benign | 1,677,414 |
| bruteforce | 9,150 |
| ddos | 128,014 |
| dos | 193,730 |
| portscan | 1,956 |

PortScan collapses from 158,930 rows to 1,956 because its flows are identical in these 51 features (the
destination port, which differs, is not a feature). Its test sets are therefore very small (about 390 rows).

## 2. Random 80/20 split (notebooks 01-04)

Stratified split, 1,608,211 training and 402,053 test rows, `RobustScaler` fitted on the training split, no resampling,
all training rows used. Random Forest and XGBoost use the hyperparameters of the shipped API models.

| model | accuracy (%) | macro-F1 (%) | macro-recall (%) |
|---|---|---|---|
| Random Forest | 99.937 | 99.56 | 99.37 |
| XGBoost | 99.947 | 99.53 | 99.30 |
| Ensemble (fusion rule) | 99.942 | 99.58 | 99.47 |

Per class (ensemble):

| class | precision (%) | recall (%) | F1 (%) | test rows |
|---|---|---|---|---|
| benign | 99.99 | 99.95 | 99.97 | 335,483 |
| bruteforce | 99.95 | 99.84 | 99.89 | 1,830 |
| ddos | 99.98 | 99.94 | 99.96 | 25,603 |
| dos | 99.54 | 99.94 | 99.74 | 38,746 |
| portscan | 98.96 | 97.70 | 98.33 | 391 |

Differences of a few hundredths of a point between the models are **not** meaningful: an earlier run of the same notebooks with
newer library versions (scikit-learn 1.9.1, xgboost 3.4.1) gave a different ordering of the three models' macro-F1.

## 3. Why the random split is optimistic (notebook 05)

Flows from the same attack period appear on both sides of a random split. Two harder tests with the same models:

* **Temporal split:** per class, the first 80% of its rows (file order) train, the last 20% test. Training is capped at 200,000 rows per class.
* **Unseen variants:** DoS GoldenEye and SSH-Patator are removed from training; the other rows use the temporal split.

| model | accuracy (%) | macro-F1 (%) | macro-recall (%) | PortScan precision (%) | DoS recall (%) |
|---|---|---|---|---|---|
| random_forest | 97.41 | 84.73 | 91.19 | 27.4 | 74.8 |
| xgboost | 98.29 | 84.69 | 92.98 | 21.8 | 83.7 |
| ensemble | 98.32 | 85.99 | 93.27 | 27.1 | 84.5 |

Support in the temporal test set: benign 335,483, bruteforce 1,830, ddos 25,603, dos 38,746, portscan 392.
The main errors of the ensemble are 5,126 DoS flows classified as benign and 872 DoS flows classified as PortScan.

**Attack variants never seen in training:**

| held-out attack | model | flows | classified as the right class (%) | passed as benign (%) |
|---|---|---|---|---|
| dos goldeneye | random_forest | 10,282 | 33.0 | 67.0 |
| dos goldeneye | xgboost | 10,282 | 56.3 | 43.7 |
| dos goldeneye | ensemble | 10,282 | 56.3 | 43.7 |
| ssh-patator | random_forest | 3,219 | 0.3 | 99.7 |
| ssh-patator | xgboost | 3,219 | 0.0 | 100.0 |
| ssh-patator | ensemble | 3,219 | 0.3 | 99.6 |

**Caveat:** in the temporal split the last 20% of the DoS rows probably contains a large share of one attack variant (GoldenEye is about a quarter of all DoS rows; the row order was not checked variant by variant), so this split can mix time drift with variant shift.
It shows that performance drops sharply when the test traffic differs from the training traffic, not which of the two causes it.

## 4. Model benchmark (notebook 06)

Seven models under the three protocols (random, temporal, unseen), trained on at most 50,000 rows per class
(about 159,000 training rows); the test sets are never capped. Neural networks use a signed-log transform of the robust-scaled features,
class-balanced sample weights and 8 epochs with no tuning. Tree models use default-like hyperparameters (XGBoost: the shipped ones).

| model | random macro-F1 (%) | temporal macro-F1 (%) | unseen macro-F1 (%) | fit time, random protocol (s) |
|---|---|---|---|---|
| rf | 99.29 | 82.19 | 85.89 | 31.4 |
| et | 97.99 | 80.39 | 85.33 | 7.7 |
| xgb | 99.14 | 85.11 | 85.73 | 9.2 |
| lgbm | 99.22 | 83.72 | 85.26 | 17.1 |
| mlp | 83.99 | 68.46 | 76.71 | 9.7 |
| cnn1d | 89.79 | 61.65 | 81.13 | 103.5 |
| cnn_attn | 77.26 | 64.23 | 74.56 | 271.6 |
| fusion_rf_xgb (ASTRA API) | 98.97 | 83.18 | 86.33 | - |
| soft_vote_all_models | 99.24 | 79.36 | 84.99 | - |

`fusion_rf_xgb` is the rule used by the API (agree: that label; one says benign: the other's threat label; two different threats: Random Forest);
`soft_vote_all_models` averages the probabilities of all seven models.

| model | benign false-alarm rate (%), temporal | attack recall (%), temporal | GoldenEye flagged (%), unseen | SSH-Patator flagged (%), unseen |
|---|---|---|---|---|
| rf | 0.27 | 87.57 | 40.8 | 0.8 |
| et | 0.37 | 82.47 | 10.8 | 0.3 |
| xgb | 0.14 | 92.06 | 55.6 | 0.9 |
| lgbm | 0.25 | 90.53 | 50.0 | 0.6 |
| mlp | 2.60 | 90.19 | 70.0 | 1.4 |
| cnn1d | 3.97 | 90.03 | 60.7 | 1.2 |
| cnn_attn | 2.52 | 90.16 | 81.2 | 1.6 |
| fusion_rf_xgb (ASTRA API) | 0.29 | 92.26 | 55.7 | 1.1 |
| soft_vote_all_models | 0.16 | 89.84 | 53.2 | 1.0 |

Observations (single seed): the tree ensembles are clearly ahead of the networks under every protocol, XGBoost is best under the temporal split,
and the fusion rule is never clearly better than the best single tree model. Because the networks were trained briefly and not tuned,
this is not evidence that deep learning cannot do better on this data.

## 5. Training mechanisms (notebook 07)

Protocol: *unseen variants* (training capped at 50,000 rows per class: 156,308 rows; seen-variant test set 399,355 rows;
13,501 unseen-variant rows). Robustness is measured on the whole seen-variant test set (macro-F1, %).

**Robust augmentation** (each training row plus one randomly perturbed copy: Gaussian noise 0.02-0.1 IQR, feature masking 5-20%, or both;
neural networks perturb each mini-batch):

| model | training | seen-test macro-F1 (%) | noise 0.05 IQR | noise 0.1 IQR | mask 10% | mask 20% | jitter ±5% | fit time (s) |
|---|---|---|---|---|---|---|---|---|
| xgb | baseline | 85.73 | 55.12 | 48.36 | 84.38 | 80.00 | 77.80 | 8.9 |
| xgb | augmented | 84.95 | 84.82 | 84.91 | 85.07 | 85.20 | 83.25 | 20.5 |
| rf | baseline | 85.89 | 55.43 | 50.62 | 84.92 | 78.64 | 86.03 | 29.1 |
| rf | augmented | 86.36 | 93.36 | 92.61 | 86.89 | 87.85 | 86.32 | 152.8 |
| cnn1d | baseline | 81.13 | 80.49 | 79.35 | 74.80 | 66.23 | 81.13 | 103.4 |
| cnn1d | augmented | 71.89 | 70.68 | 69.38 | 65.83 | 61.27 | 71.40 | 107.0 |

**Novelty gates and a confidence gate** (the alert fires if the supervised model says "attack" **or** the gate flags the flow; Isolation Forest and
autoencoder are trained on benign training flows only; every threshold flags 1% of held-out benign training flows):

| model | training | gate | benign false alarms (%) | seen-attack recall (%) | GoldenEye detected (%) | SSH-Patator detected (%) |
|---|---|---|---|---|---|---|
| xgb | baseline | none (supervised only) | 0.15 | 98.58 | 55.6 | 0.9 |
| xgb | baseline | isolation_forest | 1.17 | 98.65 | 55.6 | 0.9 |
| xgb | baseline | autoencoder | 1.09 | 98.72 | 59.2 | 0.9 |
| xgb | baseline | confidence | 2.05 | 99.70 | 81.1 | 1.6 |
| xgb | augmented | none (supervised only) | 0.22 | 99.06 | 54.2 | 1.1 |
| xgb | augmented | isolation_forest | 1.24 | 99.10 | 54.2 | 1.1 |
| xgb | augmented | autoencoder | 1.17 | 99.15 | 58.0 | 1.1 |
| xgb | augmented | confidence | 1.23 | 99.52 | 89.5 | 2.1 |
| rf | baseline | none (supervised only) | 0.24 | 97.72 | 40.8 | 0.8 |
| rf | baseline | isolation_forest | 1.25 | 97.75 | 40.8 | 0.8 |
| rf | baseline | autoencoder | 1.18 | 97.85 | 44.7 | 0.8 |
| rf | baseline | confidence | 3.69 | 99.97 | 86.4 | 4.7 |
| rf | augmented | none (supervised only) | 0.20 | 98.07 | 36.2 | 1.0 |
| rf | augmented | isolation_forest | 1.21 | 98.10 | 36.2 | 1.0 |
| rf | augmented | autoencoder | 1.14 | 98.19 | 40.1 | 1.0 |
| rf | augmented | confidence | 4.08 | 99.97 | 85.6 | 3.0 |
| cnn1d | baseline | none (supervised only) | 0.35 | 89.70 | 60.7 | 1.2 |
| cnn1d | baseline | isolation_forest | 1.33 | 89.72 | 60.7 | 1.2 |
| cnn1d | baseline | autoencoder | 1.26 | 89.82 | 64.2 | 1.2 |
| cnn1d | baseline | confidence | 1.24 | 94.86 | 66.2 | 2.8 |
| cnn1d | augmented | none (supervised only) | 2.47 | 98.30 | 84.2 | 1.5 |
| cnn1d | augmented | isolation_forest | 3.00 | 98.30 | 84.2 | 1.5 |
| cnn1d | augmented | autoencoder | 3.31 | 98.34 | 85.9 | 1.5 |
| cnn1d | augmented | confidence | 2.80 | 98.83 | 85.8 | 1.6 |

Findings:

* Augmentation makes the tree models far less sensitive to feature noise at a small cost (XGBoost) or no cost (Random Forest) on clean data,
  but Random Forest training time grows about five-fold.
* Augmentation **hurt** the 1D-CNN's macro-F1 while raising its attack recall and GoldenEye detection, at the price of more benign false alarms.
* The Isolation Forest and the autoencoder gates added at most about four points of GoldenEye detection, nothing for SSH-Patator, and increased benign false alarms by about one point.
* The confidence gate raised GoldenEye detection substantially, at the cost of more benign false alarms.
* **SSH-Patator stays almost undetected by every model and gate** (at most about 5%). This is consistent with these flows looking like benign traffic in the
  51 features, but that explanation was not tested.
* Unexplained: for the augmented Random Forest, macro-F1 under noise of 0.05 IQR is *higher* than on clean input. This was not investigated; do not read it as
  "noise improves the model".

## 6. Robustness and explanations of the baseline models (notebook 04)

Random-split models, evaluated on a random subset of 50,000 test rows (so PortScan has few rows and macro-F1 is noisy).

| perturbation | level | RF macro-F1 (%) | XGBoost macro-F1 (%) | ensemble macro-F1 (%) |
|---|---|---|---|---|
| raw jitter ± | 0.0 | 99.9 | 99.9 | 99.9 |
| raw jitter ± | 0.05 | 96.3 | 74.8 | 97.2 |
| raw jitter ± | 0.1 | 94.5 | 63.5 | 95.0 |
| raw jitter ± | 0.2 | 89.2 | 53.5 | 90.7 |
| raw jitter ± | 0.5 | 57.1 | 33.0 | 58.7 |
| Gaussian noise σ (IQR) | 0.0 | 99.9 | 99.9 | 99.9 |
| Gaussian noise σ (IQR) | 0.05 | 51.7 | 48.8 | 61.2 |
| Gaussian noise σ (IQR) | 0.1 | 36.6 | 35.1 | 44.9 |
| Gaussian noise σ (IQR) | 0.25 | 22.4 | 24.5 | 26.8 |
| Gaussian noise σ (IQR) | 0.5 | 18.9 | 22.4 | 22.8 |
| feature masking p | 0.0 | 99.9 | 99.9 | 99.9 |
| feature masking p | 0.05 | 97.3 | 95.3 | 97.9 |
| feature masking p | 0.1 | 90.0 | 90.1 | 92.8 |
| feature masking p | 0.2 | 71.7 | 79.5 | 81.9 |
| feature masking p | 0.3 | 44.8 | 65.8 | 68.0 |

TreeSHAP (exact, XGBoost `pred_contribs`) was run on a stratified sample of 400 flows per class. The additivity check
(softmax of the summed contributions versus `predict_proba`) differs by at most 2.4e-07. Stability of the top-5 features under perturbation
(same sample; it contains many attack flows, so "prediction unchanged" is lower than it would be on the natural class mix):

| perturbation | level | mean top-5 SHAP overlap (Jaccard) | prediction unchanged |
|---|---|---|---|
| gaussian_noise_sigma | 0.05 | 0.579 | 0.412 |
| gaussian_noise_sigma | 0.1 | 0.556 | 0.328 |
| gaussian_noise_sigma | 0.25 | 0.517 | 0.256 |
| gaussian_noise_sigma | 0.5 | 0.485 | 0.232 |
| feature_mask_prob | 0.05 | 0.907 | 0.966 |
| feature_mask_prob | 0.1 | 0.832 | 0.888 |
| feature_mask_prob | 0.2 | 0.723 | 0.732 |
| feature_mask_prob | 0.3 | 0.657 | 0.570 |

## 7. Limitations

* One dataset (CIC-IDS-2017), one seed, no confidence intervals, no cross-dataset test. PortScan has only about 390 unique test flows.
* The 99.9% accuracy of the random split should not be used as evidence of real-world performance (section 3).
* The temporal split is confounded with attack-variant shift (section 3).
* Notebooks 06 and 07 cap training rows per class; neural networks are untuned; the robustness sweeps use one noise draw per level.
* Neural-network augmentation and gates were tested only on the *unseen-variants* protocol.
* TreeSHAP explains XGBoost only (`app/explain.py`); a different winning model would need API changes.
* A separate audit of the data bundle (not verified or incorporated here) reported 129 feature vectors that carry two different
  labels, six constant `*Bulk*` features among the 51, and that grouped cross-validation with 500-row chunks gives almost the same macro-F1 as a flow-level split.
  Those points could change the numbers above and should be checked before publication.
* The models trained here are **not** the files in `artifacts/`; no artifact was replaced.

## 8. Reproduction

See `notebooks/README.md`. Wall-clock times on one core: notebook 02 about 12 minutes (no training cap), notebook 05 about 5 minutes,
notebooks 06 and 07 about 30 and 18 minutes.
