# Model-selection rule (written before any test-fold evaluation)

Why a second criterion: the in-distribution validation score (chunk-grouped, deduplicated) is
nearly identical to a flow-level random split (see `results/chunk_size_sweep_summary.csv`), so it
mostly measures interpolation inside attack windows that training has already seen. A model that
looks best there may not be best when a variant is missing from training.

1. **Candidates.** For every family (LR, RF, XGBoost, LightGBM, DL) the 3 random-search trials with the
   highest in-distribution validation macro-F1 (inner-validation chunks).
2. **Hard score.** Leave-one-subtype-out on three subtypes: FTP-Patator, DoS slowloris, DoS Slowhttptest.
   For each held-out subtype `s`: train on a class-capped subsample (<= 60,000 rows per class) of the
   inner-train rows without `s`; evaluate on inner-validation rows plus the inner-train rows of `s`;
   fold score = macro-F1 over the five classes. Hard score = mean of the three folds.
   SSH-Patator, GoldenEye and Hulk are deliberately **not** used here, and neither are the block
   protocols or the final test fold, so those stay clean reporting folds. FTP-Patator, slowloris and
   Slowhttptest results in the final report are therefore marked "selection fold" (optimistic for the
   selected configuration).
3. **Choice per family.** Highest hard score among the candidates; if two candidates are within 0.002 of
   each other, the higher in-distribution validation score wins.
4. **Overall best** = the family whose chosen configuration has the highest hard score (same 0.002 tie rule).
   **Best TreeSHAP-compatible model** = the chosen XGBoost configuration (app/explain.py needs XGBoost).
5. Both rankings (in-distribution top-1 and hard-score top-1) are reported. If they disagree, the hard
   score decides, because the in-distribution scores of the top configurations are within noise of each other
   while the hard score separates them on the deployment-relevant risk (a variant missing from training).
