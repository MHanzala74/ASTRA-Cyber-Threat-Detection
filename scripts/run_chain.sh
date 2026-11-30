#!/usr/bin/env bash
# Resumable chain for the remaining stages (each stage skips finished work).
cd "$(dirname "$0")/.."
. /home/claude/venv/bin/activate
export ASTRA_FINAL_NAMES="${ASTRA_FINAL_NAMES:-dl,xgb,rf,lgbm,lr,rf_shipped_cfg,xgb_shipped_cfg,dl_cnn}"
python scripts/run_stage.py final report
python scripts/run_stage.py extras
python scripts/run_stage.py hardscores
python scripts/run_stage.py probes
python scripts/run_stage.py fpr
