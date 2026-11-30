#!/usr/bin/env bash
# Regenerate models/astra_v2/ from scratch (about 15 minutes on one CPU after the data is prepared).
# Needs: the data zip (public release asset), two virtualenvs (requirements-ml.txt and requirements-dl.txt).
set -e
cd "$(dirname "$0")/.."
export ASTRA_WORK_DIR="${ASTRA_WORK_DIR:-$PWD/work_cache}"; mkdir -p "$ASTRA_WORK_DIR" data
[ -f data/MachineLearningCVE.zip ] || curl -L -o data/MachineLearningCVE.zip \
  https://github.com/MHanzala74/ASTRA-Cyber-Threat-Detection/releases/download/data-v1/MachineLearningCVE.zip
echo "3b041ba5cc88143181d7527c03a0545d810b3b7db77d17c70244a160f2da3aee  data/MachineLearningCVE.zip" | sha256sum -c -
unzip -o -q data/MachineLearningCVE.zip mydata.csv -d data
python -m venv venv_ml && venv_ml/bin/pip install -q -r requirements-ml.txt
python -m venv venv_dl && venv_dl/bin/pip install -q -r requirements-dl.txt
export ASTRA_DL_PYTHON="$PWD/venv_dl/bin/python" ASTRA_RAW_CSV="$PWD/data/mydata.csv"
venv_ml/bin/python -c "import sys; sys.path.insert(0,'src'); from astra_ml import data; data.prepare('data/mydata.csv', '$ASTRA_WORK_DIR/dataset.npz')"
# selection.json is committed (the decision was made before any test-fold number); the final fits reuse it
ASTRA_FINAL_NAMES=xgb,rf,lgbm,xgb_shipped_cfg venv_ml/bin/python scripts/run_stage.py final
venv_ml/bin/python scripts/run_stage.py export loadcheck
