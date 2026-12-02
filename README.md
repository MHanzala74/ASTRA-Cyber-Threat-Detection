<div align="center">

# ASTRA
### Explainable cyber-threat detection with a hash-anchored audit log

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.1-informational)](https://xgboost.ai)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-informational)](https://lightgbm.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Solidity](https://img.shields.io/badge/Solidity-0.8.19-363636?logo=solidity&logoColor=white)](https://soliditylang.org)
[![Tests](https://img.shields.io/badge/tests-79%20passed-brightgreen)](#testing)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [How it works](#how-it-works)
3. [Models](#models)
4. [Audit log](#audit-log)
5. [Installation and quick start](#installation-and-quick-start)
6. [API](#api)
7. [Configuration](#configuration)
8. [Docker](#docker)
9. [Testing](#testing)
10. [Project structure](#project-structure)
11. [Limitations](#limitations)
12. [History and license](#history-and-license)

---

## Overview

ASTRA analyses network flows. When it detects a threat it records the event on a blockchain, so that the record cannot be altered afterwards without detection, and every logged threat comes with an explanation of why it was flagged.

- **Detection.** A FastAPI service classifies a flow (51 CICFlowMeter features) as `benign`, `bruteforce`, `ddos`, `dos` or `portscan`. You choose the model per request (`?model=`) or compare all of them.
- **Explanation.** The default model, `xgb_shipped_cfg`, is explained with TreeSHAP; so is `lgbm_tuned`. The explanation (top features with their SHAP values, the predicted class and its probability) is stored with the record. Models that cannot be explained (Random Forest, fusion) say so explicitly in the record; no explanation is invented.
- **Audit log.** For every detected threat the full record and its explanation go to an append-only journal, and their hashes go to the `ThreatLog` smart contract (one transaction per record). A verify endpoint recomputes the hashes and compares them with the chain, which detects changes to the journal.
- **Scope.** The API receives already-extracted flow features. There is no live packet capture here, and the recommended responses are text only (see [Limitations](#limitations)).

## How it works

<p align="center">
  <img src="docs/architecture.svg" alt="Fig. 1: ASTRA data flow" width="100%">
</p>

1. A client posts the 51 features of a flow to `/predict` (or `/predict/explain`, `/predict/compare`, `/predict/batch`, `/predict/csv`).
2. The registry scales the features and runs the chosen model. The response contains the verdict, confidence, severity and a recommended action (text).
3. If the verdict is a threat (or `LOG_BENIGN=true`), ASTRA builds an audit record. For explainable models it computes the TreeSHAP explanation and includes its hash in the record.
4. The record's keccak256 hash, the explanation hash, model id and version, verdict and a threat flag are written to `ThreatLog`. The full record and the explanation are appended to the journal (`data/audit_journal.jsonl`).
5. `GET /blockchain/verify/{id}` recomputes the hashes from the journal entry and compares them with the chain.

If no node is configured, detection works as usual and nothing is logged; `/api/v1/health` reports this.

## Models

Four models are served from `models/astra_v2/`. All numbers below are generated from files in `results/` (`python scripts/readme_tables.py`) and checked against this README by a test. They come from **one training seed** on CIC-IDS-2017 and one test fold; the intervals are bootstrap intervals over test chunks and do not include seed variation. The same cards, with their notes, are served by `GET /api/v1/models`.

| `?model=` | What it is |
|---|---|
| `xgb_shipped_cfg` | **Default.** XGBoost with the shipped hyper-parameters. Explained with TreeSHAP. |
| `lgbm_tuned` | LightGBM with tuned hyper-parameters. Explained with TreeSHAP (`pred_contrib`); additivity and agreement with `predict_proba` are tested. |
| `rf_shipped_cfg` | Random Forest, shipped hyper-parameters. Each tree is grown on a bootstrap sample of at most 187,000 rows (the model shipped before `astra_v2` had no such limit). **Not explainable here.** |
| `fusion_shipped_cfg` | Runs `rf_shipped_cfg` and `xgb_shipped_cfg` and combines their labels (agreement: that label; one says benign: the threat; two different threats: the RF label). No single probability. **Not explainable here.** |

**Test fold (in distribution).** On held-out chunks of the same data these models are statistically hard to tell apart.

<!-- BEGIN:models -->
| Model | Macro-F1 [95% CI] | Benign false-alarm rate [95% CI] | Attack detection rate | Explanation |
|---|---|---|---|---|
| `xgb_shipped_cfg` | 0.9951 [0.9865, 0.9987] | 0.05% [0.04%, 0.06%] | 99.96% | TreeSHAP (XGBoost pred_contribs) |
| `lgbm_tuned` | 0.9954 [0.9838, 0.9989] | 0.03% [0.02%, 0.04%] | 99.97% | TreeSHAP (LightGBM pred_contrib) |
| `rf_shipped_cfg` | 0.9936 [0.9837, 0.9979] | 0.06% [0.05%, 0.08%] | 99.45% | none |
| `fusion_shipped_cfg` | 0.9947 [0.9861, 0.9984] | 0.09% [0.07%, 0.10%] | 99.96% | none |

Test fold: 403,000 flows; single seed; source `results/final_test_metrics.json`.
<!-- END:models -->

**Benign traffic from an unseen capture period.** Thresholds were set so that benign flows from the training period raise the stated share of alarms; the same thresholds were then applied to benign flows from a capture period that is not in the training file.

<!-- BEGIN:unseen -->
| Model | threshold set for 0.1% in-period false alarms | threshold set for 0.5% in-period false alarms | threshold set for 1.0% in-period false alarms |
|---|---|---|---|
| `xgb_shipped_cfg` | 0.2% [0.2%, 0.3%] | 3.5% [2.7%, 4.3%] | 3.9% [3.1%, 4.7%] |
| `lgbm_tuned` | 2.9% [2.2%, 3.7%] | 3.4% [2.7%, 4.2%] | 4.1% [3.3%, 4.9%] |
| `rf_shipped_cfg` | 2.9% [2.2%, 3.7%] | 3.7% [2.9%, 4.5%] | 4.3% [3.5%, 5.1%] |
| `fusion_shipped_cfg` | not evaluated | not evaluated | not evaluated |

Share of benign flows from a capture period that is not in the training file that raise an alarm (95% CI over groups). Source `results/matched_fpr_unseen.json`.
<!-- END:unseen -->

**Classes the models were not trained on.**

<!-- BEGIN:outofscope -->
| Model | Bot (n=1,437) | Web Attack Brute Force (n=1,470) | Web Attack XSS (n=652) | Web Attack Sql Injection (n=21) | Heartbleed (n=11) |
|---|---|---|---|---|---|
| `xgb_shipped_cfg` | 0.0% | 16.9% | 14.3% | 71.4% | 0.0% |
| `lgbm_tuned` | 0.0% | 79.5% | 80.7% | 47.6% | 0.0% |
| `rf_shipped_cfg` | 0.0% | 1.7% | 1.1% | 9.5% | 0.0% |
| `fusion_shipped_cfg` | 0.0% | 16.9% | 14.3% | 71.4% | 0.0% |

Share of flows of classes the models were not trained on that are flagged as some threat. Source `results/out_of_scope_probe.json`.
<!-- END:outofscope -->

**Attack variants missing from training.** In-distribution scores say little about this. The study ran leave-one-variant-out protocols only for tuned XGBoost #4, the MLP and the 1D-CNN, so there are no such numbers for the four served models; the XGBoost #4 run is shown as an example of how much a missing variant can cost.

<!-- BEGIN:hard -->
| Protocol (tuned XGBoost #4, not served) | Macro-F1 [95% CI] | Change vs standard hold-out |
|---|---|---|
| `standard_chunk_holdout` | 0.9946 [0.986, 0.998] | +0.0000 |
| `loso:FTP-Patator` | 0.8290 [0.814, 0.843] | -0.1655 |
| `loso:SSH-Patator` | 0.8617 [0.810, 0.885] | -0.1328 |
| `loso:DoS Hulk` | 0.7303 [0.700, 0.770] | -0.2642 |
| `loso:DoS GoldenEye` | 0.9834 [0.973, 0.987] | -0.0112 |
| `loso:DoS slowloris` | 0.9935 [0.980, 0.997] | -0.0010 |
| `loso:DoS Slowhttptest` | 0.9845 [0.966, 0.991] | -0.0101 |
| `block_classwise_last20` | 0.8533 [0.814, 0.904] | -0.1413 |
| `block_subtype_last20` | 0.8739 [0.834, 0.930] | -0.1207 |

`loso:X` = trained without attack variant X. These runs exist only for tuned XGBoost #4, the MLP and the 1D-CNN, not for the four served models. Source `results/hard_protocols.jsonl`.
<!-- END:hard -->

Not served by the API: the MLP and 1D-CNN (their weights stay in `models/astra_v2/` for research; they had clearly higher benign false-alarm rates in the study), `rf_tuned_7` (one cluster of Slowhttptest errors) and `xgb_tuned_4`. Preferring XGBoost as the default is a judgement made after seeing test numbers, not a selection result; see `docs/REPORT.md` for the full study, its selection rule and its caveats.

## Audit log

**What is stored where**

| | On-chain (`ThreatLog`) | Journal (`data/audit_journal.jsonl`) |
|---|---|---|
| Record | keccak256 hash of the canonical JSON record | the full record: verdict, severity, model id and version, confidence, recommended action, explanation status and hash, flow hash, time |
| Explanation | keccak256 hash (all zeros if there is none) | the full explanation: method, target class, probability, base value, top features with value, SHAP contribution and direction |
| Also | model id, model version, verdict, threat flag, block timestamp, writer address; an event `RecordLogged` per record | the transaction hash |

The record says plainly what it contains: `explanation_status` is `included`, `not_explainable` (RF and fusion: no explanation, on-chain explanation hash zero) or `failed` (the explanation raised an error; none is invented).

**Who may write.** The deployer is the owner and a writer. Only the owner can add or remove writers (`addWriter`, `removeWriter`); only writers can call `logRecord`. The contract has no function to change or delete a record.

**What is logged.** Every detected threat. Benign verdicts only if `LOG_BENIGN=true` (default off), because each logged flow is one transaction.

**Immutability, precisely.** The chain stores only hashes and cannot be rewritten, so a record whose hash is on the chain cannot be changed on the chain. The journal holds the full record and explanation and **can be modified** (it is a file). Any such change is detected: `GET /blockchain/verify/{id}` recomputes the hash of the journal record and of its explanation and compares them with the chain (`match`, or `mismatch` with the list of differing fields; `not_on_chain` and `not_in_journal` are reported too). `POST /blockchain/verify` does the same for a record you hold.

What verification proves: the record (or explanation) you check is the one whose hash was written to the chain. What it does not prove: that the detection was correct, that the input flow was genuine, or that no record was deleted from the journal. The journal and the chain writer have the same owner, so an operator who controls both could write false records in the first place; the chain stores only hashes, so a lost journal cannot be recovered from it.

**What is tested.** On an in-memory chain (eth-tester): access control (a stranger cannot write; only the owner manages writers), the stored fields and the event, sequential ids and the threat counter, rejection of unknown ids and empty hashes, and the end-to-end story: a threat produces a journal record with an explanation, a transaction whose hashes match, `match` on verify, and `mismatch` after the journal is edited (verdict changed, SHAP value changed, or explanation removed). The same flow was also run over JSON-RPC against Ganache 7.9.2 (`scripts/smoke_http_chain.py`). Nothing beyond that has been tested; the contract has not been reviewed by a third party.

**Measured cost.**

<!-- BEGIN:gas -->
Measured 2026-12-02 at commit `5793dca` on Ganache/v7.9.2/EthereumJS TestRPC/v7.9.2/ethereum-js, 50 transactions or requests per scenario (`scripts/benchmark_gas.py`, raw numbers in `docs/gas_benchmark.json`).

- Deployment: 824,814 gas; `addWriter`: 47,293 gas

| `logRecord` variant | gas min | gas median | gas max | write latency median (ms) | write latency p95 (ms) |
|---|---:|---:|---:|---:|---:|
| threat_with_explanation | 176,361 | 176,373 | 210,573 | 46.3 | 102.6 |
| threat_without_explanation | 156,065 | 156,077 | 156,077 | 55.1 | 66.7 |
| benign_with_explanation | 171,299 | 171,311 | 171,311 | 71.9 | 101.8 |

| `POST /predict` scenario (in-process client) | median (ms) | p95 (ms) |
|---|---:|---:|
| benign_flow_not_logged | 2.8 | 3.6 |
| threat_xgb_logged_with_explanation | 58.6 | 78.9 |
| threat_rf_logged_without_explanation | 47.6 | 71.3 |
| threat_xgb_chain_not_connected | 8.9 | 13.5 |

Gas is as charged by the EVM; no price is given because none was measured. Latency comes from a local development node, so it shows the cost of the code path, not of a public network.
<!-- END:gas -->

## Installation and quick start

**Requirements:** Python 3.11 or newer (the tests in this repository were run on Python 3.12). Node.js is only needed to recompile the contract. A local EVM node is optional and only needed for the audit log.

```bash
git clone https://github.com/MHanzala74/ASTRA-Cyber-Threat-Detection.git
cd ASTRA-Cyber-Threat-Detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python startup.py                                       # http://localhost:8000/docs
```

Without a node the API classifies and explains but logs nothing.

**With the audit log.** Start a local node, deploy the contract, put its address in `.env`, restart the API:

```bash
npx ganache --port 8545          # or any EVM node on GANACHE_URL
python deploy_contract.py        # prints CONTRACT_ADDRESS=0x...  -> add it to .env
python startup.py
```

Ganache is no longer maintained: Consensys announced the sunset of Truffle and Ganache in September 2023 ([report](https://www.theblock.co/post/252556/consensys-to-sunset-truffle-and-ganache-developer-tools)) and the repository is archived, read-only since 26 February 2024 ([ConsenSys-archive/ganache](https://github.com/ConsenSys-archive/ganache)). It is used here only as a local development node, and it is the only node this repository was tested against (version 7.9.2, which printed a warning about its optional µWS component on Node.js 22 but worked). Any other EVM node should work through `GANACHE_URL`, but that has not been tested.

**Detect, verify, tamper.**

```bash
# one real flow (51 features) from the test fixtures
python - > flow.json <<'PY'
import json; print(json.dumps(json.load(open("tests/fixtures/real_flows.json"))["flows"]["dos"][0]["features"]))
PY

# 1. detect with the default model; the response has "audit_record_id"
curl -s -X POST localhost:8000/api/v1/predict -H 'Content-Type: application/json' -d @flow.json

# 2. same flow, another model, or all models side by side
curl -s -X POST 'localhost:8000/api/v1/predict/explain?model=lgbm_tuned' -H 'Content-Type: application/json' -d @flow.json
curl -s -X POST localhost:8000/api/v1/predict/compare -H 'Content-Type: application/json' -d @flow.json

# 3. verify record 0 against the chain -> "status": "match"
curl -s localhost:8000/api/v1/blockchain/verify/0

# 4. tamper with the journal, verify again -> "status": "mismatch"
sed -i 's/"verdict": "dos"/"verdict": "benign"/' data/audit_journal.jsonl
curl -s localhost:8000/api/v1/blockchain/verify/0
```

The dashboard (`ui/astra_dashboard_1.html`, open it in a browser while the API runs) has a model selector, shows the explanation, and verifies on-chain records. It was updated for the multi-model API and checked for JavaScript syntax errors only; it has not been clicked through in a browser.

To recompile the contract: `npm install --no-save solc@0.8.19 && node scripts/compile_contract.js` (writes `build/contracts/ThreatLog.json`; solc 0.8.19, optimizer 200 runs, EVM version paris).

## API

All endpoints are prefixed with `/api/v1`; the full schema is at `/docs`. Missing flow features default to `0`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Models loaded, node connected |
| `GET` | `/models`, `/models/{id}` | Model cards (metrics read from `results/`) and the study-wide limits |
| `POST` | `/predict?model=` | Classify one flow; log it if it is a threat |
| `POST` | `/predict/explain?model=&top_k=8` | Same, with the TreeSHAP explanation (`explanation_available: false` and a note for RF and fusion) |
| `POST` | `/predict/compare` | Verdict of every model for one flow; not logged |
| `POST` | `/predict/batch?model=` | Up to 1,000 flows (JSON) |
| `POST` | `/predict/csv?model=` | Up to 5,000 flows (CSV upload) |
| `GET` | `/blockchain/status` | Node, contract, owner, writer, record counts |
| `GET` | `/blockchain/logs`, `/blockchain/logs/{id}` | On-chain data (hashes and labels) |
| `GET` | `/blockchain/verify/{id}` | Verify the journal record against the chain |
| `POST` | `/blockchain/verify` | Verify a record you supply (`{record_id, record, explanation?}`) |

The response format changed from the earlier version: `verdict`, `confidence`, `class_probabilities`, `model_id` and `model_version` replace `final_verdict` and the separate RF/XGBoost fields (the fusion model reports its two components under `components`).

## Configuration

Read from environment variables; `.env` is loaded if present (real environment variables win). See `.env.example`.

| Variable | Default | Description |
|---|---|---|
| `APP_ENV`, `APP_HOST`, `APP_PORT` | `development`, `0.0.0.0`, `8000` | Server settings |
| `APP_WORKERS` | `1` | Keep at 1: the journal lock is per process |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | Comma-separated CORS origins |
| `DEFAULT_MODEL` | `xgb_shipped_cfg` | Model used when `?model=` is absent |
| `GANACHE_URL` | `http://127.0.0.1:8545` | JSON-RPC URL of the EVM node |
| `CONTRACT_ADDRESS` | empty | Deployed `ThreatLog` address (empty: no logging) |
| `WRITER_ADDRESS` | empty | Account that signs; must be unlocked on the node and be owner or writer (empty: first account) |
| `LOG_BENIGN` | `false` | Also log benign verdicts |
| `AUDIT_JOURNAL_PATH` | `data/audit_journal.jsonl` | Off-chain journal |
| `MODELS_DIR`, `RESULTS_DIR` | `models/astra_v2`, `results` | Where models and result files are read |
| `LOG_LEVEL`, `LOG_FILE` | `INFO`, empty | Application logging |
| `RATE_LIMIT_PER_MINUTE` | `60` | Defined but **not enforced** by the API |

Do not commit `.env` or any access tokens.

## Docker

```bash
cp .env.example .env
docker compose up -d ganache      # local node
python deploy_contract.py         # put the printed CONTRACT_ADDRESS in .env
docker compose up --build         # API; mounts ./data for the journal
```

The image contains `app/`, `models/astra_v2/`, `results/` and `build/contracts/`. **The Docker files were updated but not run: Docker was not available where this was developed.** They have not been tested.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q tests                              # 79 passed, 0 skipped (measured; see the fresh-clone run in the pull request)
python scripts/smoke_http_chain.py           # needs a running node; checks the JSON-RPC path
python scripts/benchmark_gas.py              # needs a running node; rewrites docs/gas_benchmark.*
```

The unit tests use an in-memory EVM (eth-tester), so they need no node. They cover the model registry and the multi-model API (including that card numbers equal the values in `results/`), explanation faithfulness for XGBoost and LightGBM (contributions sum to the margin; softmax of the margins equals `predict_proba`), the contract, the audit log with tamper detection, the evaluation script, helpers of the evaluation study, and that the README tables equal the generated ones. The API tests use **real CIC-IDS-2017 flows as plumbing fixtures** (`tests/fixtures/real_flows.json`; chosen so that the default model classifies them as their class, not held out from training). They check wiring, not accuracy. The root-level `test_blockchain.py` of earlier versions was replaced by `scripts/smoke_http_chain.py`.

## Project structure

```
.
├── app/
│   ├── main.py, config.py, schemas.py, logger.py
│   ├── models.py               # model registry, class labels, fusion rule
│   ├── model_cards.py          # model cards read from results/
│   ├── explain.py              # TreeSHAP explanations (XGBoost, LightGBM)
│   ├── audit.py                # audit record, journal, verify
│   ├── blockchain.py           # web3 service for ThreatLog
│   ├── hashing.py              # canonical JSON + keccak256
│   └── routers/                # health, models, predict, batch, blockchain
├── models/astra_v2/            # trained models, scaler, label encoder, metadata (served); MLP/CNN weights (research only)
├── results/                    # metrics of the evaluation study (read by the model cards)
├── ThreatLog.sol, build/contracts/ThreatLog.json
├── deploy_contract.py          # deploys ThreatLog to the node in GANACHE_URL
├── scripts/                    # compile_contract.js, smoke_http_chain.py, benchmark_gas.py, readme_tables.py,
│                               # make_test_fixtures.py, evaluate.py, evaluation-study tooling
├── src/astra_ml/               # evaluation-study code (cleaning, splits, metrics, tuning, JAX DL)
├── tests/                      # pytest suite and fixtures
├── ui/astra_dashboard_1.html   # browser dashboard
├── docs/                       # architecture.svg, gas_benchmark.*, REPORT.md (evaluation study)
├── artifacts/                  # legacy models of the earlier version; no longer used by the API
├── notebooks/                  # pipeline, experiments, honest_eval
├── Dockerfile, docker-compose.yml, startup.py
└── requirements.txt, requirements-dev.txt, requirements-ml.txt, requirements-dl.txt, .env.example
```

## Limitations

- **Input is extracted features.** The API receives flows that are already described by the 51 CICFlowMeter features. There is no live packet capture in this repository; capturing traffic would need a flow extractor such as CICFlowMeter in front of the API, which is a possible future step.
- **Responses are text only.** The severity and recommended action are labels; ASTRA performs no firewall or other action.
- **Single seed, one dataset.** All model numbers come from one training seed and one 20% test fold of CIC-IDS-2017; generalisation to other networks has not been measured. PortScan has very few distinct flows, so its numbers are uncertain.
- **Models degrade outside the training distribution.** See the tables above: attack variants missing from training can cost a lot (shown for tuned XGBoost #4; not run for the served models), benign traffic from an unseen capture period raised false alarms for every served model, and Bot traffic was not flagged. No model is described as robust.
- **Explanations.** Only `xgb_shipped_cfg` and `lgbm_tuned` are explained; the explanation describes the model, not the real cause of an attack. Random Forest and fusion records say `not_explainable`.
- **Audit log.** The journal and the chain writer share one owner; the chain holds only hashes (see [Audit log](#audit-log)). Each logged record is one blocking transaction, so a large batch or CSV with many threats is slow. The journal is a local file written by one process. The API has no authentication, and transactions are signed by a node-unlocked development account; no key management is implemented.
- **Tested environment.** Unit tests ran on an in-memory chain; the JSON-RPC path was run against Ganache 7.9.2 only; Docker files and the dashboard were not run end to end (see above). Gas and latency were measured on a local node.
- **Not enforced.** `RATE_LIMIT_PER_MINUTE` is read but nothing applies it.
- **Legacy files.** `artifacts/` holds the previous models (written by scikit-learn 1.8.0 although `requirements.txt` pins 1.5.2); the API no longer loads them.

## History and license

An earlier design that batched records into Merkle trees is kept in the git tag `pre-simplification`.

Released under the MIT License (see `LICENSE`).
