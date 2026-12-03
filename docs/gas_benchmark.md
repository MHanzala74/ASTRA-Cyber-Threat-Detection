# ThreatLog gas and latency (measured)

Measured 2026-12-02 at commit `5793dca` on **Ganache/v7.9.2/EthereumJS TestRPC/v7.9.2/ethereum-js** with web3.py 7.4.0; 50 transactions / requests per scenario. Produced by `scripts/benchmark_gas.py`; raw numbers in `gas_benchmark.json`.

Contract: 3473 bytes of bytecode, compiled with 0.8.19+commit.7dd6d404.Emscripten.clang.

## Gas

- Deployment: 824,814
- `addWriter`: 47,293

| `logRecord` variant | min | median | mean | max |
|---|---:|---:|---:|---:|
| threat_with_explanation | 176,361 | 176,373.0 | 177,056 | 210,573 |
| threat_without_explanation | 156,065 | 156,077.0 | 156,074 | 156,077 |
| benign_with_explanation | 171,299 | 171,311.0 | 171,310 | 171,311 |

## Latency (ms)

| Scenario | median | p95 | max |
|---|---:|---:|---:|
| chain write: threat_with_explanation | 46.3 | 102.6 | 136.1 |
| chain write: threat_without_explanation | 55.1 | 66.7 | 70.1 |
| chain write: benign_with_explanation | 71.9 | 101.8 | 120.6 |
| POST /predict: benign_flow_not_logged | 2.8 | 3.6 | 4.6 |
| POST /predict: threat_xgb_logged_with_explanation | 58.6 | 78.9 | 107.8 |
| POST /predict: threat_rf_logged_without_explanation | 47.6 | 71.3 | 102.4 |
| POST /predict: threat_xgb_chain_not_connected | 8.9 | 13.5 | 24.4 |

- Gas is what the EVM charged per transaction; no price or fiat conversion is given because none was measured.
- Latency is from a local development node and an in-process API client; it shows the cost of the code path, not of a public network.
- Record hashes are distinct per transaction; strings are the real model ids / verdicts.
