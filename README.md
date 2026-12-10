# Sentinel

[![CI](https://github.com/faressjebali/sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/faressjebali/sentinel/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)

**Sentinel flags risky users in ERP activity logs by fusing an Isolation Forest, an LSTM autoencoder and 10 segregation-of-duties (SoD) rules into one 0-100 risk score, shown in a Streamlit dashboard.**

> **The data is simulated.** All logs come from [`generator.py`](src/sentinel/generator.py): 60 users, 90 days, 5 injected anomaly patterns. No real SAP logs are used, and the results below should be read as a demonstration on synthetic data, not as production performance.

![Dashboard overview](docs/dashboard_overview.png)

## Results

Measured with seed 42 (61,796 simulated log entries, 60 users, 9 of them anomalous). Reproduce with `sentinel run --force && sentinel evaluate`.

| Metric | Value |
|---|---|
| Mean risk, anomalous users | **75.8** / 100 |
| Mean risk, normal users | **24.9** / 100 |
| Risk >= 55 (High or above): precision / recall | 1.00 / 1.00 (9 of 9 flagged are anomalous) |
| Risk >= 75 (Critical): precision / recall | 1.00 / 0.56 (5 of 5 flagged are anomalous) |
| ROC AUC, Isolation Forest | 1.000 |
| ROC AUC, LSTM autoencoder | 0.993 |
| ROC AUC, SoD rules | 0.690 |
| ROC AUC, fused risk score | 1.000 |

Detection per anomaly type (threshold: risk >= 55):

| Anomaly type | Users | Mean risk | Flagged |
|---|---|---|---|
| high_value (transactions of 0.5-10 M) | 1 | 100.0 | 1 / 1 |
| volume_spike (60-150 txns/day) | 2 | 82.2 | 2 / 2 |
| failed_burst (~40 % failures) | 1 | 76.7 | 1 / 1 |
| off_hours (22:00-04:00) | 2 | 74.3 | 2 / 2 |
| cross_module (outside role) | 3 | 64.3 | 3 / 3 |
| none (normal users) | 51 | 24.9 | 0 / 51 |

Read these numbers with the [limitations](#limitations) in mind: the models are fitted and scored on the same 60 users, there are only 9 anomalous users (1 to 3 per type), and the simulated anomalies are strong.

## How it works

```mermaid
flowchart LR
    G["generator.py<br/>simulated SAP logs<br/>60 users x 90 days"] --> F1["features.py<br/>15 per-user features"]
    G --> F2["features.py<br/>30-day sequences<br/>7 daily features"]
    G --> S["sod.py<br/>10 SoD rules"]
    F1 --> IF["Isolation Forest<br/>score 0-1"]
    F2 --> AE["LSTM autoencoder<br/>reconstruction error 0-1"]
    S --> SS["SoD score 0-1"]
    IF -- "x 0.35" --> R["risk.py<br/>risk 0-100<br/>Low / Medium / High / Critical"]
    AE -- "x 0.40" --> R
    SS -- "x 0.25" --> R
    R --> D["Streamlit dashboard"]
    R --> E["sentinel evaluate"]
```

- **Isolation Forest** (scikit-learn, 200 trees) on per-user aggregates: volume, off-hours and weekend ratios, transaction entropy, amounts, failure rate, cross-module ratio.
- **LSTM autoencoder** (Keras, 64 units) on each user's last 30 days of daily activity; a high reconstruction error means unusual temporal behavior.
- **SoD rules**: 10 incompatible transaction pairs (e.g. `FK01` create vendor + `F110` payment run), Critical / High / Medium.
- **Risk fusion**: `35 % IF + 40 % LSTM + 25 % SoD`, scaled to 0-100, labelled Low (< 35), Medium (< 55), High (< 75) or Critical.

![User drill-down](docs/dashboard_user_drilldown.png)

## How to run

Python 3.11+ (tested on 3.12):

```bash
pip install -r requirements.txt      # pinned deps + the `sentinel` package
sentinel run                         # simulate logs, train, score (~15 s on a laptop CPU)
streamlit run app/dashboard.py       # open the dashboard
```

`sentinel evaluate` prints the results tables above. `sentinel run --force --seed 7` regenerates the logs with another seed. Run the checks with `ruff check .` and `pytest` (53 tests, the LSTM ones are skipped if TensorFlow is missing).

## Project structure

```
src/sentinel/
├── generator.py          # simulated SAP ERP logs (seeded)
├── features.py           # per-user features + daily sequences
├── isolation_forest.py   # IF training / scoring
├── lstm_autoencoder.py   # LSTM autoencoder training / scoring
├── sod.py                # SoD matrix + violation checker
├── risk.py               # weighted fusion + labels
├── pipeline.py           # end-to-end run
├── evaluate.py           # metrics against simulated ground truth
└── cli.py                # `sentinel run` / `sentinel evaluate`
app/dashboard.py          # Streamlit dashboard (4 tabs)
tests/                    # pytest suite, run in CI with ruff
```

## SoD rules

| Rule | Description | Transactions | Severity |
|------|-------------|--------------|----------|
| SOD-01 | Create PO & Approve PO | ME21N + ME22N | Critical |
| SOD-02 | Create Vendor & Execute Payment | FK01 + F110 | Critical |
| SOD-03 | Maintain Salaries & Run Payroll | PA30 + PC00 | Critical |
| SOD-04 | Create User & Assign Roles | SU01 + PFCG | Critical |
| SOD-05 | Post Journal & Approve Journal | FB50 + F-02 | High |
| SOD-06 | Create Sales Order & Invoice | VA01 + VF01 | High |
| SOD-07 | Goods Receipt & Invoice Verify | MIGO + FB60 | High |
| SOD-08 | Change Vendor & Post Payment | FK02 + F-53 | Medium |
| SOD-09 | Set Prices & Create Sales Order | VK11 + VA01 | Medium |
| SOD-10 | Create PO & Receive Goods | ME21N + MIGO | Medium |

## Limitations

- **Simulated data only.** The anomaly patterns are written into the generator, so they are easier to separate than real fraud or misuse. Nothing here has been validated on real ERP logs.
- **In-sample evaluation.** Both models are unsupervised and are scored on the users they were fitted on; there is no held-out set. With 9 anomalous users, one misclassified user moves recall by 11 points.
- **SoD rules fire on almost everyone.** The generator picks transactions at random within a role's modules, so all 60 users trigger at least one rule (mean SoD score 0.78 for normal users). The SoD signal alone is weak (AUC 0.69); it mostly adds context in the dashboard.
- **Fixed thresholds.** The weights (35/40/25) and label cut-offs (35/55/75) are hand-set, not tuned or calibrated.
- **Scores are min-max scaled per run**, so a score is relative to the other users in the same batch, not an absolute probability.

## Stack

| Layer | Tools |
|-------|-------|
| Data | Python 3.12 · pandas · NumPy |
| ML | scikit-learn (Isolation Forest) · TensorFlow / Keras (LSTM autoencoder) |
| Audit | custom SoD rule engine |
| App | Streamlit · Plotly |
| Quality | pytest · ruff · GitHub Actions |
