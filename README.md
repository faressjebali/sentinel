# SAP UserBehavior AnomalyDetector

Behavioral anomaly detection system for ERP user access logs. Simulates realistic SAP activity, detects suspicious patterns with two complementary ML models, enforces Segregation of Duties (SoD) audit rules, and surfaces everything in an interactive Streamlit dashboard.

---

## Features

- **Realistic log simulation** — 60 users, 90 days, 5 anomaly archetypes (volume spike, off-hours access, cross-module intrusion, high-value transactions, failed-login bursts)
- **Isolation Forest** — statistical outlier detection on engineered behavioral features
- **LSTM Autoencoder** — temporal pattern learning; high reconstruction error flags unusual sequences
- **SoD Compliance** — 10 audit rules (SOD-01 … SOD-10) covering incompatible transaction pairs (Critical / High / Medium severity)
- **Risk fusion** — weighted score: `35% IF + 40% LSTM + 25% SoD` → 0-100 rating + label (Low / Medium / High / Critical)
- **Streamlit dashboard** — four tabs: Overview, Risk Table, User Drill-Down, SoD Violations

---

## Stack

| Layer | Tools |
|-------|-------|
| Data | Python · Pandas · NumPy |
| ML | Scikit-learn (Isolation Forest) · TensorFlow/Keras (LSTM) |
| Audit | Custom SoD engine |
| Viz | Plotly · Streamlit |
| Persistence | joblib (IF model) · Keras `.keras` format (LSTM) |

---

## Project Structure

```
anomaly_detection/
├── data_generator.py        # SAP ERP log simulator
├── feature_engineering.py   # User feature vectors + daily LSTM sequences
├── isolation_forest_model.py
├── lstm_autoencoder.py
├── sod_checker.py           # SoD matrix + violation checker
├── risk_scorer.py           # Score fusion + risk labels
├── pipeline.py              # End-to-end training pipeline
├── app.py                   # Streamlit dashboard
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data, train models, compute risk scores (~1-2 min)
python pipeline.py

# 3. Launch dashboard
streamlit run app.py
```

Re-run `python pipeline.py --force` to regenerate fresh data.

---

## SoD Rules

| Rule | Description | Severity |
|------|-------------|----------|
| SOD-01 | Create PO & Approve PO | Critical |
| SOD-02 | Create Vendor & Execute Payment | Critical |
| SOD-03 | Maintain Salaries & Run Payroll | Critical |
| SOD-04 | Create User & Assign Roles | Critical |
| SOD-05 | Post Journal & Approve Journal | High |
| SOD-06 | Create Sales Order & Invoice | High |
| SOD-07 | Goods Receipt & Invoice Verification | High |
| SOD-08 | Change Vendor & Post Payment | Medium |
| SOD-09 | Set Prices & Create Sales Order | Medium |
| SOD-10 | Create PO & Receive Goods | Medium |

---

## Dashboard

| Tab | Content |
|-----|---------|
| **Overview** | KPI cards, risk distribution donut, score box plots |
| **Risk Table** | Color-coded sortable table, CSV export |
| **User Drill-Down** | Transaction timeline, hourly heatmap, score breakdown |
| **SoD Violations** | Rule matrix, per-user violation details, violations by role |

---

## Results (sample run)

```
Risk label distribution:
  Low       47
  Medium     4
  High       4
  Critical   5

Mean risk score:
  Anomalous users  →  77.1
  Normal users     →  25.0  ✅ Good separation
```
