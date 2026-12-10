"""
Evaluate the risk scores against the simulator's ground truth.

Every number in the README's results section is printed by `sentinel evaluate`.
Note: the models are unsupervised and are scored on the same users they were
fitted on, so these are in-sample figures on simulated data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from sentinel.pipeline import LOG_FILE, SCORE_FILE
from sentinel.risk import THRESHOLDS

SIGNALS = ['if_score', 'lstm_score', 'sod_score', 'risk_score']


def load_results(data_dir: Path = Path('data')) -> pd.DataFrame:
    """Per-user risk table joined with the ground-truth anomaly type."""
    data_dir = Path(data_dir)
    risk = pd.read_csv(data_dir / SCORE_FILE)
    logs = pd.read_csv(data_dir / LOG_FILE, usecols=['user_id', 'anomaly_type'])
    types = logs.drop_duplicates('user_id').set_index('user_id')['anomaly_type']
    risk['anomaly_type'] = risk['user_id'].map(types)
    return risk


def summarize(risk: pd.DataFrame) -> dict:
    """Compute headline, threshold, AUC and per-type metrics."""
    y = risk['is_anomalous'].astype(bool)
    out = {
        'n_users': len(risk),
        'n_anomalous': int(y.sum()),
        'mean_risk_anomalous': risk.loc[y, 'risk_score'].mean(),
        'mean_risk_normal': risk.loc[~y, 'risk_score'].mean(),
        'auc': {s: roc_auc_score(y, risk[s]) for s in SIGNALS},
        'thresholds': {},
    }
    for label in ('High', 'Critical'):
        thr = THRESHOLDS[label][0]
        flagged = risk['risk_score'] >= thr
        tp = int((flagged & y).sum())
        out['thresholds'][label] = {
            'threshold': thr,
            'flagged': int(flagged.sum()),
            'true_positives': tp,
            'precision': tp / flagged.sum() if flagged.sum() else float('nan'),
            'recall': tp / y.sum() if y.sum() else float('nan'),
        }
    high_thr = THRESHOLDS['High'][0]
    out['per_type'] = (
        risk.groupby('anomaly_type')
        .agg(users=('user_id', 'size'),
             mean_risk=('risk_score', 'mean'),
             flagged_high=('risk_score', lambda s: int((s >= high_thr).sum())))
        .sort_values('mean_risk', ascending=False)
    )
    return out


def to_markdown(s: dict) -> str:
    lines = [
        f"Users: {s['n_users']} ({s['n_anomalous']} anomalous)",
        '',
        '| Metric | Value |',
        '|---|---|',
        f"| Mean risk, anomalous users | {s['mean_risk_anomalous']:.1f} / 100 |",
        f"| Mean risk, normal users | {s['mean_risk_normal']:.1f} / 100 |",
    ]
    for label, t in s['thresholds'].items():
        lines.append(
            f"| Risk >= {t['threshold']} ({label} or above): precision / recall | "
            f"{t['precision']:.2f} / {t['recall']:.2f} "
            f"({t['true_positives']} of {t['flagged']} flagged are anomalous) |"
        )
    names = {'if_score': 'Isolation Forest', 'lstm_score': 'LSTM autoencoder',
             'sod_score': 'SoD rules', 'risk_score': 'Fused risk score'}
    for sig, auc in s['auc'].items():
        lines.append(f'| ROC AUC, {names[sig]} | {auc:.3f} |')

    lines += ['', '| Anomaly type | Users | Mean risk | Flagged High+ |', '|---|---|---|---|']
    for atype, row in s['per_type'].iterrows():
        users, flagged = int(row['users']), int(row['flagged_high'])
        lines.append(f"| {atype} | {users} | {row['mean_risk']:.1f} | {flagged} / {users} |")
    return '\n'.join(lines)


def main(data_dir: Path = Path('data')) -> None:
    print(to_markdown(summarize(load_results(data_dir))))
