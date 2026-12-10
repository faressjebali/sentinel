"""
Fuses Isolation Forest, LSTM Autoencoder, and SoD scores into a
single 0-100 risk rating per user with a categorical risk label.
"""

import pandas as pd
import numpy as np


WEIGHTS = {
    'if_score':   0.35,
    'lstm_score': 0.40,
    'sod_score':  0.25,
}

LABEL_ORDER = ['Low', 'Medium', 'High', 'Critical']

THRESHOLDS = {
    'Low':      (0,  35),
    'Medium':   (35, 55),
    'High':     (55, 75),
    'Critical': (75, 101),
}

LABEL_COLOR = {
    'Low':      '#22c55e',
    'Medium':   '#f59e0b',
    'High':     '#f97316',
    'Critical': '#ef4444',
}


def compute_risk(
    if_scores:   dict[str, float],
    lstm_scores: dict[str, float],
    sod_df:      pd.DataFrame,
    user_meta:   pd.DataFrame,          # columns: user_id, role, is_anomalous
) -> pd.DataFrame:
    """
    Merges all signal sources into a unified risk table.

    Returns
    -------
    DataFrame indexed by user_id with columns:
      role, if_score, lstm_score, sod_score, n_violations,
      risk_score (0-100), risk_label, is_anomalous (ground truth)
    """
    meta = user_meta.drop_duplicates('user_id').set_index('user_id')

    df = pd.DataFrame({
        'if_score':   if_scores,
        'lstm_score': lstm_scores,
    })

    df = df.join(sod_df[['sod_score', 'n_violations', 'violated_rules',
                          'violated_descriptions', 'severity_max']], how='left')
    df['sod_score']    = df['sod_score'].fillna(0)
    df['n_violations'] = df['n_violations'].fillna(0).astype(int)
    df['violated_rules']        = df['violated_rules'].apply(lambda x: x if isinstance(x, list) else [])
    df['violated_descriptions'] = df['violated_descriptions'].apply(lambda x: x if isinstance(x, list) else [])
    df['severity_max'] = df['severity_max'].fillna('None')

    df['risk_score'] = (
        WEIGHTS['if_score']   * df['if_score'] +
        WEIGHTS['lstm_score'] * df['lstm_score'] +
        WEIGHTS['sod_score']  * df['sod_score']
    ) * 100

    df['risk_score'] = df['risk_score'].clip(0, 100).round(1)
    df['risk_label'] = df['risk_score'].apply(_label)

    df = df.join(meta[['role', 'is_anomalous']], how='left')
    df.index.name = 'user_id'
    return df.sort_values('risk_score', ascending=False)


def _label(score: float) -> str:
    for label, (lo, hi) in THRESHOLDS.items():
        if lo <= score < hi:
            return label
    return 'Critical'
