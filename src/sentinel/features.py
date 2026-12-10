"""
Builds per-user behavioral feature vectors from raw ERP logs.
All features are numeric and suitable for both Isolation Forest and LSTM input.
"""

import numpy as np
import pandas as pd

from sentinel.generator import ROLE_MODULES


def build_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates raw logs into one feature row per user.
    Returns a DataFrame indexed by user_id.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek          # 0=Monday
    df['date'] = df['timestamp'].dt.date

    groups = df.groupby('user_id')

    feats = pd.DataFrame(index=df['user_id'].unique())

    # --- volume ---
    daily_counts = df.groupby(['user_id', 'date']).size().reset_index(name='daily_count')
    feats['avg_daily_txns']   = daily_counts.groupby('user_id')['daily_count'].mean()
    feats['max_daily_txns']   = daily_counts.groupby('user_id')['daily_count'].max()
    feats['std_daily_txns']   = daily_counts.groupby('user_id')['daily_count'].std().fillna(0)

    # --- temporal patterns ---
    feats['off_hours_ratio']  = groups.apply(
        lambda g: ((g['hour'] < 7) | (g['hour'] > 19)).mean()
    )
    feats['weekend_ratio']    = groups.apply(
        lambda g: (g['dow'] >= 5).mean()
    )
    feats['night_ratio']      = groups.apply(
        lambda g: ((g['hour'] >= 0) & (g['hour'] < 5)).mean()
    )

    # --- transaction diversity ---
    feats['unique_txn_codes'] = groups['transaction_code'].nunique()
    feats['unique_modules']   = groups['module'].nunique()
    feats['txn_entropy']      = groups['transaction_code'].apply(_entropy)

    # --- financial ---
    feats['avg_amount']       = groups['amount'].mean().fillna(0)
    feats['max_amount']       = groups['amount'].max().fillna(0)
    feats['high_value_ratio'] = groups.apply(
        lambda g: (g['amount'].fillna(0) > 100_000).mean()
    )

    # --- error / failure ---
    feats['failure_rate']     = groups.apply(
        lambda g: (~g['success']).mean()
    )

    # --- session speed ---
    feats['avg_duration_sec'] = groups['duration_sec'].mean()

    # --- cross-module access (compared to assigned role) ---
    role_map = df.groupby('user_id')['role'].first()
    feats['cross_module_ratio'] = df.apply(
        lambda row: row['module'] not in ROLE_MODULES.get(row['role'], []), axis=1
    ).groupby(df['user_id']).mean()

    feats = feats.fillna(0)
    return feats


def build_daily_sequences(df: pd.DataFrame, seq_len: int = 30) -> tuple[np.ndarray, list[str]]:
    """
    Builds fixed-length daily feature sequences per user for LSTM input.
    Returns array of shape (n_users, seq_len, n_features) and user_ids list.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek

    daily_agg = df.groupby(['user_id', 'date']).agg(
        txn_count=('transaction_code', 'count'),
        unique_txns=('transaction_code', 'nunique'),
        unique_modules=('module', 'nunique'),
        off_hours=('hour', lambda h: ((h < 7) | (h > 19)).mean()),
        failure_rate=('success', lambda s: (~s).mean()),
        avg_amount=('amount', lambda a: a.fillna(0).mean()),
        max_amount=('amount', lambda a: a.fillna(0).max()),
    ).reset_index()

    feature_cols = ['txn_count', 'unique_txns', 'unique_modules',
                    'off_hours', 'failure_rate', 'avg_amount', 'max_amount']

    # Normalise within dataset
    for col in feature_cols:
        mx = daily_agg[col].max()
        if mx > 0:
            daily_agg[col] = daily_agg[col] / mx

    user_ids = sorted(daily_agg['user_id'].unique())
    n_feat = len(feature_cols)
    X = np.zeros((len(user_ids), seq_len, n_feat), dtype=np.float32)

    for i, uid in enumerate(user_ids):
        udf = daily_agg[daily_agg['user_id'] == uid][feature_cols].values
        n = min(len(udf), seq_len)
        X[i, :n, :] = udf[-n:]               # most recent n days

    return X, user_ids


def _entropy(series: pd.Series) -> float:
    probs = series.value_counts(normalize=True).values
    return float(-np.sum(probs * np.log2(probs + 1e-9)))
