"""
End-to-end training pipeline: simulate logs, build features, train both models,
check SoD rules and fuse everything into a 0-100 risk score per user.

Outputs (in `data_dir`): erp_logs.csv, user_risk_scores.csv
Models  (in `model_dir`): isolation_forest.pkl, if_scaler.pkl, lstm_autoencoder.keras
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sentinel import isolation_forest, lstm_autoencoder
from sentinel.features import build_daily_sequences, build_user_features
from sentinel.generator import generate_logs
from sentinel.risk import compute_risk
from sentinel.sod import check_violations

LOG_FILE = 'erp_logs.csv'
SCORE_FILE = 'user_risk_scores.csv'


def run(
    data_dir: Path = Path('data'),
    model_dir: Path = Path('models'),
    force: bool = False,
    n_users: int = 60,
    n_days: int = 90,
    anomaly_fraction: float = 0.15,
    seed: int = 42,
    seq_len: int = 30,
    epochs: int = 40,
    batch_size: int = 16,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the full pipeline and return the per-user risk table."""
    log = print if verbose else (lambda *a, **k: None)
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path, score_path = data_dir / LOG_FILE, data_dir / SCORE_FILE

    # 1. Simulated ERP logs
    if force or not log_path.exists():
        log('[1/5] Generating simulated ERP activity logs ...')
        df = generate_logs(n_users=n_users, n_days=n_days,
                           anomaly_fraction=anomaly_fraction, seed=seed)
        df.to_csv(log_path, index=False)
        log(f'      {len(df):,} log entries, {df["user_id"].nunique()} users -> {log_path}')
    else:
        log(f'[1/5] Loading existing logs from {log_path}')
        df = pd.read_csv(log_path, parse_dates=['timestamp'])

    # 2. Features
    log('[2/5] Engineering features ...')
    user_feats = build_user_features(df)
    X_seq, u_ids = build_daily_sequences(df, seq_len=seq_len)

    # 3. Isolation Forest
    log('[3/5] Training Isolation Forest ...')
    if_scores = isolation_forest.train(user_feats, model_dir)

    # 4. LSTM autoencoder
    log('[4/5] Training LSTM autoencoder ...')
    lstm_scores = lstm_autoencoder.train(X_seq, u_ids, model_dir,
                                         epochs=epochs, batch_size=batch_size,
                                         seed=seed)

    # 5. SoD + fusion
    log('[5/5] Checking SoD violations and computing risk scores ...')
    sod_df = check_violations(df)
    user_meta = df[['user_id', 'role', 'is_anomalous']].drop_duplicates()
    risk_df = compute_risk(if_scores, lstm_scores, sod_df, user_meta)
    risk_df.to_csv(score_path)
    log(f'      Risk scores -> {score_path}')

    anom_mean = risk_df.loc[risk_df['is_anomalous'], 'risk_score'].mean()
    normal_mean = risk_df.loc[~risk_df['is_anomalous'], 'risk_score'].mean()
    log(f'\nMean risk: anomalous users {anom_mean:.1f} | normal users {normal_mean:.1f}')
    return risk_df
