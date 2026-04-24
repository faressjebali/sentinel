"""
End-to-end training pipeline.
Run once: python pipeline.py
Outputs: data/erp_logs.csv, data/user_risk_scores.csv
"""

import os
import sys
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / 'data'
DATA_DIR.mkdir(exist_ok=True)
(Path(__file__).parent / 'models').mkdir(exist_ok=True)

LOG_PATH   = DATA_DIR / 'erp_logs.csv'
SCORE_PATH = DATA_DIR / 'user_risk_scores.csv'


def run(force: bool = False):
    # ── 1. Generate logs ──────────────────────────────────────────────────────
    if not LOG_PATH.exists() or force:
        print("[1/5] Generating ERP activity logs …")
        from data_generator import generate_logs
        df = generate_logs(n_users=60, n_days=90, anomaly_fraction=0.15)
        df.to_csv(LOG_PATH, index=False)
        print(f"      {len(df):,} log entries, {df['user_id'].nunique()} users saved → {LOG_PATH}")
    else:
        print(f"[1/5] Loading existing logs from {LOG_PATH}")
        df = pd.read_csv(LOG_PATH, parse_dates=['timestamp'])

    # ── 2. Feature engineering ────────────────────────────────────────────────
    print("[2/5] Engineering features …")
    from feature_engineering import build_user_features, build_daily_sequences
    user_feats   = build_user_features(df)
    X_seq, u_ids = build_daily_sequences(df, seq_len=30)

    # ── 3. Isolation Forest ───────────────────────────────────────────────────
    print("[3/5] Training Isolation Forest …")
    from isolation_forest_model import train as if_train
    if_scores = if_train(user_feats)
    print(f"      Done. Score range: {min(if_scores.values()):.3f} – {max(if_scores.values()):.3f}")

    # ── 4. LSTM Autoencoder ───────────────────────────────────────────────────
    print("[4/5] Training LSTM Autoencoder (this may take a minute) …")
    from lstm_autoencoder import train as lstm_train
    lstm_scores = lstm_train(X_seq, u_ids, epochs=40, batch_size=16)
    print(f"      Done. Score range: {min(lstm_scores.values()):.3f} – {max(lstm_scores.values()):.3f}")

    # ── 5. SoD check + risk fusion ────────────────────────────────────────────
    print("[5/5] Checking SoD violations and computing risk scores …")
    from sod_checker import check_violations
    from risk_scorer import compute_risk

    sod_df    = check_violations(df)
    user_meta = df[['user_id', 'role', 'is_anomalous']].drop_duplicates()
    risk_df   = compute_risk(if_scores, lstm_scores, sod_df, user_meta)

    risk_df.to_csv(SCORE_PATH)
    print(f"      Risk scores saved → {SCORE_PATH}")
    print()
    print("Risk label distribution:")
    print(risk_df['risk_label'].value_counts().to_string())
    print()

    # Quick quality check: anomalous users should score higher
    anom_mean  = risk_df[risk_df['is_anomalous']]['risk_score'].mean()
    normal_mean = risk_df[~risk_df['is_anomalous']]['risk_score'].mean()
    print(f"Mean risk — anomalous users: {anom_mean:.1f}  |  normal users: {normal_mean:.1f}")
    sep = "✅ Good separation" if anom_mean > normal_mean + 5 else "⚠️  Weak separation"
    print(sep)

    return risk_df


if __name__ == '__main__':
    force = '--force' in sys.argv
    run(force=force)
