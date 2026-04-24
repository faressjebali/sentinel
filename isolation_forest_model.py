"""
Isolation Forest anomaly scorer.
Fits on per-user behavioral features and returns a normalized anomaly score (0→1).
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler


MODEL_PATH = Path(__file__).parent / 'models' / 'isolation_forest.pkl'
SCALER_PATH = Path(__file__).parent / 'models' / 'if_scaler.pkl'


def train(features: pd.DataFrame, contamination: float = 0.1) -> dict[str, float]:
    """
    Fit Isolation Forest on user feature matrix.
    Returns dict user_id → normalized anomaly score [0, 1] (1 = most anomalous).
    Persists model and scaler to disk.
    """
    scaler = MinMaxScaler()
    X = scaler.fit_transform(features.values)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    # decision_function: lower = more anomalous; invert and scale to [0,1]
    raw_scores = model.decision_function(X)
    scores_01 = 1 - MinMaxScaler().fit_transform(raw_scores.reshape(-1, 1)).flatten()

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return dict(zip(features.index, scores_01.tolist()))


def score(features: pd.DataFrame) -> dict[str, float]:
    """Score new users using a previously fitted model."""
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    X = scaler.transform(features.values)
    raw = model.decision_function(X)
    scores_01 = 1 - MinMaxScaler().fit_transform(raw.reshape(-1, 1)).flatten()
    return dict(zip(features.index, scores_01.tolist()))
