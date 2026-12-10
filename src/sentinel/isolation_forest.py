"""
Isolation Forest anomaly scorer.
Fits on per-user behavioral features and returns a normalized anomaly score (0→1).
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

MODEL_FILE = 'isolation_forest.pkl'
SCALER_FILE = 'if_scaler.pkl'


def train(features: pd.DataFrame, model_dir: Path, contamination: float = 0.1) -> dict[str, float]:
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

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE)
    joblib.dump(scaler, model_dir / SCALER_FILE)

    return dict(zip(features.index, scores_01.tolist(), strict=True))


def score(features: pd.DataFrame, model_dir: Path) -> dict[str, float]:
    """Score new users using a previously fitted model."""
    model = joblib.load(Path(model_dir) / MODEL_FILE)
    scaler = joblib.load(Path(model_dir) / SCALER_FILE)
    X = scaler.transform(features.values)
    raw = model.decision_function(X)
    scores_01 = 1 - MinMaxScaler().fit_transform(raw.reshape(-1, 1)).flatten()
    return dict(zip(features.index, scores_01.tolist(), strict=True))
