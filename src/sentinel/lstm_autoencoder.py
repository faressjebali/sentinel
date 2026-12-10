"""
LSTM Autoencoder for temporal anomaly detection.
Trains on daily behavioral sequences; high reconstruction error → anomaly.
"""

import numpy as np
import pandas as pd
from pathlib import Path

MODEL_FILE = 'lstm_autoencoder.keras'


def build_model(seq_len: int, n_features: int):
    from tensorflow import keras
    inp = keras.Input(shape=(seq_len, n_features))
    # Encoder
    x = keras.layers.LSTM(64, activation='tanh', return_sequences=False)(inp)
    # Bottleneck → decoder seed
    x = keras.layers.RepeatVector(seq_len)(x)
    # Decoder
    x = keras.layers.LSTM(64, activation='tanh', return_sequences=True)(x)
    out = keras.layers.TimeDistributed(keras.layers.Dense(n_features))(x)
    model = keras.Model(inp, out)
    model.compile(optimizer='adam', loss='mse')
    return model


def train(X: np.ndarray, user_ids: list[str], model_dir: Path,
          epochs: int = 30, batch_size: int = 16, seed: int = 42) -> dict[str, float]:
    """
    Fit autoencoder on shape (n_users, seq_len, n_features).
    Returns dict user_id → reconstruction error score [0, 1].
    `seed` fixes weight init and shuffling so scores are reproducible.
    """
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    _, seq_len, n_features = X.shape
    model = build_model(seq_len, n_features)

    model.fit(
        X, X,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True
            )
        ],
    )
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / MODEL_FILE)
    return _compute_scores(model, X, user_ids)


def score(X: np.ndarray, user_ids: list[str], model_dir: Path) -> dict[str, float]:
    """Score using a saved model."""
    import tensorflow as tf
    model = tf.keras.models.load_model(Path(model_dir) / MODEL_FILE)
    return _compute_scores(model, X, user_ids)


def _compute_scores(model, X: np.ndarray, user_ids: list[str]) -> dict[str, float]:
    preds = model.predict(X, verbose=0)
    mse = np.mean((X - preds) ** 2, axis=(1, 2))
    mn, mx = mse.min(), mse.max()
    scores_01 = (mse - mn) / (mx - mn + 1e-9)
    return dict(zip(user_ids, scores_01.tolist()))
