import pytest

from sentinel import isolation_forest
from sentinel.features import build_daily_sequences, build_user_features


def test_isolation_forest_train_and_reload(small_logs, tmp_path):
    feats = build_user_features(small_logs)
    trained = isolation_forest.train(feats, tmp_path)
    reloaded = isolation_forest.score(feats, tmp_path)

    assert set(trained) == set(feats.index)
    assert min(trained.values()) == pytest.approx(0) and max(trained.values()) == pytest.approx(1)
    assert reloaded == pytest.approx(trained)


def test_lstm_autoencoder_is_seeded(small_logs, tmp_path):
    pytest.importorskip('tensorflow')
    from sentinel import lstm_autoencoder

    X, users = build_daily_sequences(small_logs, seq_len=7)
    a = lstm_autoencoder.train(X, users, tmp_path / 'a', epochs=2, seed=3)
    b = lstm_autoencoder.train(X, users, tmp_path / 'b', epochs=2, seed=3)

    assert a == pytest.approx(b)
    assert all(0 <= v <= 1 for v in a.values())
    assert lstm_autoencoder.score(X, users, tmp_path / 'a') == pytest.approx(a, abs=1e-5)
