import numpy as np
import pytest

from sentinel.features import build_daily_sequences, build_user_features
from tests.conftest import make_logs


@pytest.fixture
def two_users():
    return make_logs([
        # U1: Purchaser, 4 txns on one day, 1 off-hours, 1 failure, 1 outside MM
        {'user_id': 'U1', 'timestamp': '2025-01-06 09:00', 'amount': 1_000},
        {'user_id': 'U1', 'timestamp': '2025-01-06 10:00', 'amount': 200_000},
        {'user_id': 'U1', 'timestamp': '2025-01-06 23:00', 'success': False},
        {'user_id': 'U1', 'timestamp': '2025-01-06 11:00', 'module': 'FI',
         'transaction_code': 'FB50'},
        # U2: HR manager, 2 txns on two different days
        {'user_id': 'U2', 'role': 'HRManager', 'module': 'HR', 'transaction_code': 'PA30',
         'timestamp': '2025-01-06 09:00'},
        {'user_id': 'U2', 'role': 'HRManager', 'module': 'HR', 'transaction_code': 'PA30',
         'timestamp': '2025-01-07 09:00'},
    ])


def test_user_features_values(two_users):
    f = build_user_features(two_users)
    u1, u2 = f.loc['U1'], f.loc['U2']

    assert u1['avg_daily_txns'] == 4 and u2['avg_daily_txns'] == 1
    assert u1['off_hours_ratio'] == pytest.approx(0.25)
    assert u1['failure_rate'] == pytest.approx(0.25)
    assert u1['cross_module_ratio'] == pytest.approx(0.25)
    assert u1['unique_modules'] == 2
    assert u1['max_amount'] == 200_000
    assert u1['high_value_ratio'] == pytest.approx(0.25)
    assert u2['txn_entropy'] == pytest.approx(0, abs=1e-6)  # one code only
    assert u2['cross_module_ratio'] == 0


def test_user_features_are_numeric_without_nans(small_logs):
    f = build_user_features(small_logs)
    assert len(f) == small_logs['user_id'].nunique()
    assert not f.isna().any().any()
    assert all(np.issubdtype(t, np.number) for t in f.dtypes)


def test_daily_sequences_shape_and_scale(small_logs):
    X, users = build_daily_sequences(small_logs, seq_len=10)
    assert X.shape == (12, 10, 7)
    assert users == sorted(users)
    assert X.dtype == np.float32
    assert X.min() >= 0 and X.max() <= 1


def test_daily_sequences_pad_short_histories(two_users):
    X, users = build_daily_sequences(two_users, seq_len=5)
    u2 = X[users.index('U2')]
    assert (u2[:2] > 0).any(axis=1).all()  # two active days first
    assert (u2[2:] == 0).all()  # zero padding afterwards
