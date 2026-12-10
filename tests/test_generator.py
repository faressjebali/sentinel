import pandas as pd

from sentinel.generator import ANOMALY_TYPES, ROLE_MODULES, generate_logs

COLUMNS = {'user_id', 'role', 'is_anomalous', 'anomaly_type', 'transaction_code',
           'module', 'timestamp', 'amount', 'duration_sec', 'success'}


def test_same_seed_gives_identical_logs():
    a = generate_logs(n_users=8, n_days=5, seed=123)
    b = generate_logs(n_users=8, n_days=5, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_logs():
    a = generate_logs(n_users=8, n_days=5, seed=1)
    b = generate_logs(n_users=8, n_days=5, seed=2)
    assert not a.equals(b)


def test_schema_and_ground_truth(small_logs):
    assert set(small_logs.columns) == COLUMNS
    assert small_logs['user_id'].nunique() == 12

    per_user = small_logs.drop_duplicates('user_id').set_index('user_id')
    assert per_user['is_anomalous'].sum() == 3  # 25 % of 12 users
    assert (per_user.loc[~per_user['is_anomalous'], 'anomaly_type'] == 'none').all()
    assert per_user.loc[per_user['is_anomalous'], 'anomaly_type'].isin(ANOMALY_TYPES).all()


def test_time_window(small_logs):
    ts = small_logs['timestamp']
    assert ts.min() >= pd.Timestamp('2025-01-01')
    assert ts.max() < pd.Timestamp('2025-01-15')
    assert ts.is_monotonic_increasing


def test_normal_users_stay_in_their_role_modules(small_logs):
    normal = small_logs[~small_logs['is_anomalous']]
    allowed = normal.apply(lambda r: r['module'] in ROLE_MODULES[r['role']], axis=1)
    assert allowed.all()
