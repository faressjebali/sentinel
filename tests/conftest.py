import os

import pandas as pd
import pytest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

from sentinel.generator import generate_logs  # noqa: E402


@pytest.fixture(scope='session')
def small_logs() -> pd.DataFrame:
    """A small simulated dataset: 12 users over 14 days, 3 anomalous."""
    return generate_logs(n_users=12, n_days=14, anomaly_fraction=0.25, seed=0)


def make_logs(rows: list[dict]) -> pd.DataFrame:
    """Build a log DataFrame from hand-written rows, filling sensible defaults."""
    defaults = {
        'user_id': 'U1', 'role': 'Purchaser', 'is_anomalous': False, 'anomaly_type': 'none',
        'transaction_code': 'ME23N', 'module': 'MM', 'timestamp': '2025-01-06 10:00',
        'amount': None, 'duration_sec': 60, 'success': True,
    }
    df = pd.DataFrame([{**defaults, **r} for r in rows])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df
