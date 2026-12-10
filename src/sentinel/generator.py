"""
Simulated SAP ERP activity log generator.

All data is synthetic: it produces normal and anomalous user sessions across
modules (MM, FI, HR, SD, BASIS). No real ERP logs are used. The same `seed`
always yields the same DataFrame.
"""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

TRANSACTIONS = {
    'MM': ['ME21N', 'ME22N', 'ME23N', 'MIGO', 'ME51N', 'ME52N', 'ME57', 'MRKO', 'ML81N'],
    'FI': ['FB50', 'FB60', 'FB70', 'F-02', 'F-53', 'FK01', 'FK02', 'F110', 'FBL1N', 'FS00'],
    'HR': ['PA30', 'PA40', 'PY01', 'PC00', 'PT60', 'PU01', 'PA20', 'PB10'],
    'SD': ['VA01', 'VA02', 'VA11', 'VF01', 'VF02', 'VK11', 'VL01N', 'ME2L'],
    'BASIS': ['SU01', 'SU10', 'SU25', 'PFCG', 'SM30', 'SE16', 'SM50', 'SCC4'],
}

# Allowed modules per role (normal behavior)
ROLE_MODULES = {
    'Purchaser':      ['MM'],
    'AccountsPayable':['FI', 'MM'],
    'HRManager':      ['HR'],
    'SalesRep':       ['SD'],
    'Auditor':        ['FI', 'MM', 'SD'],
    'Controller':     ['FI'],
    'ITAdmin':        ['BASIS'],
    'SuperUser':      ['MM', 'FI', 'HR', 'SD', 'BASIS'],
}

AMOUNT_MODULES = {'FI', 'MM'}

def _normal_transactions(date: datetime, role: str, rng: np.random.Generator,
                         rand: random.Random) -> list[dict]:
    """Generate a typical workday session for a normal user."""
    is_weekend = date.weekday() >= 5
    count = int(rng.integers(0, 3) if is_weekend else rng.integers(6, 22))
    modules = ROLE_MODULES[role]
    rows = []
    for _ in range(count):
        module = rand.choice(modules)
        txn = rand.choice(TRANSACTIONS[module])
        hour = int(rng.integers(8, 18))
        ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
        has_amount = module in AMOUNT_MODULES and rng.random() < 0.6
        amount = float(rng.uniform(100, 50_000)) if has_amount else None
        rows.append({
            'transaction_code': txn,
            'module': module,
            'timestamp': ts,
            'amount': amount,
            'duration_sec': int(rng.integers(10, 300)),
            'success': rng.random() > 0.04,
        })
    return rows


def _anomalous_transactions(date: datetime, role: str, anomaly_type: str,
                            rng: np.random.Generator, rand: random.Random) -> list[dict]:
    """Generate anomalous sessions based on attack / fraud pattern."""
    modules = ROLE_MODULES[role]
    all_modules = list(TRANSACTIONS.keys())
    rows = []

    if anomaly_type == 'volume_spike':
        count = int(rng.integers(60, 150))
        for _ in range(count):
            module = rand.choice(modules)
            txn = rand.choice(TRANSACTIONS[module])
            hour = int(rng.integers(8, 18))
            ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
            has_amount = module in AMOUNT_MODULES and rng.random() < 0.6
            amount = float(rng.uniform(100, 50_000)) if has_amount else None
            rows.append({'transaction_code': txn, 'module': module, 'timestamp': ts,
                         'amount': amount, 'duration_sec': int(rng.integers(2, 20)),
                         'success': rng.random() > 0.1})

    elif anomaly_type == 'off_hours':
        count = int(rng.integers(5, 20))
        for _ in range(count):
            module = rand.choice(modules)
            txn = rand.choice(TRANSACTIONS[module])
            hour = int(rng.choice([0, 1, 2, 3, 22, 23]))
            ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
            rows.append({'transaction_code': txn, 'module': module, 'timestamp': ts,
                         'amount': None, 'duration_sec': int(rng.integers(10, 120)),
                         'success': rng.random() > 0.05})

    elif anomaly_type == 'cross_module':
        count = int(rng.integers(10, 30))
        for _ in range(count):
            module = rand.choice(all_modules)          # access any module
            txn = rand.choice(TRANSACTIONS[module])
            hour = int(rng.integers(8, 18))
            ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
            rows.append({'transaction_code': txn, 'module': module, 'timestamp': ts,
                         'amount': None, 'duration_sec': int(rng.integers(5, 60)),
                         'success': rng.random() > 0.15})

    elif anomaly_type == 'high_value':
        count = int(rng.integers(3, 10))
        for _ in range(count):
            module = rand.choice(['FI', 'MM'])
            txn = rand.choice(TRANSACTIONS[module])
            hour = int(rng.integers(8, 18))
            ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
            amount = float(rng.uniform(500_000, 10_000_000))
            rows.append({'transaction_code': txn, 'module': module, 'timestamp': ts,
                         'amount': amount, 'duration_sec': int(rng.integers(20, 200)),
                         'success': True})

    elif anomaly_type == 'failed_burst':
        count = int(rng.integers(15, 40))
        for _ in range(count):
            module = rand.choice(all_modules)
            txn = rand.choice(TRANSACTIONS[module])
            hour = int(rng.integers(8, 18))
            ts = date.replace(hour=hour, minute=int(rng.integers(0, 60)), second=0)
            rows.append({'transaction_code': txn, 'module': module, 'timestamp': ts,
                         'amount': None, 'duration_sec': int(rng.integers(1, 10)),
                         'success': rng.random() < 0.6})   # high failure rate

    return rows


ANOMALY_TYPES = ['volume_spike', 'off_hours', 'cross_module', 'high_value', 'failed_burst']


def generate_logs(n_users: int = 60, n_days: int = 90, anomaly_fraction: float = 0.15,
                  seed: int = 42) -> pd.DataFrame:
    """
    Returns a DataFrame of simulated ERP activity logs.

    Ground-truth columns (never used as model input):
      is_anomalous - the user was assigned an anomaly pattern
      anomaly_type - that pattern ('none' for normal users)
    """
    rng = np.random.default_rng(seed)
    rand = random.Random(seed)

    roles = list(ROLE_MODULES.keys())
    users = [{'user_id': f'USR{i:03d}', 'role': rand.choice(roles)} for i in range(n_users)]

    n_anomalous = max(1, int(n_users * anomaly_fraction))
    anomalous_ids = set(rand.sample(range(n_users), n_anomalous))
    # Assign a dominant anomaly type per anomalous user
    user_anomaly_type = {i: rand.choice(ANOMALY_TYPES) for i in anomalous_ids}

    start_date = datetime(2025, 1, 1)
    records = []

    for day_offset in range(n_days):
        date = start_date + timedelta(days=day_offset)
        for idx, user in enumerate(users):
            uid = user['user_id']
            role = user['role']
            is_anom = idx in anomalous_ids

            if is_anom and rng.random() < 0.4:          # anomaly occurs ~40% of days
                atype = user_anomaly_type[idx]
                txns = _anomalous_transactions(date, role, atype, rng, rand)
            else:
                txns = _normal_transactions(date, role, rng, rand)

            for t in txns:
                records.append({
                    'user_id': uid,
                    'role': role,
                    'is_anomalous': is_anom,
                    'anomaly_type': user_anomaly_type.get(idx, 'none'),
                    **t,
                })

    df = pd.DataFrame(records).sort_values('timestamp').reset_index(drop=True)
    return df

