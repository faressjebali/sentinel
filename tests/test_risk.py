import numpy as np
import pandas as pd
import pytest

from sentinel.risk import WEIGHTS, _label, compute_risk


def _risk(if_s, lstm_s, sod_s):
    users = [f'U{i}' for i in range(len(if_s))]
    sod = pd.DataFrame({
        'sod_score': sod_s, 'n_violations': 0, 'violated_rules': [[]] * len(users),
        'violated_descriptions': [[]] * len(users), 'severity_max': 'None',
    }, index=users)
    meta = pd.DataFrame({'user_id': users, 'role': 'Purchaser', 'is_anomalous': False})
    if_scores = dict(zip(users, if_s, strict=True))
    lstm_scores = dict(zip(users, lstm_s, strict=True))
    return compute_risk(if_scores, lstm_scores, sod, meta)


def test_weights_are_35_40_25():
    assert WEIGHTS == {'if_score': 0.35, 'lstm_score': 0.40, 'sod_score': 0.25}
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize('scores, expected', [
    ((0, 0, 0), 0.0),
    ((1, 1, 1), 100.0),
    ((1, 0, 0), 35.0),
    ((0, 1, 0), 40.0),
    ((0, 0, 1), 25.0),
    ((0.5, 0.5, 0.2), 42.5),
])
def test_weighted_fusion(scores, expected):
    r = _risk([scores[0]], [scores[1]], [scores[2]])
    assert r['risk_score'].iloc[0] == pytest.approx(expected)


def test_score_is_bounded_0_100():
    rng = np.random.default_rng(0)
    r = _risk(rng.uniform(-0.5, 1.5, 200), rng.uniform(-0.5, 1.5, 200),
              rng.uniform(0, 1, 200))
    assert r['risk_score'].between(0, 100).all()
    assert r['risk_score'].is_monotonic_decreasing


@pytest.mark.parametrize('score, label', [
    (0, 'Low'), (34.9, 'Low'), (35, 'Medium'), (54.9, 'Medium'),
    (55, 'High'), (74.9, 'High'), (75, 'Critical'), (100, 'Critical'),
])
def test_label_thresholds(score, label):
    assert _label(score) == label


def test_user_without_sod_record_gets_zero_sod():
    meta = pd.DataFrame({'user_id': ['U1'], 'role': ['Auditor'], 'is_anomalous': [True]})
    empty_sod = pd.DataFrame(columns=['sod_score', 'n_violations', 'violated_rules',
                                      'violated_descriptions', 'severity_max'])
    r = compute_risk({'U1': 1.0}, {'U1': 1.0}, empty_sod, meta)
    assert r.loc['U1', 'sod_score'] == 0
    assert r.loc['U1', 'risk_score'] == pytest.approx(75.0)
    assert r.loc['U1', 'risk_label'] == 'Critical'
    assert bool(r.loc['U1', 'is_anomalous']) is True
