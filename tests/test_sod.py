import pytest

from sentinel.sod import SOD_MATRIX, check_violations, get_rule_details
from tests.conftest import make_logs


def test_matrix_has_ten_rules():
    assert [r.rule_id for r in SOD_MATRIX] == [f'SOD-{i:02d}' for i in range(1, 11)]
    assert len(get_rule_details()) == 10


@pytest.mark.parametrize('rule', SOD_MATRIX, ids=lambda r: r.rule_id)
def test_each_rule_fires_on_its_transaction_pair(rule):
    logs = make_logs([{'transaction_code': rule.txn_a}, {'transaction_code': rule.txn_b}])
    row = check_violations(logs).loc['U1']
    assert row['violated_rules'] == [rule.rule_id]
    assert row['n_violations'] == 1
    assert row['severity_max'] == rule.severity
    assert row['sod_score'] == pytest.approx(1 / 3)


@pytest.mark.parametrize('rule', SOD_MATRIX, ids=lambda r: r.rule_id)
def test_one_side_of_a_pair_is_not_a_violation(rule):
    logs = make_logs([{'transaction_code': rule.txn_a}])
    row = check_violations(logs).loc['U1']
    assert row['n_violations'] == 0
    assert row['severity_max'] == 'None'
    assert row['sod_score'] == 0


def test_score_caps_at_one_and_keeps_highest_severity():
    codes = ['ME21N', 'ME22N', 'MIGO', 'FK02', 'F-53']  # SOD-01, SOD-10, SOD-08
    row = check_violations(make_logs([{'transaction_code': c} for c in codes])).loc['U1']
    assert sorted(row['violated_rules']) == ['SOD-01', 'SOD-08', 'SOD-10']
    assert row['severity_max'] == 'Critical'
    assert row['sod_score'] == 1.0


def test_violations_are_per_user():
    logs = make_logs([
        {'user_id': 'U1', 'transaction_code': 'ME21N'},
        {'user_id': 'U2', 'transaction_code': 'ME22N'},
    ])
    assert check_violations(logs)['n_violations'].sum() == 0
