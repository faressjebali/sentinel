"""
Segregation of Duties (SoD) violation checker.
Each rule defines a pair of transaction codes that must NOT be executed by the same user.
This is standard practice in ERP audit (SAP GRC, SAP Access Control).
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class SoDRule:
    rule_id: str
    description: str
    txn_a: str          # first sensitive transaction
    txn_b: str          # second sensitive transaction — incompatible with txn_a
    severity: str       # Critical / High / Medium


SOD_MATRIX: list[SoDRule] = [
    SoDRule('SOD-01', 'Create PO & Approve PO',          'ME21N', 'ME22N', 'Critical'),
    SoDRule('SOD-02', 'Create Vendor & Execute Payment', 'FK01',  'F110',  'Critical'),
    SoDRule('SOD-03', 'Maintain Salaries & Run Payroll', 'PA30',  'PC00',  'Critical'),
    SoDRule('SOD-04', 'Create User & Assign Roles',      'SU01',  'PFCG',  'Critical'),
    SoDRule('SOD-05', 'Post Journal & Approve Journal',  'FB50',  'F-02',  'High'),
    SoDRule('SOD-06', 'Create Sales Order & Invoice',    'VA01',  'VF01',  'High'),
    SoDRule('SOD-07', 'Goods Receipt & Invoice Verify',  'MIGO',  'FB60',  'High'),
    SoDRule('SOD-08', 'Change Vendor & Post Payment',    'FK02',  'F-53',  'Medium'),
    SoDRule('SOD-09', 'Set Prices & Create Sales Order', 'VK11',  'VA01',  'Medium'),
    SoDRule('SOD-10', 'Create PO & Receive Goods',       'ME21N', 'MIGO',  'Medium'),
]


def check_violations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check SoD violations per user.

    Parameters
    ----------
    df : raw ERP log DataFrame (columns: user_id, transaction_code, role, is_anomalous)

    Returns
    -------
    DataFrame indexed by user_id with columns:
      n_violations, violated_rules (list), severity_max, sod_score [0,1]
    """
    # Build per-user transaction sets
    user_txns: dict[str, set] = (
        df.groupby('user_id')['transaction_code']
        .apply(set)
        .to_dict()
    )

    severity_rank = {'Critical': 3, 'High': 2, 'Medium': 1}

    records = []
    for uid, txn_set in user_txns.items():
        violations = []
        for rule in SOD_MATRIX:
            if rule.txn_a in txn_set and rule.txn_b in txn_set:
                violations.append(rule)

        max_sev = max((severity_rank[v.severity] for v in violations), default=0)
        sev_label = {3: 'Critical', 2: 'High', 1: 'Medium', 0: 'None'}.get(max_sev, 'None')

        records.append({
            'user_id': uid,
            'n_violations': len(violations),
            'violated_rules': [v.rule_id for v in violations],
            'violated_descriptions': [v.description for v in violations],
            'severity_max': sev_label,
            'sod_score': min(len(violations) / 3.0, 1.0),
        })

    return pd.DataFrame(records).set_index('user_id')


def get_rule_details() -> pd.DataFrame:
    return pd.DataFrame([
        {'rule_id': r.rule_id, 'description': r.description,
         'txn_a': r.txn_a, 'txn_b': r.txn_b, 'severity': r.severity}
        for r in SOD_MATRIX
    ])
