"""End-to-end run on a small simulated dataset with a 2-epoch LSTM."""

import pytest

pytest.importorskip('tensorflow')

from sentinel.cli import main  # noqa: E402
from sentinel.evaluate import load_results, summarize  # noqa: E402
from sentinel.pipeline import LOG_FILE, SCORE_FILE, run  # noqa: E402


@pytest.fixture(scope='module')
def run_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp('e2e')
    risk = run(data_dir=root / 'data', model_dir=root / 'models', force=True,
               n_users=15, n_days=20, anomaly_fraction=0.2, seed=1,
               seq_len=10, epochs=2, verbose=False)
    return root, risk


def test_pipeline_writes_outputs(run_dirs):
    root, risk = run_dirs
    assert (root / 'data' / LOG_FILE).exists()
    assert (root / 'data' / SCORE_FILE).exists()
    assert {p.name for p in (root / 'models').iterdir()} == {
        'isolation_forest.pkl', 'if_scaler.pkl', 'lstm_autoencoder.keras'}

    assert len(risk) == 15
    assert risk['risk_score'].between(0, 100).all()
    assert risk['risk_label'].isin(['Low', 'Medium', 'High', 'Critical']).all()
    assert risk['is_anomalous'].sum() == 3


def test_evaluation_on_pipeline_outputs(run_dirs, capsys):
    root, _ = run_dirs
    summary = summarize(load_results(root / 'data'))
    assert summary['n_users'] == 15 and summary['n_anomalous'] == 3
    assert summary['per_type']['users'].sum() == 15

    main(['evaluate', '--data-dir', str(root / 'data')])
    assert 'Mean risk, anomalous users' in capsys.readouterr().out
