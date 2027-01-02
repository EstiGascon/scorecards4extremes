"""The scores from sums (bootstrap) equal the score functions; both models have the same sample."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import det_scores  # noqa: E402
import ens_scores  # noqa: E402

RNG = np.random.default_rng(3)
OBS = RNG.gamma(2, 3, 5000)
FC = (OBS + RNG.normal(0, 2, 5000)).clip(0)


@pytest.mark.parametrize('event_type', ['above', 'below'])
@pytest.mark.parametrize('per_station', [False, True])
def test_sums_equal_score_functions(event_type, per_station):
    thr = RNG.uniform(2, 12, 5000) if per_station else 6.0
    names = ['bias', 'mae', 'rmse', 'correlation', 'ETS', 'PSS', 'POD', 'FAR', 'SEDI', 'EDI', 'twMAE', 'twRMSE']
    direct = det_scores.calculate_all_scores(FC, OBS, thr, event_type, names)
    sums = det_scores.row_statistics(FC, OBS, np.broadcast_to(thr, 5000), event_type).sum(axis=0)
    for name in names:
        assert float(det_scores.score_from_sums(name, sums)) == pytest.approx(direct[name], rel=1e-9), name


def _det_data(n_dates=30, n_stations=50):
    n = n_dates * n_stations
    obs = RNG.gamma(2, 3, n)
    return pd.DataFrame({
        'date': np.repeat(pd.date_range('2024-01-01', periods=n_dates).strftime('%Y%m%d'), n_stations),
        'lat': np.tile(np.arange(n_stations) * 0.5, n_dates), 'lon': 5., 'station_id': np.tile(np.arange(n_stations), n_dates),
        'step': 24, 'forecast_day': 1, 'obs_value': obs,
        'fc1_value': obs + RNG.normal(0, 3, n), 'fc2_value': obs + RNG.normal(0, 1, n)})


def test_deterministic_common_sample_and_significance():
    data = _det_data()
    data.loc[data.index[:100], 'fc1_value'] = np.nan
    config = {'variable': '10ff', 'scores': {'deterministic': ['ETS', 'twMAE', 'mae']},
              'bootstrap': {'enabled': True, 'n_samples': 200}}
    names = {'fc1_name': 'A', 'fc2_name': 'B'}
    _, first = det_scores.run_step6(config, data, 8.0, 'above', names)
    _, second = det_scores.run_step6(config, data, 8.0, 'above', names)
    row = first['by_leadtime'].iloc[0]
    pd.testing.assert_frame_equal(first['by_leadtime'], second['by_leadtime'])      # same seed
    assert row['n_samples'] == len(data) - 100
    valid = data.iloc[100:]
    assert row['mae_fc2'] == pytest.approx((valid['fc2_value'] - valid['obs_value']).abs().mean())
    assert row['mae_diff_ci_low'] <= row['mae_diff_ci_high'] < 0        # model 2 has smaller errors


def test_ensemble_common_sample():
    data = pd.DataFrame({'obs_value': [1., 2., 3., np.nan], 'fc1_member_0': [1., np.nan, 3., 4.],
                         'fc1_member_1': np.nan, 'fc2_member_0': [1., 2., 3., 4.]})
    common = ens_scores._common_sample(data)
    assert common.index.tolist() == [0, 2] and 'fc1_member_1' not in common


@pytest.mark.parametrize('event_type', ['above', 'below'])
def test_brier_counts_ties_as_events(event_type):
    """An observation or member equal to the threshold is an event, also in float32 (0.7)."""
    data = pd.DataFrame({'obs_value': [0.7] * 50, **{f'fc1_member_{m}': [0.7] * 50 for m in range(4)}},
                        dtype='float32')
    scores = ens_scores.calculate_ensemble_scores(data, 0.7, event_type, ['Brier'], 'fc1')
    assert scores['Brier'] == pytest.approx(0.0, abs=1e-12)
