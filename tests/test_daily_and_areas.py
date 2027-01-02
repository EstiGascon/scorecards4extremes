"""Daily values, areas, filters, bootstrap and thresholds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import areas  # noqa: E402
import bootstrap  # noqa: E402
import filter as filters  # noqa: E402
import season_utils  # noqa: E402
import threshold  # noqa: E402
from daily_aggregation import aggregate_to_daily, is_subdaily  # noqa: E402


def _data(steps, values, **columns):
    n = len(steps)
    return pd.DataFrame({'lat': 45., 'lon': 5., 'station_id': 1, 'date': '20240101', 'step': steps,
                         'obs_value': np.array(values, float), 'fc1_value': np.array(values, float) + 1,
                         'fc2_value': np.array(values, float) - 1, **columns}, index=range(n))


@pytest.mark.parametrize('variable, expected', [('mx2t', 4.), ('mn2t', 1.), ('2t', 2.5), ('mx10ff', 4.), ('10ff', 2.5)])
def test_daily_value(variable, expected):
    daily, _ = aggregate_to_daily(_data([0, 6, 12, 18, 24], [99, 1, 2, 3, 4]), None,
                                  {'variable': variable, 'lead_time_frequency': 6})
    assert daily['obs_value'].tolist() == [expected] and daily['fc1_value'].tolist() == [expected + 1]
    assert daily['step'].tolist() == [15] and daily['forecast_day'].tolist() == [1]


def test_incomplete_days():
    full = _data([6, 12, 18, 24], [1, 2, 3, 4])
    part = _data([6, 12, 24], [1, 2, 3], lat=50.)
    missing = _data([6, 12, 18, 24], [1, 2, np.nan, 4], lat=55.)
    data = pd.concat([full, part, missing], ignore_index=True)
    config = {'variable': 'mx2t', 'lead_time_frequency': 6}
    daily, _ = aggregate_to_daily(data, None, config)
    assert daily['lat'].tolist() == [45., 55.] and np.isnan(daily['obs_value'].iloc[1])
    daily, _ = aggregate_to_daily(data, None, {**config, 'filter': {'require_complete_days': False}})
    assert daily['lat'].tolist() == [45., 50., 55.]
    # Some CAMS networks only measure in daylight
    daily, _ = aggregate_to_daily(data, None, {'variable': 'aod500', 'lead_time_frequency': 6})
    assert len(daily) == 3


def test_daily_precipitation_is_the_total_of_the_day():
    """6-hourly steps hold overlapping 24 h totals: they are not averaged."""
    daily, thr = aggregate_to_daily(_data([54, 60, 66, 72], [10, 20, 30, 40]), pd.Series([1., 2., 3., 4.]),
                                    {'variable': 'tp24', 'lead_time_frequency': 6})
    assert daily['obs_value'].tolist() == [40.] and daily['step'].tolist() == [72] and thr.tolist() == [4.]


def test_subdaily_from_explicit_steps():
    assert is_subdaily({'steps': [6, 12, 18, 24]}) and not is_subdaily({'steps': [24, 48]})
    assert not is_subdaily({'steps': [6, 12], 'skip_daily_aggregation': True})


def test_areas():
    assert areas.as_list([68, -15, 27, 50]) == [[68, -15, 27, 50]]         # one box, not four regions
    assert areas.as_list(['europe', 'tropics']) == ['europe', 'tropics'] and areas.as_list(None) == [None]
    for wrong in ('atlantis', [27, -15, 68, 50], [68, -15, 27, 190], {'exclude': ['europe']}):
        with pytest.raises(ValueError):
            areas.include_exclude(wrong)


def test_filters_that_cannot_be_applied_are_errors():
    data = _data([24], [1])
    with pytest.raises(ValueError):
        filters.filter_orography(data, 'flat', {})
    with pytest.raises(ValueError):
        filters.filter_orography(data.assign(sdfor=1.), 'mountain', {})
    with pytest.raises(ValueError):
        filters.filter_coastal(data, {})
    with pytest.raises(ValueError):
        season_utils.resolve_season('XYZ')


def test_quality_control_checks_members():
    data = pd.DataFrame({'obs_value': [5., 999., 5.], 'fc1_member_0': [5., 5., -999.]})
    assert filters.quality_control(data, '10ff', {}).index.tolist() == [0]
    wind = pd.DataFrame({'obs_value': [69., 80.], 'fc1_value': [5., 5.]})
    assert filters.quality_control(wind, 'mx10ff', {}).index.tolist() == [0]
    assert filters.quality_control(wind, 'mx10ff', {'max_valid_wind_speed': 100.}).index.tolist() == [0, 1]
    rain = pd.DataFrame({'obs_value': [5., -1., 5.], 'fc1_member_0': [5., 5., -0.01]})
    assert filters.quality_control(rain, 'tp24', {}).index.tolist() == [0, 2]


def test_bootstrap_is_reproducible():
    values = np.random.default_rng(1).normal(size=(200, 3))
    dates = np.repeat(np.arange(20), 10)
    a, b, c = (bootstrap.replicate_sums(values, dates, 50, seed) for seed in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert bootstrap.settings({})[1:] == (1000, 0.95, 1)


def test_threshold_month_of_values_at_00_utc():
    """The 24 h total ending at 00 UTC on 1 February is of 31 January."""
    data = pd.DataFrame({'date': ['20240131', '20240131', '20240201'], 'step': [24, 30, 24]})
    assert threshold._valid_months(data).tolist() == [1, 2, 2]


def _climatology_file(folder, month, stations):
    """GEO file as written by obs_clim_local/obsclim.py: {(lat, lon): q99}."""
    lines = ['#GEO', '#FORMAT NCOLS', '#COLUMNS', 'stnid latitude longitude level date time height q99', '#DATA']
    lines += [f'{i} {lat} {lon} 0 20050101 0 0 {q}' for i, ((lat, lon), q) in enumerate(stations.items())]
    (folder / f'clim_tp_1_{month:02d}_20years_2005_2024_65').write_text('\n'.join(lines))


def test_minimum_precipitation_threshold(tmp_path):
    """By default all the percentiles are used, also 0 mm; min_threshold leaves out the lower ones."""
    _climatology_file(tmp_path, 1, {(30., 5.): 0., (35., 5.): 0.9, (40., 5.): 1., (45., 5.): 12.})
    data = _data([24] * 4, [0] * 4)
    data['lat'] = [30., 35., 40., 45.]
    clim = {'path': str(tmp_path), 'percentile': 99}
    config = {'variable': 'tp24', 'threshold': {'method': 'local_obs_climatology', 'event_type': 'above',
                                                'local_obs_climatology': clim}}
    assert np.allclose(threshold.run_step5(config, data)[0], [0., 0.9, 1., 12.])
    clim['min_threshold'] = 1.
    values, _ = threshold.run_step5(config, data)
    assert np.isnan(values[:2]).all() and values[2:].tolist() == [1., 12.]


def test_missing_climatology_month_is_an_error(tmp_path):
    _climatology_file(tmp_path, 1, {(45., 5.): 12.})
    data = _data([24, 24], [0, 0])
    data['date'] = ['20240101', '20240301']
    clim = {'path': str(tmp_path), 'percentile': 99}
    config = {'variable': 'tp24', 'threshold': {'method': 'local_obs_climatology', 'event_type': 'above',
                                                'local_obs_climatology': clim}}
    with pytest.raises(FileNotFoundError):
        threshold.run_step5(config, data)
    clim['allow_missing_months'] = True
    values, _ = threshold.run_step5(config, data)
    assert values[0] == 12. and np.isnan(values[1])


def test_absent_steps_are_reported(capsys):
    aggregate_to_daily(_data([6, 12, 24, 30, 36, 42, 48], range(7)), None,
                       {'variable': 'mx2t', 'forecast_days': [1, 2, 3], 'lead_time_frequency': 6})
    assert 'no values at steps [18] h' in capsys.readouterr().out
