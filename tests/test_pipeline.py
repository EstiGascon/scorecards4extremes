"""End-to-end runs of run.main() on small synthetic extractions, in both modes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import run  # noqa: E402

N_MEMBERS = 5
DATES = pd.date_range('2024-01-01', '2024-03-30').strftime('%Y%m%d')


def _extraction(folder, mode, days=(1, 2), freq=6, variable='10ff'):
    """20 inland stations in Europe, 5 coastal ones and 5 in North America (both windier)."""
    rng = np.random.default_rng(0)
    stations = ([(i, 45 + i * 0.2, 5 + i * 0.3, 1.0, 5.) for i in range(20)]
                + [(100 + i, 50 + i * 0.1, i * 0.1, 0.5, 15.) for i in range(5)]
                + [(200 + i, 40 + i * 0.1, -100 + i * 0.1, 1.0, 15.) for i in range(5)])
    frames = {}
    for day in days:
        steps = range((day - 1) * 24 + freq, day * 24 + 1, freq)
        index = pd.MultiIndex.from_product([DATES, steps, range(len(stations))], names=['date', 'step', 'i'])
        df = index.to_frame(index=False)
        table = pd.DataFrame(stations, columns=['station_id', 'lat', 'lon', 'lsm', 'base'])
        df = df.join(table, on='i').drop(columns='i')
        df['sdfor'] = np.where(df['station_id'] % 2, 10., 80.)
        n = len(df)
        df['obs_value'] = (df.pop('base') + rng.normal(0, 2, n)).clip(lower=0)
        for model, error in (('fc1', 2.0), ('fc2', 1.0)):
            names = [f'{model}_member_{m}' for m in range(N_MEMBERS)] if mode == 'ensemble' else [f'{model}_value']
            for c in names:
                df[c] = (df['obs_value'] + rng.normal(0, error, n)).clip(lower=0)
        ens = '_ens' if mode == 'ensemble' else ''
        folder.mkdir(parents=True, exist_ok=True)
        df.to_parquet(folder / f'{variable}_A_vs_B{ens}_day{day}.parquet')
        frames[day] = df
    return frames


def _config(tmp_path, mode, **changes):
    scores = {'ensemble': ['twCRPS', 'fair_CRPS']} if mode == 'ensemble' else {'deterministic': ['ETS', 'twMAE']}
    config = {
        'variable': '10ff', 'start_date': '2024-01-01', 'end_date': '2024-01-31', 'mode': mode,
        'forecast_days': [1, 2], 'lead_time_frequency': 6,
        'skip_extraction_if_exists': True, 'skip_scoring_if_exists': False,
        'read_data': {'forecast_model1': {'name': 'A', 'source': 'quaver'},
                      'forecast_model2': {'name': 'B', 'source': 'quaver'}, 'observation_source': 'quaver'},
        'preprocess': {}, 'backend': 'quaver_extract',
        'extract_points': {'output_path': str(tmp_path / 'ext'), 'save_format': 'pandas'},
        'filter': {'area': 'europe', 'remove_coastal_stations': True},
        'threshold': {'method': 'fixed', 'event_type': 'above', 'fixed': {'value': 6.0}},
        'scores': scores, 'bootstrap': {'enabled': False},
        'save': {'output_directory': str(tmp_path / 'res'), 'save_scores_csv': True},
        'plot': {'enabled': False},
    }
    for key, value in changes.items():
        if isinstance(value, dict) and key in ('filter', 'extract_points'):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


def _run(tmp_path, config, monkeypatch):
    file = tmp_path / 'config.yaml'
    file.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, 'argv', ['run.py', str(file)])
    run.main()


def _scores(tmp_path, name='10ff_6.0ms', folder='res'):
    return pd.read_csv(tmp_path / folder / f'scores_by_leadtime_{name}.csv')


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
def test_sample_is_the_one_of_the_configuration(tmp_path, monkeypatch, mode):
    """Period, area, coast, quality control, complete days and daily means, in both modes."""
    frames = _extraction(tmp_path / 'ext', mode)
    file = next((tmp_path / 'ext').glob('*day1.parquet'))
    df = frames[1]
    first = (df['date'] == '20240110') & (df['station_id'] == 0)
    df.loc[first & (df['step'] == 6), 'obs_value'] = 999.               # sensor error
    df = df.drop(df.index[(df['date'] == '20240111') & (df['station_id'] == 1) & (df['step'] == 12)])
    df.to_parquet(file)
    _run(tmp_path, _config(tmp_path, mode), monkeypatch)
    scores = _scores(tmp_path)
    assert scores['forecast_day'].tolist() == [1, 2]
    assert scores['n_samples'].tolist() == [31 * 20 - 2, 31 * 20]
    settings = json.loads((tmp_path / 'res' / 'settings_10ff_6.0ms.json').read_text())
    assert settings['period'] == ['2024-01-01', '2024-01-31']


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
@pytest.mark.parametrize('method', [
    {'method': 'dataset_climatology', 'event_type': 'above', 'dataset_climatology': {'percentile': 90}},
    {'method': 'fixed', 'event_type': 'below', 'fixed': {'value': 3.0}}])
def test_threshold_methods_run(tmp_path, monkeypatch, mode, method):
    _extraction(tmp_path / 'ext', mode, days=(1,))
    _run(tmp_path, _config(tmp_path, mode, forecast_days=[1], threshold=method), monkeypatch)
    name = '10ff_90th' if method['method'] == 'dataset_climatology' else '10ff_3.0ms'
    assert _scores(tmp_path, name)['n_samples'].tolist() == [620]


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
def test_saved_scores_are_reused_only_with_the_same_settings(tmp_path, monkeypatch, capsys, mode):
    _extraction(tmp_path / 'ext', mode, days=(1,))
    config = _config(tmp_path, mode, forecast_days=[1], skip_scoring_if_exists=True)
    _run(tmp_path, config, monkeypatch)
    file = tmp_path / 'res' / 'scores_by_leadtime_10ff_6.0ms.csv'
    before = file.stat().st_mtime_ns
    _run(tmp_path, config, monkeypatch)
    assert file.stat().st_mtime_ns == before
    config['end_date'] = '2024-02-10'
    with pytest.raises(SystemExit) as error:
        _run(tmp_path, config, monkeypatch)
    assert error.value.code == 1 and file.stat().st_mtime_ns == before
    assert 'made with other settings' in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
def test_errors_end_with_status_1(tmp_path, monkeypatch, mode):
    _extraction(tmp_path / 'ext', mode, days=(1,))
    # The extraction has no data of the period
    with pytest.raises(SystemExit) as error:
        _run(tmp_path, _config(tmp_path, mode, forecast_days=[1], start_date='2023-01-01',
                               end_date='2023-01-31'), monkeypatch)
    assert error.value.code == 1
    # An unknown area is never ignored
    with pytest.raises(SystemExit) as error:
        _run(tmp_path, _config(tmp_path, mode, forecast_days=[1], filter={'area': 'atlantis'}), monkeypatch)
    assert error.value.code == 1


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
def test_seasons_and_terrain(tmp_path, monkeypatch, mode):
    _extraction(tmp_path / 'ext', mode, days=(1,))
    config = _config(tmp_path, mode, forecast_days=[1], end_date='2024-03-30',
                     filter={'season': [[1], 'FM'], 'orography_type': ['flat', 'hilly']})
    _run(tmp_path, config, monkeypatch)
    for season, n_dates in (('J', 31), ('FM', 59)):
        for terrain in ('flat', 'hilly'):
            assert _scores(tmp_path, f'10ff_6.0ms_{season}_{terrain}')['n_samples'].tolist() == [n_dates * 10]


def test_seasons_with_the_same_name_are_an_error(tmp_path, monkeypatch, capsys):
    _extraction(tmp_path / 'ext', 'deterministic', days=(1,))
    config = _config(tmp_path, 'deterministic', forecast_days=[1], filter={'season': [[1], [6]]})
    with pytest.raises(SystemExit):
        _run(tmp_path, config, monkeypatch)
    assert 'same file name' in capsys.readouterr().out


def test_failed_region_ends_with_status_1(tmp_path, monkeypatch, capsys):
    """One region without data: the other one is verified and the run is reported as failed."""
    _extraction(tmp_path / 'ext_europe', 'deterministic', days=(1,))
    monkeypatch.setitem(run.EXTRACTION_MODULES, 'quaver_extract', 'module_that_does_not_exist')
    config = _config(tmp_path, 'deterministic', forecast_days=[1], filter={'area': None},
                     extract_points={'area': ['europe', 'tropics']})
    with pytest.raises(SystemExit) as error:
        _run(tmp_path, config, monkeypatch)
    assert error.value.code == 1
    assert _scores(tmp_path, folder='res_europe')['n_samples'].tolist() == [31 * 25]
    assert 'FAILED: 1 of 2 regions (tropics)' in capsys.readouterr().out


def test_only_the_missing_days_are_extracted(tmp_path, monkeypatch):
    import types
    _extraction(tmp_path / 'ext', 'ensemble', days=(1,))
    asked = []

    def run_step3_ensemble(config, paths, settings):
        asked.append(config['forecast_days'])
        _extraction(tmp_path / 'ext', 'ensemble', days=config['forecast_days'])
    monkeypatch.setitem(sys.modules, 'quaver_extract', types.SimpleNamespace(run_step3_ensemble=run_step3_ensemble))
    _run(tmp_path, _config(tmp_path, 'ensemble'), monkeypatch)
    assert asked == [[2]] and _scores(tmp_path)['forecast_day'].tolist() == [1, 2]


def test_lead_times_must_be_extracted(tmp_path, monkeypatch):
    _extraction(tmp_path / 'ext', 'ensemble')
    _run(tmp_path, _config(tmp_path, 'ensemble', filter={'lead_times': [48]}), monkeypatch)
    assert _scores(tmp_path)['forecast_day'].tolist() == [2]
    with pytest.raises(SystemExit):
        _run(tmp_path, _config(tmp_path, 'ensemble', filter={'lead_times': [72]}), monkeypatch)


def test_example_configuration_is_valid():
    config = run.load_config(Path(__file__).resolve().parent.parent / 'config_example.yaml')
    assert run.days_to_score(config) and run.region_configs(config)
