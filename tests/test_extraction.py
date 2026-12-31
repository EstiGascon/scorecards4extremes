"""Extraction: the cache of finished dates, the table of a step, retrieved files and chunks.

No VTB or MARS is needed: the retrieval is replaced by small functions. Metview is used only by
the test of the observation files, which is skipped without it.
"""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import chunk_extraction  # noqa: E402
import extraction_cache as cache  # noqa: E402
import mars_retrieve  # noqa: E402
import point_tables  # noqa: E402
import utils  # noqa: E402


def config(tmp_path, **changes):
    c = {'variable': '10ff', 'mode': 'deterministic', 'start_date': '2024-01-01', 'end_date': '2024-01-05',
         'steps': [24, 48], 'preprocess': {}, 'filter': {},
         'read_data': {'forecast_model1': {'name': 'A', 'source': 'local_grib', 'local_grib': {'path': '/a'}},
                       'forecast_model2': {'name': 'B', 'source': 'local_grib', 'local_grib': {'path': '/b'}},
                       'observation_source': 'local_gpt', 'local_gpt': {'path': '/o'}},
         'extract_points': {'output_path': str(tmp_path / 'out'), 'area': 'europe'}}
    c.update(changes)
    return c


def tables(date, value=1.0):
    return {d: pd.DataFrame({'date': date.strftime('%Y%m%d'), 'step': d * 24, 'station_id': [1, 2],
                             'obs_value': [value, 2.0]}) for d in (1, 2)}


# --- cache --------------------------------------------------------------------------------------
def test_all_dates_are_joined_and_the_cache_removed(tmp_path):
    c = config(tmp_path)
    files = cache.extract_dates(c, 'x', tables)
    assert [f.name for f in files] == ['x_day1.parquet', 'x_day2.parquet']
    df = pd.read_parquet(files[0])
    assert sorted(df['date'].unique()) == [f'2024010{i}' for i in range(1, 6)] and len(df) == 10
    assert df['obs_value'].dtype == np.float32
    assert not (tmp_path / 'out' / '_tmp').exists()
    stored = cache.file_settings(files[0])
    assert stored['settings'] == cache.extraction_settings(c) and len(stored['dates']) == 5


def test_a_failed_date_is_an_error_and_only_it_is_tried_again(tmp_path):
    c, tried = config(tmp_path), []

    def extract(date, broken=('20240103',)):
        tried.append(date.strftime('%Y%m%d'))
        if tried[-1] in broken:
            raise RuntimeError('tape not available')
        return tables(date)

    with pytest.raises(RuntimeError, match='1 of 5 dates.*\n.*20240103: RuntimeError: tape not available'):
        cache.extract_dates(c, 'x', extract)
    assert not list((tmp_path / 'out').glob('*.parquet'))
    tried.clear()
    files = cache.extract_dates(c, 'x', lambda d: extract(d, ()))
    assert tried == ['20240103'] and len(pd.read_parquet(files[0])) == 10


@pytest.mark.parametrize('allowed', [True, ['2024-01-03'], [20240103]])
def test_missing_dates_can_be_accepted(tmp_path, allowed):
    c = config(tmp_path)
    c['extract_points']['allow_missing_dates'] = allowed

    def extract(date):
        if date.day == 3:
            raise RuntimeError('does not exist')
        return tables(date)

    files = cache.extract_dates(c, 'x', extract)
    assert len(pd.read_parquet(files[0])) == 8
    assert cache.file_settings(files[0])['missing_dates'] == ['20240103']


def test_other_missing_dates_are_still_an_error(tmp_path):
    c = config(tmp_path)
    c['extract_points']['allow_missing_dates'] = ['2024-01-02']

    def extract(date):
        if date.day == 3:
            raise RuntimeError('does not exist')
        return tables(date)

    with pytest.raises(RuntimeError, match='20240103'):
        cache.extract_dates(c, 'x', extract)


def test_wrong_settings_stop_after_a_few_dates(tmp_path):
    tried = []

    def extract(date):
        tried.append(date)
        raise ValueError('no such experiment')

    with pytest.raises(RuntimeError, match='The first 3 dates failed.*no such experiment'):
        cache.extract_dates(config(tmp_path), 'x', extract)
    assert len(tried) == 3


def test_a_date_without_marker_is_extracted_again(tmp_path):
    c = config(tmp_path)
    tmp = tmp_path / 'out' / '_tmp'
    tmp.mkdir(parents=True)
    pd.DataFrame({'date': ['20240101'], 'step': [24], 'obs_value': [99.]}).to_parquet(tmp / '20240101_day1.parquet')
    files = cache.extract_dates(c, 'x', tables)
    assert pd.read_parquet(files[0])['obs_value'].max() == 2


def test_dates_outside_the_period_are_not_joined(tmp_path):
    c = config(tmp_path)
    cache.extract_dates(c, 'x', tables, merge=False)
    files = cache.extract_dates({**c, 'end_date': '2024-01-02'}, 'x', None)
    assert sorted(pd.read_parquet(files[0])['date'].unique()) == ['20240101', '20240102']


def test_a_cache_with_other_settings_is_an_error(tmp_path):
    c = config(tmp_path)
    cache.extract_dates(c, 'x', tables, merge=False)
    other = copy.deepcopy(c)
    other['extract_points']['area'] = 'tropics'
    with pytest.raises(ValueError, match='area'):
        cache.extract_dates(other, 'x', tables)


def test_defer_merge_keeps_the_dates_for_a_later_run(tmp_path):
    c = config(tmp_path)
    first, second = copy.deepcopy(c), copy.deepcopy(c)
    first['extract_points']['defer_merge'] = second['extract_points']['defer_merge'] = True
    first['end_date'], second['start_date'] = '2024-01-03', '2024-01-04'
    assert cache.extract_dates(first, 'x', tables) == [] == cache.extract_dates(second, 'x', tables)
    files = cache.extract_dates(c, 'x', None)       # nothing left to extract
    assert len(pd.read_parquet(files[1])) == 10


def test_dates_without_observations_are_reported_not_failed(tmp_path, capsys):
    files = cache.extract_dates(config(tmp_path), 'x', lambda d: {} if d.day == 2 else tables(d))
    assert len(pd.read_parquet(files[0])) == 8
    assert 'no observations for 1 dates: 20240102' in capsys.readouterr().out
    with pytest.raises(RuntimeError, match='No data was extracted'):
        cache.extract_dates(config(tmp_path / 'b'), 'x', lambda d: {})


def test_columns_missing_in_some_dates_are_empty(tmp_path):
    def extract(date):
        t = tables(date)
        return {d: df.assign(fc1_member_0=1.0) if date.day > 2 else df for d, df in t.items()}

    df = pd.read_parquet(cache.extract_dates(config(tmp_path), 'x', extract)[0])
    assert df['fc1_member_0'].isna().sum() == 4 and (df['fc1_member_0'] == 1).sum() == 6


def test_reuse_of_an_extraction_is_checked(tmp_path):
    c = config(tmp_path)
    file = cache.extract_dates(c, 'x', tables)[0]
    cache.check_existing_file(c, file)
    cache.check_existing_file({**c, 'steps': [24], 'start_date': '2024-01-02'}, file)
    smaller, larger, member = (copy.deepcopy(c) for _ in range(3))
    smaller['extract_points']['area'] = 'france'
    cache.check_existing_file(smaller, file)
    larger['extract_points']['area'] = None
    member['read_data']['forecast_model2']['unit_conversion_factor'] = 2
    for other in (larger, member):
        with pytest.raises(ValueError, match='other settings'):
            cache.check_existing_file(other, file)
    old = tmp_path / 'old_day1.parquet'                 # made before the settings were stored
    pd.DataFrame({'a': [1]}).to_parquet(old)
    cache.check_existing_file(larger, old)


# --- table of a step ----------------------------------------------------------------------------
def step(c, obs, fc1, fc2, fields=None, n=None, **stations):
    n = len(obs)
    st = pd.DataFrame({'station_id': range(n), 'lat': 45., 'lon': np.arange(n) % 10, 'obs_height': 100.,
                       'obs_value': obs, **stations})
    date = pd.Timestamp('2024-01-01')
    fields = fields or {'sdfor': np.ones(n), 'lsm': np.ones(n)}
    return point_tables.step_table(c, date, 30, date + pd.Timedelta(hours=30), st, fc1, fc2, fields, [68, -15, 27, 50])


def test_step_table_selects_stations(tmp_path):
    df = step(config(tmp_path), [1., np.nan, 3e38, 4.], {'value': np.arange(4.)}, {'value': np.arange(4.)},
              lat=[45., 45., 45., 10.])
    assert df['station_id'].tolist() == ['0'] and df['valid_time'].tolist() == ['2024010206']
    assert np.isnan(df['fc1_height'][0]) and df['obs_height'][0] == 100


def test_temperature_unit_is_recognised(tmp_path):
    c = config(tmp_path, variable='2t')
    df = step(c, [10., 12.], {'value': [283.15, 285.15]}, {'value': [10., 12.]})
    np.testing.assert_allclose(df['fc1_value'], [10, 12])
    np.testing.assert_allclose(df['fc2_value'], [10, 12])
    np.testing.assert_allclose(df['obs_value'], [10, 12])


def test_lapse_rate_in_ensemble_mode(tmp_path):
    c = config(tmp_path, variable='2t', mode='ensemble')
    fields = {'fc1_height': np.array([1100., 1100., 9500.]), 'fc2_height': np.full(3, 100.)}
    df = step(c, [10., 10., 10.], {'member_1': np.full(3, 280.)}, {'member_1': np.full(3, 280.)}, fields,
              obs_height=[100., 99999., 100.])
    assert df['station_id'].tolist() == ['0']           # unknown height, correction above 50 degrees
    assert df['fc1_member_1'][0] == pytest.approx(280 - 273.15 + 6.5)
    assert df['fc2_member_1'][0] == pytest.approx(280 - 273.15)
    assert df['forecast_day'].tolist() == [2] and df['sdfor'].isna().all()


@pytest.mark.parametrize('mode', ['deterministic', 'ensemble'])
def test_lapse_rate_needs_station_heights(tmp_path, mode):
    c = config(tmp_path, variable='2t', mode=mode)
    key = 'value' if mode == 'deterministic' else 'member_1'
    args = ([10.], {key: [10.]}, {key: [10.]}, {'fc1_height': [100.], 'fc2_height': [100.]})
    with pytest.raises(ValueError, match='No station has a height'):
        step(c, *args, obs_height=np.nan)
    c['preprocess'] = {'lapse_rate_correction': False}
    assert len(step(c, *args, obs_height=np.nan)) == 1


NCOLS = '#GEO\n#FORMAT NCOLS\n#COLUMNS\n{}\n#DATA\n{}\n'
OBSERVATION_FILES = {
    'documented': (NCOLS.format('stnid latitude longitude level date time elevation value_0',
                                '11035 48.2 16.3667 0 20240101 0 198 269.65\n'
                                '03772 51.4667 -0.45 0 20240101 0 25 275.25'), ['03772', '11035'], [25, 198]),
    'without ids': (NCOLS.format('latitude longitude elevation value_0',
                                 '48.2 16.3667 198 269.65\n51.4667 -0.45 25 275.25'),
                    ['51.467_-0.450', '48.200_16.367'], [25, 198]),
    'traditional': ('#GEO\nPARAMETER = 2t\n#lat long level date time value\n#DATA\n'
                    '48.2 16.3667 198 20240101 0 269.65\n51.4667 -0.45 25 20240101 0 275.25\n',
                    ['51.467_-0.450', '48.200_16.367'], [25, 198]),
    'without heights': (NCOLS.format('stnid latitude longitude value_0',
                                     '11035 48.2 16.3667 269.65\n03772 51.4667 -0.45 275.25'),
                        ['03772', '11035'], [np.nan, np.nan]),
}


@pytest.mark.parametrize('name', OBSERVATION_FILES)
def test_observation_files(tmp_path, name):
    pytest.importorskip('metview', exc_type=Exception)
    import extract_points
    text, ids, heights = OBSERVATION_FILES[name]
    path = tmp_path / '2t_obs_2024010100.geo'
    path.write_text(text)
    _, stations = extract_points.read_stations(path)
    assert stations['station_id'].tolist() == ids
    np.testing.assert_allclose(stations['obs_height'], heights)
    np.testing.assert_allclose(stations['obs_value'], [275.25, 269.65], atol=1e-3)


def test_a_malformed_observation_file_is_named(tmp_path):
    pytest.importorskip('metview', exc_type=Exception)
    import extract_points
    path = tmp_path / '2t_obs_2024010100.geo'
    path.write_text('#GEO\nFORMAT XYV\n#DATA\nlat lon height value\n48.2 16.4 198 -3.5\n')
    with pytest.raises(ValueError, match='2t_obs_2024010100.geo cannot be read'):
        extract_points.read_stations(path)


def test_precipitation_units(tmp_path):
    c = config(tmp_path, variable='tp24')
    obs = np.full(300, 5.)
    df = step(c, obs, {'value': obs / 1000}, {'value': obs / 1000})
    np.testing.assert_allclose(df['fc1_value'], 5)
    c['read_data']['forecast_model2']['unit_conversion_factor'] = 1.0       # model in m, taken as mm
    with pytest.raises(ValueError, match='B: mean precipitation.*unit_conversion_factor'):
        step(c, obs, {'value': obs / 1000}, {'value': obs / 1000})


def test_accumulation_and_wind():
    now, before = {'member_1': np.array([5., 1.])}, {'member_1': np.array([2., 1.001]), 'member_2': np.zeros(2)}
    np.testing.assert_allclose(point_tables.accumulation(now, before)['member_1'], [3, 0])
    with pytest.raises(ValueError, match='member_2'):
        point_tables.accumulation(before, now)
    assert point_tables.wind_speed({'value': np.array([3.])}, {'value': np.array([4.])})['value'][0] == 5
    with pytest.raises(ValueError, match='different members'):
        point_tables.wind_speed(now, before)


def test_members_must_be_complete():
    values = {f'member_{m}': None for m in range(0, 9)}
    point_tables.check_members(values, 8, True, 'A')
    del values['member_3']
    with pytest.raises(ValueError, match='A: 8 of 9 members found, without member_3'):
        point_tables.check_members(values, 8, True, 'A')
    with pytest.raises(ValueError, match='member_0'):
        point_tables.check_members({'member_1': None}, 1, True, 'A')


def test_static_fields_needed_by_the_configuration(tmp_path):
    c = config(tmp_path, filter={'remove_coastal_stations': False, 'orography_type': 'all'})
    point_tables.check_fields(c, {})
    with pytest.raises(FileNotFoundError, match='land-sea mask'):
        point_tables.check_fields({**c, 'filter': {}}, {})
    with pytest.raises(FileNotFoundError, match='orography of model 1'):
        point_tables.check_fields({**c, 'variable': 'mx2t'}, {})


def test_model_options(tmp_path):
    c = config(tmp_path, ensemble={'n_members': 50})
    m = c['read_data']['forecast_model1']
    assert utils.member_count(c, 'forecast_model1') == 50 and utils.has_control(c, 'forecast_model1')
    m.update(source='mars', mars={'number': '1/to/8', 'control_source': {'mode': 'omit'}})
    assert utils.member_count(c, 'forecast_model1') == 8 and not utils.has_control(c, 'forecast_model1')
    m['n_members'] = 5
    assert utils.member_count(c, 'forecast_model1') == 5
    assert utils.unit_factor(c, 'forecast_model1') == 1
    assert utils.unit_factor({**c, 'variable': 'tp24'}, 'forecast_model1') == 1000


# --- quaver_extract with a small copy of the VTB interface -------------------------------------
class Fields:
    """Fieldset: {step: [array per field]}."""
    def __init__(self, data):
        self.data = data

    def header_filter(self, step):
        return Fields({k: v for k, v in self.data.items() if k == step})

    def aligned(self, obs, interpolator=None):
        return self

    def to_dataframe(self):
        return pd.DataFrame({f'value_{i}': a for i, a in enumerate(next(iter(self.data.values())))})

    def __len__(self):
        return sum(map(len, self.data.values()))


@pytest.fixture
def quaver(monkeypatch):
    import quaver_extract as q
    members = {'pf': 3, 'cf': 1, 'fc': 1}

    def mars_retrieve(parameter, date=None, step=0, **kw):
        if np.ndim(step) == 0:                          # static fields
            return Fields({0: [np.ones(2)]})
        if parameter in kw.get('absent', ()) or members[kw['type']] == 0:
            raise RuntimeError('no data')
        return Fields({s: [np.full(2, (i + 1) * s / pd.Timedelta('1h') / 1000) for i in range(members[kw['type']])]
                       for s in step})

    def stvl_retrieve(table, parameter, date, sources, **kw):
        obs = pd.DataFrame({'station_id': ['x', 'y'], 'latitude': [45., 46.], 'longitude': 5., 'elevation': 10.,
                            'value_0': 1.})
        return ObsFields(obs)

    class ObsFields(list):
        def __init__(self, df):
            super().__init__([1])
            self.df = df

        def to_dataframe(self):
            return self.df

    vtb = SimpleNamespace(media=SimpleNamespace(mars_retrieve=mars_retrieve, stvl_retrieve=stvl_retrieve),
                          Fieldset=lambda path: None)
    monkeypatch.setattr(q, '_load_vtb', lambda: (vtb, None))
    return q, members


def quaver_config(tmp_path, mode):
    c = config(tmp_path, variable='tp24', mode=mode, steps=[24, 48], end_date='2024-01-01', ensemble={'n_members': 3})
    for m in ('forecast_model1', 'forecast_model2'):
        c['read_data'][m] = {'name': m[-1], 'source': 'quaver',
                             'quaver': {'class': 'rd', 'expver': 'abcd', 'stream': 'enfo' if mode == 'ensemble' else 'oper',
                                        'type': 'pf' if mode == 'ensemble' else 'fc'}}
    c['read_data'].update(observation_source='quaver', quaver_obs={'sources': ['synop']})
    return c


def test_quaver_deterministic(tmp_path, quaver):
    quaver[0].run_step3(quaver_config(tmp_path, 'deterministic'))
    df = pd.read_parquet(tmp_path / 'out' / 'tp24_1_vs_2_day2.parquet')
    np.testing.assert_allclose(df['fc1_value'], 24)         # 48 mm after 48 h minus 24 mm after 24 h
    assert df['station_id'].tolist() == ['x', 'y'] and df['step'].tolist() == [48, 48]


def test_quaver_ensemble_needs_all_the_members(tmp_path, quaver):
    q, members = quaver
    c = quaver_config(tmp_path, 'ensemble')
    q.run_step3(c)
    df = pd.read_parquet(tmp_path / 'out' / 'tp24_1_vs_2_ens_day1.parquet')
    assert [x for x in df if x.startswith('fc1_')] == ['fc1_member_1', 'fc1_member_2', 'fc1_member_3', 'fc1_member_0']
    members['cf'] = 0
    with pytest.raises(RuntimeError, match='control tp.*mode: omit'):
        q.run_step3(c)
    for m in ('forecast_model1', 'forecast_model2'):
        c['read_data'][m]['quaver']['control_source'] = {'mode': 'omit'}
    c['extract_points']['output_path'] = str(tmp_path / 'omit')
    q.run_step3(c)
    members['pf'] = 2
    c['extract_points']['output_path'] = str(tmp_path / 'less')
    with pytest.raises(RuntimeError, match='2 of 3 members'):
        q.run_step3(c)


# --- files retrieved from MARS ------------------------------------------------------------------
@pytest.fixture
def mars(tmp_path, monkeypatch):
    requests = []

    def run(text):
        keys = dict(line.strip().rstrip(',').split('=', 1) for line in text.splitlines() if '=' in line)
        keys = {k.strip(): v.strip().strip('"') for k, v in keys.items()}
        requests.append(keys)
        if keys['type'] == 'cf' and keys['expver'] == 'noct':
            return 1
        Path(keys['target']).write_text(keys['step'])
        return 0

    monkeypatch.setattr(mars_retrieve, '_run_mars', run)
    monkeypatch.setattr(mars_retrieve, '_check_not_home', str)
    return requests, {'class': 'rd', 'expver': 'abcd', 'stream': 'oper', 'time': '00', 'base_path': str(tmp_path)}


def retrieve(options, steps, mode='deterministic'):
    return mars_retrieve.retrieve_forecast(options, 'mx2t', '2024-01-01', '2024-01-01', steps, mode)


def test_existing_files_are_used_only_with_the_same_request(mars):
    requests, options = mars
    folder = retrieve(options, [24, 48])
    retrieve(options, [24])
    assert len(requests) == 1
    retrieve(options, [72])                             # more steps: the file gets all of them
    assert requests[-1]['step'] == '24/48/72' and (folder / '2t_20240101.grib').read_text() == '24/48/72'
    with pytest.raises(ValueError, match='grid: None -> 0.25/0.25.*base_path'):
        retrieve({**options, 'grid': '0.25/0.25'}, [24])
    assert not list(folder.glob('*.part*'))


def test_a_missing_control_forecast_is_not_hidden(mars, capsys):
    _, options = mars
    options['expver'] = 'noct'
    with pytest.raises(RuntimeError):
        retrieve(options, [24], 'ensemble')
    assert 'mode: omit' in capsys.readouterr().out
    folder = retrieve({**options, 'control_source': {'mode': 'omit'}}, [24], 'ensemble')
    assert [p.name for p in sorted(folder.iterdir())] == ['2t_20240101.grib', '2t_20240101.grib.request.json']
    assert json.loads((folder / '2t_20240101.grib.request.json').read_text())['steps'] == [24]


# --- chunks -------------------------------------------------------------------------------------
def test_chunks_are_merged_only_when_complete(tmp_path):
    import yaml
    c = config(tmp_path)
    file = tmp_path / 'c.yaml'
    file.write_text(yaml.safe_dump(c))
    args = SimpleNamespace(config=file, n_chunks=2)
    periods = [('2024-01-01', '2024-01-03'), ('2024-01-04', '2024-01-05')]

    def chunk(i, start, end):
        part = copy.deepcopy(c)
        part.update(start_date=start, end_date=end)
        part['extract_points']['output_path'] += f'_chunk{i}'
        cache.extract_dates(part, '10ff_A_vs_B', tables)

    chunk(0, *periods[0])
    with pytest.raises(SystemExit, match='_chunk1'):
        chunk_extraction.cmd_merge(args)
    chunk(1, *periods[1])
    chunk_extraction.cmd_merge(args)
    merged = tmp_path / 'out' / '10ff_A_vs_B_day1.parquet'
    assert len(pd.read_parquet(merged)) == 10 and len(cache.file_settings(merged)['dates']) == 5
    chunk(1, '2024-01-03', '2024-01-05')
    with pytest.raises(SystemExit, match='1 dates in common'):
        chunk_extraction.cmd_merge(args)
