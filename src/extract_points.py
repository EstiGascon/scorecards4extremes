"""
STEP 3: EXTRACT POINT DATA FROM LOCAL GRIB FILES
================================================
Forecasts at the observation stations (nearest grid point), for the deterministic and the
ensemble mode. Also used after a MARS/STVL retrieval, which writes the same kind of files.

Forecast files, one per initial date (00 UTC) in the folder of each model, <name> and the
text after the date being optional:
    2t_<name>_<YYYYMMDD>.grib
    10u_<name>_<YYYYMMDD>.grib and 10v_<name>_<YYYYMMDD>.grib, or 10uv_<name>_<YYYYMMDD>.grib
    tp_<name>_<YYYYMMDD>.grib or tp24_<name>_<YYYYMMDD>.grib, accumulated from the start of the forecast
Observation files, one per valid time, in Geopoints format:
    <2t|10ff|tp24>_obs_<YYYYMMDDHH>.geo (or .gpt)
    <2t|10ff|tp24>_<YYYYMMDD>.gpt for 00 UTC

The result is one parquet file per forecast day, see extraction_cache.py.
"""

import re
from pathlib import Path

import metview as mv
import numpy as np
import pandas as pd

import areas
from extraction_cache import extract_dates
from point_tables import (G, accumulation, by_day, check_fields, check_members, step_table, to_celsius,  # noqa: F401
                          wind_speed)
from utils import compute_steps, has_control, member_count, physical_variable

# Default static fields (ECMWF systems); give others in auxiliary_fields
DEFAULT_FIELDS = '/ec/vol/destine/continuous_evaluation'
DEFAULT_SDFOR = f'{DEFAULT_FIELDS}/sdfor_tco1279.grib'
DEFAULT_LSM = f'{DEFAULT_FIELDS}/lsm_tco1279.grib'
DEFAULT_OROGRAPHY = f'{DEFAULT_FIELDS}/hres_orog.grib'
ACCUMULATION = 24             # hours, tp24


# ------------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------------
def forecast_file(folder, params, date):
    """The GRIB file of a date: <param>[_<text>]_<date>[_<text>].grib, or None. Two are an error."""
    pattern = re.compile(rf"({'|'.join(params)})(_.+)?_{date}([_.].+)?\.grib")
    found = sorted(p for p in Path(folder).glob(f'*{date}*.grib') if pattern.fullmatch(p.name))
    if len(found) > 1:
        raise ValueError(f"several files for {date} in {folder}: {', '.join(p.name for p in found)}")
    return found[0] if found else None


def open_forecast(folder, name, variable, date):
    """{GRIB parameter: fieldset} of a model for one date."""
    pvar = physical_variable(variable)
    if pvar == '10ff':
        files = {p: forecast_file(folder, [p], date) for p in ('10u', '10v')}
        both = forecast_file(folder, ['10uv'], date)
        if None in files.values() and both:
            files = {'10u': both, '10v': both}
    else:
        files = {'2t': forecast_file(folder, ['2t'], date)} if pvar == '2t' else \
                {'tp': forecast_file(folder, ['tp', 'tp24'], date)}
    absent = [p for p, f in files.items() if f is None]
    if absent:
        raise FileNotFoundError(f"{name}: no {' or '.join(absent)} file for {date} in {folder}")
    return {p: mv.read(str(f)) for p, f in files.items()}


def observation_file(folder, variable, valid):
    """The observation file of a valid time, or None."""
    pvar = physical_variable(variable)
    names = [f'{pvar}_obs_{valid:%Y%m%d%H}.geo', f'{pvar}_obs_{valid:%Y%m%d%H}.gpt']
    if valid.hour == 0:
        names.append(f'{pvar}_{valid:%Y%m%d}.gpt')
    return next((Path(folder) / n for n in names if (Path(folder) / n).exists()), None)


def read_stations(path):
    """Observations of a Geopoints file: (Metview object, DataFrame of step_table)."""
    try:
        obs = mv.remove_duplicates(mv.read(str(path)))
        lat, lon, value = (np.asarray(get(obs), dtype=float) for get in (mv.latitudes, mv.longitudes, mv.values))
    except Exception as e:
        raise ValueError(f"{path} cannot be read as a Geopoints file; the format is described in "
                         f"docs/USER_GUIDE.md, section 14 ({e})") from e
    # Metview returns 0 for a column that the file does not have, so the columns are checked first.
    # The traditional format (lat, long, level, date, time, value) has the station height as level.
    columns = obs.columns()
    height = np.full(lat.size, np.nan)
    if 'elevation' in columns:
        height = np.asarray(mv.elevations(obs), dtype=float)
    elif 'level' in columns:
        level = np.asarray(mv.levels(obs), dtype=float)
        height = level if np.any(level != 0) else height
    height = np.where((height > -500) & (height < 9000), height, np.nan)
    ids = ['' if i is None else str(i).strip() for i in mv.stnids(obs)]
    if len(ids) != lat.size or any(i in ('', '?', 'None', 'nan') for i in ids):
        ids = [f'{a:.3f}_{b:.3f}' for a, b in zip(lat, lon)]
    return obs, pd.DataFrame({'station_id': ids, 'lat': lat, 'lon': lon, 'obs_height': height,
                              'obs_value': value})


def static_fields(config):
    """Fields of auxiliary_fields as {'sdfor', 'lsm', 'fc1_height', 'fc2_height'}: fieldset or None."""
    aux = config.get('auxiliary_fields') or {}
    m1, m2 = aux.get('model1') or {}, aux.get('model2') or {}
    paths = {'sdfor': aux.get('sdfor_path', DEFAULT_SDFOR),
             'lsm': aux.get('lsm_path') or m1.get('lsm_path') or DEFAULT_LSM}
    if physical_variable(config['variable']) == '2t':
        paths['fc1_height'] = m1.get('orog_path') or aux.get('orog_path') or DEFAULT_OROGRAPHY
        paths['fc2_height'] = m2.get('orog_path') or aux.get('orog_path') or DEFAULT_OROGRAPHY
    fields = {}
    for name, path in paths.items():
        fields[name] = mv.read(str(path)) if path and Path(path).exists() else None
        print(f"  {name:<11}: {path}{'' if fields[name] is not None else '  (NOT FOUND)'}")
    check_fields(config, fields)
    return fields


# ------------------------------------------------------------------------------------------------
# Values at the stations
# ------------------------------------------------------------------------------------------------
def nearest(field, obs):
    """Nearest grid point values of a single field at the stations of a Metview geopoints."""
    return np.asarray(mv.values(mv.nearest_gridpoint(field, obs)), dtype=float)


def deterministic_values(grib, param, step, obs, stations, label):
    """{'value': array} of one parameter and step."""
    field = mv.read(data=grib, param=param, step=step)
    n = 0 if field is None else len(field)
    if n != 1:
        raise ValueError(f"{label}: {n} fields of {param} at step {step} h, expected 1")
    return {'value': nearest(field, obs)}


def ensemble_values(grib, param, step, stations, n_members, control, label):
    """{'member_<m>': array} of one parameter and step; member 0 is the control forecast.

    The control has type cf or, for the operational IFS from Cycle 50r1 (12 May 2026), type fc.
    Members above n_members and an unwanted control are not used.
    """
    fields = mv.read(data=grib, param=param, step=step)
    if fields is None or len(fields) == 0:
        raise ValueError(f"{label}: no {param} at step {step} h")
    types, numbers = mv.grib_get(fields, ['type', 'number'], 'key')
    values = np.atleast_2d(np.asarray(
        mv.nearest_gridpoint(fields, stations['lat'].to_numpy(), stations['lon'].to_numpy()), dtype=float))
    out = {}
    for kind, number, row in zip(types, numbers, values):
        member = 0 if kind in ('cf', 'fc') else int(number)
        if member > n_members or (member == 0 and not control):
            continue
        if f'member_{member}' in out:
            raise ValueError(f"{label}: member {member} of {param} is repeated at step {step} h")
        out[f'member_{member}'] = row
    check_members(out, n_members, control, f"{label}, {param} at step {step} h")
    return out


def model_values(config, key, gribs, step, obs, stations):
    """Values of the variable for one model and step, in the units of the model."""
    label = config['read_data'][key]['name']

    def sample(param, h):
        if config.get('mode') == 'ensemble':
            return ensemble_values(gribs[param], param, h, stations, member_count(config, key),
                                   has_control(config, key), label)
        return deterministic_values(gribs[param], param, h, obs, stations, label)

    pvar = physical_variable(config['variable'])
    if pvar == '10ff':
        return wind_speed(sample('10u', step), sample('10v', step))
    if pvar == '2t':
        return sample('2t', step)
    now = sample('tp', step)
    return accumulation(now, sample('tp', step - ACCUMULATION)) if step > ACCUMULATION else now


def extract_date(config, paths, date, steps, fields, box):
    """{forecast day: DataFrame} of one forecast date."""
    name = date.strftime('%Y%m%d')
    observed, tables = 0, []
    gribs = None
    for step in steps:
        valid = date + pd.Timedelta(hours=step)
        file = observation_file(paths['obs_path'], config['variable'], valid)
        if file is None:
            print(f"      no observations for {valid:%Y-%m-%d %H} UTC (step {step} h)")
            continue
        observed += 1
        if gribs is None:
            gribs = {n: open_forecast(paths[f'fc{n}_path'], paths[f'fc{n}_name'], config['variable'], name)
                     for n in (1, 2)}
        obs, stations = read_stations(file)
        if not len(stations):
            continue
        at_stations = {k: None if f is None else nearest(f, obs) for k, f in fields.items()}
        for k in ('fc1_height', 'fc2_height'):
            if at_stations.get(k) is not None:
                at_stations[k] = at_stations[k] / G         # geopotential to m
        values = [model_values(config, f'forecast_model{n}', gribs[n], step, obs, stations) for n in (1, 2)]
        tables.append((step, step_table(config, date, step, valid, stations, *values, at_stations, box)))
    return by_day(tables)


# ------------------------------------------------------------------------------------------------
# Step 3
# ------------------------------------------------------------------------------------------------
def run_step3(config, paths, preprocess_settings=None):
    """Extract the points of a configuration, deterministic or ensemble."""
    ensemble = config.get('mode') == 'ensemble'
    variable = config['variable']
    if physical_variable(variable) not in ('2t', '10ff', 'tp24'):
        raise ValueError(f"The extraction from local GRIB files does not support variable '{variable}'")
    steps = sorted({int(s) for s in compute_steps(config)[0] if s > 0})
    if variable == 'tp24':
        steps = [s for s in steps if s >= ACCUMULATION]
    box = areas.bounding_box(config['extract_points'].get('area'))

    print("\n" + "="*80)
    print(f"STEP 3: EXTRACT {'ENSEMBLE ' if ensemble else ''}POINT DATA (local GRIB files)")
    print("="*80)
    print(f"  Output     : {config['extract_points']['output_path']}")
    print(f"  Dates      : {config['start_date']} to {config['end_date']}")
    print(f"  Steps      : {steps}")
    print(f"  Area       : {'all stations' if box is None else box}")
    for n in (1, 2):
        members = ''
        if ensemble:
            key = f'forecast_model{n}'
            members = f", {member_count(config, key)} members{' + control' if has_control(config, key) else ''}"
        print(f"  Model {n}    : {paths[f'fc{n}_name']} ({paths[f'fc{n}_path']}{members})")
    fields = static_fields(config)

    base = f"{variable}_{paths['fc1_name']}_vs_{paths['fc2_name']}{'_ens' if ensemble else ''}"
    extract_dates(config, base, lambda date: extract_date(config, paths, date, steps, fields, box))
    print("\n✓ Step 3 complete")


run_step3_ensemble = run_step3
