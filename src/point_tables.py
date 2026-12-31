"""
The table of one forecast step at the stations, built in the same way by the extraction backends.

A backend retrieves the fields and samples them at the stations; the units, missing observations,
area, accumulation and (ensemble) lapse-rate correction are treated here.
"""

import numpy as np
import pandas as pd

from utils import physical_variable, unit_factor

ZERO_CELSIUS = 273.15
G = 9.80665
MAX_CORRECTION = 50.0         # degrees C, lapse-rate correction beyond which a station is not used
# Ratio of the mean forecast to the mean observation beyond which the units must be different
MAX_UNIT_RATIO = 50.0
MIN_STATIONS_UNIT_CHECK = 200


def to_celsius(values):
    """Temperatures in degrees C; an array whose median is above 150 is in kelvin."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values) & (np.abs(values) < 1e30)]
    return values - ZERO_CELSIUS if finite.size and np.median(finite) > 150 else values


def accumulation(now, before):
    """Precipitation between two steps, for every member of `now`; small negative values from the
    packing of the GRIB fields are set to 0."""
    absent = sorted(set(now) - set(before))
    if absent:
        raise ValueError(f"the earlier step of the accumulation has no {', '.join(absent)}")
    return {k: np.maximum(now[k] - before[k], 0.0) for k in now}


def wind_speed(u, v):
    """Wind speed from the components, for every member."""
    if set(u) != set(v):
        raise ValueError(f"10u and 10v have different members: {sorted(set(u) ^ set(v))}")
    return {k: np.sqrt(u[k] ** 2 + v[k] ** 2) for k in u}


def check_members(values, n_members, control, label):
    """Raise unless the values have the control (if wanted) and members 1..n_members."""
    expected = {f'member_{m}' for m in range(0 if control else 1, n_members + 1)}
    if set(values) != expected:
        absent = sorted(expected - set(values), key=lambda k: int(k[7:]))
        raise ValueError(
            f"{label}: {len(expected) - len(absent)} of {len(expected)} members found, without "
            f"{', '.join(absent[:5])}{' ...' if len(absent) > 5 else ''}. If this model has no control forecast "
            f"set control_source: {{mode: omit}}; if it has fewer members set its n_members (see the user guide)")


def _check_units(variable, label, forecast, observed):
    """Precipitation forecasts and observations must be in the same unit (mm)."""
    ok = np.isfinite(forecast) & np.isfinite(observed)
    if physical_variable(variable) != 'tp24' or ok.sum() < MIN_STATIONS_UNIT_CHECK:
        return
    f, o = forecast[ok].mean(), observed[ok].mean()
    if o > 0.1 and not o / MAX_UNIT_RATIO < f < o * MAX_UNIT_RATIO:
        raise ValueError(f"{label}: mean precipitation {f:.3g} mm, observed {o:.3g} mm. Check "
                         f"unit_conversion_factor of this model (1000 for GRIB files in m, 1 for files in mm)")


def step_table(config, date, step, valid_time, stations, fc1, fc2, fields, box=None):
    """DataFrame with one row per station.

    stations   DataFrame with station_id, lat, lon, obs_height (NaN if unknown) and obs_value
    fc1, fc2   {'value': array} or {'member_<m>': array}, in the units of the model
    fields     {'sdfor', 'lsm', 'fc1_height', 'fc2_height'}: array at the stations or None
    box        [North, West, South, East] of the stations to keep, or None
    In ensemble mode the lapse-rate correction is applied here; in deterministic mode the heights
    are stored and the correction is applied when the data is loaded (filter.py).
    """
    variable, ensemble = config['variable'], config.get('mode') == 'ensemble'
    temperature = physical_variable(variable) == '2t'
    n = len(stations)
    heights = {k: np.full(n, np.nan) if fields.get(k) is None else np.asarray(fields[k], dtype=float)
               for k in ('sdfor', 'lsm', 'fc1_height', 'fc2_height')}
    lat, lon = stations['lat'].to_numpy(float), stations['lon'].to_numpy(float)
    obs = stations['obs_value'].to_numpy(float)
    obs = np.where(np.abs(obs) < 1e30, obs, np.nan)
    if temperature:
        obs = to_celsius(obs)
    obs_height = stations['obs_height'].to_numpy(float)
    obs_height = np.where((obs_height > -500) & (obs_height < 9000), obs_height, np.nan)

    keep = np.isfinite(obs)
    if box is not None:
        north, west, south, east = box
        keep &= (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)

    settings = config.get('preprocess') or {}
    lapse_rate = temperature and settings.get('lapse_rate_correction', True)
    if lapse_rate and n and not np.isfinite(obs_height).any():
        raise ValueError("No station has a height, which preprocess.lapse_rate_correction needs. Add the elevation "
                         "to the observation files, or set the option to false.")
    correct = ensemble and lapse_rate                   # deterministic: applied by filter.py
    values = {}
    for number, forecast in ((1, fc1), (2, fc2)):
        name = f'fc{number}'
        model = config['read_data'][f'forecast_model{number}']
        factor = unit_factor(config, f'forecast_model{number}')
        correction = 0.0
        if correct:
            correction = settings.get('lapse_rate', -0.0065) * (obs_height - heights[f'{name}_height'])
            keep &= np.abs(correction) <= MAX_CORRECTION            # also removes unknown heights
        for key, v in forecast.items():
            v = np.asarray(v, dtype=float)
            if len(v) != n:
                raise ValueError(f"{model['name']}: {len(v)} values for {n} stations")
            v = to_celsius(v) if temperature else v * factor
            values[f'{name}_{key}'] = v + correction
        first = next(iter(forecast))
        _check_units(variable, model['name'], values[f'{name}_{first}'], obs)

    table = {'date': date.strftime('%Y%m%d'), 'step': step, 'valid_time': valid_time.strftime('%Y%m%d%H'),
             'station_id': stations['station_id'].astype(str).to_numpy(), 'lat': lat, 'lon': lon}
    if not ensemble:
        table.update(obs_height=obs_height, fc1_height=heights['fc1_height'], fc2_height=heights['fc2_height'])
    table.update(sdfor=heights['sdfor'], lsm=heights['lsm'], obs_value=obs, **values)
    df = pd.DataFrame(table)
    if ensemble:
        df['forecast_day'] = (step - 1) // 24 + 1
    return df[keep].reset_index(drop=True)


def by_day(tables):
    """{forecast day: DataFrame} from a list of (step, DataFrame)."""
    days = {}
    for step, df in tables:
        if len(df):
            days.setdefault((step - 1) // 24 + 1, []).append(df)
    return {d: pd.concat(parts, ignore_index=True) for d, parts in days.items()}


def check_fields(config, fields):
    """Raise when a static field needed by the configuration is absent. `fields` has the names of
    step_table (any value; None for absent)."""
    cfg = config.get('filter') or {}
    needed = []
    if physical_variable(config['variable']) == '2t' and \
            (config.get('preprocess') or {}).get('lapse_rate_correction', True):
        needed += [('fc1_height', 'orography of model 1', 'preprocess.lapse_rate_correction'),
                   ('fc2_height', 'orography of model 2', 'preprocess.lapse_rate_correction')]
    if cfg.get('orography_type') not in (None, 'all', ['all']):
        needed.append(('sdfor', 'standard deviation of the orography (sdfor)', 'filter.orography_type'))
    if cfg.get('remove_coastal_stations', True):
        needed.append(('lsm', 'land-sea mask', 'filter.remove_coastal_stations'))
    for name, description, option in needed:
        if fields.get(name) is None:
            raise FileNotFoundError(f"The {description} is needed by {option} and is not available. Give its GRIB "
                                    f"file in auxiliary_fields, or change that option.")
    for name in ('sdfor', 'lsm'):
        if fields.get(name) is None:
            print(f"  NOTE: {name} is not available; its column will be empty")
