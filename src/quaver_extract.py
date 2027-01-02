"""
STEP 3: EXTRACT POINT DATA WITH VTB / QUAVER  (backend: quaver_extract)
======================================================================
Forecasts are retrieved from MARS and observations from STVL with VTB, one initial date at a
time, and interpolated to the stations. Deterministic and ensemble mode. The result has the same
format as the extraction from local GRIB files (extract_points.py), so the next steps are the same.

  - 10 m wind speed is calculated from 10u and 10v at the stations.
  - Precipitation is the difference between two steps, 24 h apart.
  - extract_points.interpolation_method: nearest (default), bilinear or idw.
  - Finished dates are kept in <output_path>/_tmp until the end, see extraction_cache.py.

Requires vtb and metview (ECMWF): module load quaver, or see docs/USER_GUIDE.md.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import areas
from extraction_cache import extract_dates
from mars_retrieve import _ens_control_stream_type
from point_tables import G, accumulation, by_day, check_fields, check_members, step_table, wind_speed
# Importing quaver_backend does not import vtb: _load_vtb does, when it is needed
from quaver_backend import _load_vtb
from utils import compute_steps, has_control, member_count, physical_variable

ACCUMULATION = 24             # hours, tp24
# MARS parameters and STVL parameter of each physical variable
PARAMETERS = {'2t': ['2t'], '10ff': ['10u', '10v'], 'tp24': ['tp']}
OBSERVED = {'2t': '2t', '10ff': '10ff', 'tp24': 'tp'}
INTERPOLATION = {
    'nearest': None, 'nearest_point': None, 'nn': None,         # None: default of VTB
    'bilinear': 'linear_interpolation', 'linear': 'linear_interpolation',
    'linear_interpolation': 'linear_interpolation',
    'idw': 'idw_interpolation', 'idw_interpolation': 'idw_interpolation',
}


def make_interpolator(method):
    """VTB interpolator of extract_points.interpolation_method; None for the nearest point."""
    method = str(method or 'nearest').lower().strip()
    if method not in INTERPOLATION:
        raise ValueError(f"Unknown extract_points.interpolation_method '{method}': use nearest, bilinear or idw")
    if INTERPOLATION[method] is None:
        return None
    from vtb.geo.point_interpolation import point_interpolators
    return point_interpolators[INTERPOLATION[method]]()


# ------------------------------------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------------------------------------
def mars_keys(options, kind, date, n_members=None):
    """MARS keys that identify a model run. kind: deterministic, perturbed or control."""
    keys = {'class': options['class'], 'expver': options['expver']}
    optional = {k: options.get(k) for k in ('model', 'grid', 'interpolation')}
    if kind == 'deterministic':
        keys.update(stream=options.get('stream', 'oper'), type=options.get('type', 'fc'), number=options.get('number'))
    elif kind == 'perturbed':
        keys.update(stream=options.get('stream', 'enfo'), type='pf',
                    number=options.get('number') or f'1/to/{n_members}')
    else:
        control = options.get('control_source') or {}
        if control.get('mode') == 'external':       # control taken from another experiment
            keys = {'class': control['class'], 'expver': control['expver'],
                    'stream': control.get('stream', 'oper'), 'type': control.get('type', 'fc')}
            optional = {'model': control.get('model'), 'grid': control.get('grid', optional['grid']),
                        'interpolation': control.get('interpolation', optional['interpolation'])}
        else:
            keys['stream'], keys['type'] = _ens_control_stream_type(options, date.strftime('%Y%m%d'))
    keys.update(optional)
    return {k: v for k, v in keys.items() if v}


def retrieve(keys, param, date, steps, tmp_dir):
    """VTB fieldset of a parameter for one date and several steps (hours)."""
    vtb, _ = _load_vtb()
    if not keys.get('interpolation'):
        kw = {('class_' if k == 'class' else k): v for k, v in keys.items()}
        fs = vtb.media.mars_retrieve(parameter=param, levtype='sfc', date=date,
                                     step=pd.to_timedelta([f'{h}h' for h in steps]), **kw)
    else:
        # The mars command is used because VTB does not pass the keyword interpolation correctly
        fd, target = tempfile.mkstemp(suffix='.grib', dir=tmp_dir)
        os.close(fd)
        request = {**keys, 'levtype': 'sfc', 'param': param, 'date': date.strftime('%Y%m%d'), 'time': '00',
                   'step': '/'.join(map(str, steps)), 'target': f'"{target}"'}
        text = 'retrieve,\n' + ',\n'.join(f'  {k} = {v}' for k, v in request.items()) + '\n'
        done = subprocess.run(['mars'], input=text, capture_output=True, text=True)
        if done.returncode:
            errors = [line for line in (done.stdout + done.stderr).splitlines() if 'ERROR' in line]
            raise RuntimeError(f"MARS request failed: {'; '.join(errors[:3]) or f'exit code {done.returncode}'}")
        fs = vtb.Fieldset(target)
    if fs is None or len(fs) == 0:
        raise RuntimeError(f"MARS returned no {param} for {keys}")
    return fs


def retrieve_static_fields(config):
    """{'sdfor', 'lsm', 'fc1_height', 'fc2_height'}: fieldset (heights as geopotential) or None.

    sdfor and lsm: operational IFS analysis from MARS, else the file in auxiliary_fields.
    Orography: MARS with the keys of the model, else the file of the model in auxiliary_fields,
    else the IFS analysis with a warning (models such as AIFS have no orography in MARS).
    """
    vtb, _ = _load_vtb()
    aux = config.get('auxiliary_fields') or {}
    date = config['start_date']
    ifs = dict(levtype='sfc', class_='od', stream='oper', type='an', expver='1', date=date, time=0, step=0)

    def from_mars(param, keys):
        try:
            fs = vtb.media.mars_retrieve(parameter=param, **keys)
            return fs if fs is not None and len(fs) else None
        except Exception as e:
            print(f"    {param} not retrieved from MARS ({e})")
            return None

    def from_file(path):
        return vtb.Fieldset(str(path)) if path and Path(path).exists() else None

    fields = {}
    for name in ('sdfor', 'lsm'):
        path = aux.get(f'{name}_path') or (aux.get('model1') or {}).get(f'{name}_path')
        fields[name] = from_mars(name, ifs)
        origin = 'IFS analysis in MARS'
        if fields[name] is None:
            fields[name], origin = from_file(path), path
        print(f"  {name:<11}: {origin if fields[name] is not None else 'NOT AVAILABLE'}")
    if physical_variable(config['variable']) == '2t':
        for n in (1, 2):
            q = config['read_data'][f'forecast_model{n}']['quaver']
            path = (aux.get(f'model{n}') or {}).get('orog_path') or aux.get('orog_path')
            keys = dict(levtype='sfc', step=0, date=date, time=0, class_=q['class'], expver=q['expver'],
                        stream=q.get('stream', 'oper'), type=q.get('type', 'fc'))
            if keys['type'] == 'pf':
                keys['number'] = 1
            keys.update({k: q[k] for k in ('model', 'grid', 'interpolation') if q.get(k)})
            field, origin = from_mars('z', keys), 'MARS, keys of the model'
            if field is None:
                field, origin = from_file(path), path
            if field is None:
                field, origin = from_mars('z', ifs), 'IFS analysis. WARNING: not the orography of this model'
            fields[f'fc{n}_height'] = field
            print(f"  fc{n}_height : {origin if field is not None else 'NOT AVAILABLE'}")
    check_fields(config, fields)
    return fields


# ------------------------------------------------------------------------------------------------
# Values at the stations
# ------------------------------------------------------------------------------------------------
def at_stations(fs, observations, interpolator=None):
    """List of arrays: every field of a fieldset at the stations, in the order of the observations."""
    df = fs.aligned(observations, interpolator=interpolator).to_dataframe()
    columns = sorted((c for c in df.columns if c.startswith('value_')), key=lambda c: int(c[6:]))
    return [df[c].to_numpy(dtype=float) for c in columns]


class ModelRun:
    """The retrieved fields of one model and date."""

    def __init__(self, config, key, date, steps, tmp_dir):
        self.label = config['read_data'][key]['name']
        self.variable = physical_variable(config['variable'])
        options = config['read_data'][key]['quaver']
        self.kinds, self.n_members, self.control = ['deterministic'], None, False
        if config.get('mode') == 'ensemble':
            self.n_members, self.control = member_count(config, key), has_control(config, key)
            self.kinds = ['perturbed'] + ['control'] * self.control
        self.fields = {}
        for kind in self.kinds:
            keys = mars_keys(options, kind, date, self.n_members)
            for param in PARAMETERS[self.variable]:
                try:
                    self.fields[kind, param] = retrieve(keys, param, date, steps, tmp_dir)
                except Exception as e:
                    hint = (". If this model has no control forecast set control_source: {mode: omit}"
                            if kind == 'control' else "")
                    raise RuntimeError(f"{self.label}, {kind} {param}: {e}{hint}") from e

    def parameter(self, param, step, observations, interpolator):
        """{'value': array} or {'member_<m>': array} of a parameter at a step."""
        arrays = {}
        for kind in self.kinds:
            fs = self.fields[kind, param].header_filter(step=pd.to_timedelta(f'{step}h'))
            if fs is None or len(fs) == 0:
                raise ValueError(f"{self.label}: no {kind} {param} at step {step} h")
            arrays[kind] = at_stations(fs, observations, interpolator)
        for kind in ('deterministic', 'control'):
            if len(arrays.get(kind, [0])) != 1:
                raise ValueError(f"{self.label}: {len(arrays[kind])} {kind} fields of {param} at step {step} h, "
                                 f"expected 1")
        if 'deterministic' in arrays:
            return {'value': arrays['deterministic'][0]}
        out = {f'member_{m}': a for m, a in enumerate(arrays['perturbed'], 1)}
        if self.control:
            out['member_0'] = arrays['control'][0]
        check_members(out, self.n_members, self.control, f"{self.label}, {param} at step {step} h")
        return out

    def values(self, step, observations, interpolator):
        """Values of the variable at a step, in the units of the model."""
        def get(param, h):
            return self.parameter(param, h, observations, interpolator)
        if self.variable == '10ff':
            return wind_speed(get('10u', step), get('10v', step))
        if self.variable == 'tp24' and step > ACCUMULATION:
            return accumulation(get('tp', step), get('tp', step - ACCUMULATION))
        return get(PARAMETERS[self.variable][0], step)


def retrieve_observations(config, times):
    """{valid time: VTB fieldset} of the STVL observations.

    One request per valid time: with several times in a request, VTB keeps only the stations
    common to all of them.
    """
    vtb, _ = _load_vtb()
    variable = physical_variable(config['variable'])
    sources = (config['read_data'].get('quaver_obs') or {}).get('sources', ['synop'])
    period = {'period': pd.to_timedelta('24h')} if variable == 'tp24' else {}
    out = {}
    for time in times:
        fs = vtb.media.stvl_retrieve(table='observation', parameter=OBSERVED[variable], date=[time],
                                     sources=sources, **period)
        if fs is not None and len(fs):
            out[time] = fs
        else:
            print(f"      no observations for {time:%Y-%m-%d %H} UTC")
    return out


def station_table(observations):
    """Stations and observed values as the DataFrame of point_tables.step_table."""
    df = observations.to_dataframe()

    def column(*names):
        name = next((n for n in names if n in df.columns), None)
        return df[name].to_numpy() if name else None

    lat, lon, value = column('latitude', 'lat'), column('longitude', 'lon'), column('value_0')
    if lat is None or lon is None or value is None:
        raise ValueError(f"unexpected columns in the STVL observations: {list(df.columns)}")
    ids, height = column('station_id', 'stnid'), column('elevation', 'altitude', 'height')
    if ids is None:
        ids = [f'{a:.3f}_{b:.3f}' for a, b in zip(lat, lon)]
    if height is None:
        height = np.full(len(df), np.nan)
    return pd.DataFrame({'station_id': ids, 'lat': lat, 'lon': lon, 'obs_height': height, 'obs_value': value})


def extract_date(config, date, steps, fields, box, interpolator):
    """{forecast day: DataFrame} of one forecast date."""
    observations = retrieve_observations(config, [date + pd.Timedelta(hours=h) for h in steps])
    steps = [h for h in steps if date + pd.Timedelta(hours=h) in observations]
    if not steps:
        return {}
    needed = set(steps)
    if config['variable'] == 'tp24':
        needed |= {h - ACCUMULATION for h in steps if h > ACCUMULATION}
    tables = []
    with tempfile.TemporaryDirectory(prefix='s4e_mars_') as tmp_dir:
        runs = [ModelRun(config, f'forecast_model{n}', date, sorted(needed), tmp_dir) for n in (1, 2)]
        for step in steps:
            valid = date + pd.Timedelta(hours=step)
            obs = observations[valid]
            stations = station_table(obs)
            if stations.empty:
                continue
            static = {k: None if f is None else at_stations(f, obs)[0] for k, f in fields.items()}
            for k in ('fc1_height', 'fc2_height'):
                if static.get(k) is not None:
                    static[k] = static[k] / G                # geopotential to m
            values = [run.values(step, obs, interpolator) for run in runs]
            tables.append((step, step_table(config, date, step, valid, stations, *values, static, box)))
        del runs
    return by_day(tables)


# ------------------------------------------------------------------------------------------------
# Step 3
# ------------------------------------------------------------------------------------------------
def run_step3(config, paths=None, preprocess_settings=None, dates=None, merge=True):
    """Extract the points of a configuration, deterministic or ensemble.

    `dates` and `merge` are used by scripts/prefetch_ensemble_dates.py to fill the cache only.
    """
    _load_vtb()                 # a clear error now if vtb or metview are not available
    ensemble = config.get('mode') == 'ensemble'
    variable = config['variable']
    if physical_variable(variable) not in PARAMETERS:
        raise ValueError(f"quaver_extract does not support variable '{variable}'")
    names = [config['read_data'][f'forecast_model{n}']['name'] for n in (1, 2)]
    steps = sorted({int(s) for s in compute_steps(config)[0] if s > 0})
    if variable == 'tp24':
        steps = [s for s in steps if s >= ACCUMULATION]
    ep = config['extract_points']
    box = areas.bounding_box(ep.get('area'))
    interpolator = make_interpolator(ep.get('interpolation_method'))

    print("\n" + "="*80)
    print(f"STEP 3: EXTRACT {'ENSEMBLE ' if ensemble else ''}POINT DATA (quaver_extract)")
    print("="*80)
    print(f"  Variable   : {variable}")
    for n, name in enumerate(names, 1):
        key = f'forecast_model{n}'
        members = (f", {member_count(config, key)} members{' + control' if has_control(config, key) else ''}"
                   if ensemble else '')
        q = config['read_data'][key]['quaver']
        print(f"  Model {n}    : {name} (class {q['class']}, expver {q['expver']}{members})")
    print(f"  Dates      : {config['start_date']} to {config['end_date']}")
    print(f"  Steps      : {steps}")
    print(f"  Area       : {'all stations' if box is None else box}")
    print(f"  Method     : {ep.get('interpolation_method', 'nearest')}")
    print(f"  Output     : {ep['output_path']}")
    fields = retrieve_static_fields(config)

    base = f"{variable}_{names[0]}_vs_{names[1]}{'_ens' if ensemble else ''}"
    extract_dates(config, base, lambda date: extract_date(config, date, steps, fields, box, interpolator),
                  dates=dates, merge=merge)
    print("\n✓ Step 3 complete")


run_step3_ensemble = run_step3
