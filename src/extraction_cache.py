"""
Extraction date by date, with a cache that allows a stopped run to continue.

Used by all the extraction backends that work one forecast date at a time (extract_points,
quaver_extract, cams_extract) and by scripts/prefetch_ensemble_dates.py.

    <output_path>/_tmp/settings.json          what the cached dates were extracted with
    <output_path>/_tmp/<date>_day<N>.parquet  data of one forecast date and forecast day
    <output_path>/_tmp/<date>.done            the date is complete (number of rows per day)
    <output_path>/<variable>_<model1>_vs_<model2>[_ens]_day<N>.parquet   final files

Rules
  - A date is used only when its .done file exists; it is written after all the data of the date.
  - Files are written under a temporary name and then renamed, so a stopped or a parallel run
    never leaves a half-written file with the final name.
  - A cache made with other settings (models, steps, members, area, ...) is an error.
  - Only the dates of the configuration are put in the final files.
  - A date that cannot be extracted is an error, reported at the end with its reason; the other
    dates stay in the cache. extract_points.allow_missing_dates accepts missing dates: true for
    any date, or a list of dates.
  - With extract_points.defer_merge the run stops before writing the final files, so that several
    runs with different dates can fill the same cache.
The settings and the dates are also stored in the final files (see file_settings).
"""

import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import areas
from utils import compute_steps

METADATA_KEY = b'scorecards4extremes'
# With this number of failures and no extracted date, the problem is in the settings, not in a date
MAX_FIRST_FAILURES = 3


# ------------------------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------------------------
def extraction_settings(config):
    """The options of a configuration that change the extracted values (not the dates)."""
    read = config['read_data']
    ep = config.get('extract_points', {})
    ignored = ('force', 'base_path')

    def source(block):
        kept = {k: v for k, v in block.items() if k not in ('local_grib', 'mars', 'quaver', 'cams_netcdf',
                                                            'local_gpt', 'stvl', 'quaver_obs', 'harp_sqlite')}
        return kept

    def model(key):
        block = read[key]
        used = block.get(block.get('source')) or {}
        return {**source(block), 'options': {k: v for k, v in used.items() if k not in ignored}}

    obs_source = read.get('observation_source')
    obs_block = read.get('quaver_obs' if obs_source == 'quaver' else obs_source) or {}
    settings = {
        'variable': config['variable'],
        'mode': config.get('mode', 'deterministic'),
        'steps': sorted({int(s) for s in compute_steps(config)[0]}),
        'model1': model('forecast_model1'),
        'model2': model('forecast_model2'),
        'observations': {'source': obs_source, **{k: v for k, v in obs_block.items() if k not in ignored}},
        'area': areas.bounding_box(ep.get('area')),
        'interpolation_method': ep.get('interpolation_method', 'nearest'),
        'preprocess': config.get('preprocess') or {},
    }
    if settings['mode'] == 'ensemble':
        ens = config.get('ensemble') or {}
        settings['members'] = {'n_members': ens.get('n_members', 50),
                               'include_control': ens.get('include_control', True)}
    return json.loads(json.dumps(settings, default=str))


def differences(stored, wanted, prefix=''):
    """List of 'name: stored value -> wanted value' of two settings dictionaries."""
    out = []
    for key in sorted(set(stored) | set(wanted)):
        a, b = stored.get(key), wanted.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += differences(a, b, f'{prefix}{key}.')
        elif a != b:
            out.append(f'{prefix}{key}: {a} -> {b}')
    return out


def file_settings(path):
    """{'settings': ..., 'dates': [...], 'missing_dates': [...]} stored in an extracted file, or None."""
    text = (pq.read_schema(path).metadata or {}).get(METADATA_KEY)
    return json.loads(text) if text else None


def check_existing_file(config, path):
    """Raise when an extracted file was made with settings that do not serve this configuration.

    A file with more steps or a larger area is accepted: the filters select from it. Files made
    before the settings were stored cannot be checked.
    """
    stored = file_settings(path)
    if stored is None:
        return
    stored, wanted = stored['settings'], extraction_settings(config)
    day = int(Path(path).stem.rsplit('_day', 1)[1])
    steps_of_day = [s for s in wanted['steps'] if (s - 1) // 24 + 1 == day]
    if set(steps_of_day) <= set(stored['steps']):
        stored['steps'] = wanted['steps']
    if stored['area'] is None or (wanted['area'] is not None and areas.contains(stored['area'], wanted['area'])):
        stored['area'] = wanted['area']
    diff = differences(stored, wanted)
    if diff:
        raise ValueError(f"{path} was extracted with other settings than this configuration "
                         f"(file -> configuration):\n    " + "\n    ".join(diff) +
                         "\n  Use another extract_points.output_path, or skip_extraction_if_exists: false to "
                         "extract the data again.")


# ------------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------------
def replace_file(path, write):
    """Write a file under a temporary name of this process, then give it its name."""
    tmp = path.with_name(f'.{path.name}.{os.uname().nodename}.{os.getpid()}')
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_parquet(df, path):
    """Save extracted data: 32-bit floats, station_id as text."""
    df = df.astype({c: np.float32 for c in df.select_dtypes('float64').columns})
    if 'station_id' in df.columns:
        df['station_id'] = df['station_id'].astype(str)
    replace_file(Path(path), lambda tmp: df.to_parquet(tmp, index=False, compression='snappy'))


def merge_files(parts, final_file, metadata):
    """Join parquet files one at a time; returns the number of rows.

    A column that is absent in some of the parts is empty (missing) for their rows.
    """
    def schema_of(p):
        return pq.read_schema(p).remove_metadata()

    schema = pa.unify_schemas([schema_of(p) for p in parts], promote_options='permissive')
    if metadata:
        schema = schema.with_metadata({METADATA_KEY: json.dumps(metadata).encode()})
    rows = 0

    def write(tmp):
        nonlocal rows
        with pq.ParquetWriter(tmp, schema, compression='snappy') as writer:
            for p in parts:
                table = pq.read_table(p, partitioning=None)
                columns = [table[f.name].cast(f.type) if f.name in table.column_names
                           else pa.nulls(len(table), f.type) for f in schema]
                writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                rows += len(table)

    replace_file(Path(final_file), write)
    return rows


class ExtractionCache:
    """The per-date files of one extraction."""

    def __init__(self, output_path, settings):
        self.dir = Path(output_path) / '_tmp'
        self.dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        file = self.dir / 'settings.json'
        if not file.exists():
            replace_file(file, lambda tmp: tmp.write_text(json.dumps(settings, indent=1)))
        diff = differences(json.loads(file.read_text()), settings)
        if diff:
            raise ValueError(f"{self.dir} holds dates extracted with other settings (cache -> configuration):\n    "
                             + "\n    ".join(diff) +
                             "\n  Continue with the original settings, use another extract_points.output_path, "
                             "or remove this folder to start again.")

    def rows(self, date):
        """{forecast day: number of rows} of a finished date, or None."""
        file = self.dir / f'{date}.done'
        return {int(d): n for d, n in json.loads(file.read_text()).items()} if file.exists() else None

    def save(self, date, tables):
        """Store {forecast day: DataFrame} of a date and mark it as finished."""
        rows = {}
        for day, df in tables.items():
            if len(df):
                write_parquet(df, self.part(date, day))
                rows[int(day)] = len(df)
        replace_file(self.dir / f'{date}.done', lambda tmp: tmp.write_text(json.dumps(rows)))

    def part(self, date, day):
        return self.dir / f'{date}_day{day}.parquet'


# ------------------------------------------------------------------------------------------------
# Extraction of all the dates
# ------------------------------------------------------------------------------------------------
def extract_dates(config, filename_base, extract, dates=None, merge=True):
    """Extract every forecast date and write one file per forecast day.

    extract(date) gets a pandas Timestamp and returns {forecast day: DataFrame}; it raises when a
    forecast is missing or incomplete, and returns no rows when there are no observations.
    `dates` limits the extraction to part of the period (without final files, see `merge`).
    Returns the list of final files.
    """
    ep = config['extract_points']
    output_path = Path(ep['output_path'])
    output_path.mkdir(parents=True, exist_ok=True)
    settings = extraction_settings(config)
    cache = ExtractionCache(output_path, settings)
    days = sorted({(s - 1) // 24 + 1 for s in settings['steps'] if s > 0})
    if dates is None:
        dates = pd.date_range(config['start_date'], config['end_date'], freq='D')
    names = [d.strftime('%Y%m%d') for d in dates]

    allowed = ep.get('allow_missing_dates', False)
    if not isinstance(allowed, bool):
        allowed = {pd.Timestamp(str(d)).strftime('%Y%m%d') for d in allowed}

    def may_miss(name):
        return allowed if isinstance(allowed, bool) else name in allowed

    old = [n for n in names if cache.rows(n) is None and any(cache.dir.glob(f'{n}_day*.parquet'))]
    if old:
        print(f"  {len(old)} dates in {cache.dir} are not marked as complete (stopped run or older version): "
              f"they are extracted again")

    failed, extracted = {}, 0
    for i, (date, name) in enumerate(zip(dates, names), 1):
        label = f"    [{name}] ({i}/{len(names)})"
        if cache.rows(name) is not None:
            print(f"{label} already extracted")
            extracted += 1
            continue
        print(f"{label} extracting...", flush=True)
        try:
            tables = extract(date)
        except Exception as e:
            failed[name] = f'{type(e).__name__}: {e}'
            print(f"      FAILED: {failed[name]}", flush=True)
            unexpected = [n for n in failed if not may_miss(n)]
            if not extracted and len(unexpected) >= MAX_FIRST_FAILURES:
                raise RuntimeError(f"The first {len(unexpected)} dates failed, the extraction stops. Last reason: "
                                   f"{failed[name]}") from e
            continue
        cache.save(name, tables)
        extracted += 1
        print(f"      {sum(len(t) for t in tables.values()):,} rows", flush=True)
        del tables
        gc.collect()

    unexpected = {n: r for n, r in failed.items() if not may_miss(n)}
    if unexpected:
        reasons = "\n    ".join(f'{n}: {r}' for n, r in list(unexpected.items())[:10])
        raise RuntimeError(
            f"{len(unexpected)} of {len(names)} dates could not be extracted:\n    {reasons}"
            + ("\n    ..." if len(unexpected) > 10 else "") +
            f"\n  The other dates are kept in {cache.dir}: run again to try only the missing ones. If these "
            f"forecasts do not exist, list the dates in extract_points.allow_missing_dates.")
    if failed:
        print(f"  Missing dates accepted by allow_missing_dates: {', '.join(failed)}")
    empty = [n for n in names if cache.rows(n) == {}]
    if empty:
        print(f"  WARNING: no observations for {len(empty)} dates: {', '.join(empty[:10])}"
              f"{' ...' if len(empty) > 10 else ''}")

    if not merge or ep.get('defer_merge', False):
        print(f"\n  The dates are in {cache.dir}; the final files are written by a run without defer_merge")
        return []

    metadata = {'settings': settings, 'dates': [n for n in names if cache.rows(n)],
                'missing_dates': sorted(failed) + empty}
    files = []
    for day in days:
        parts = [cache.part(n, day) for n in names if day in (cache.rows(n) or {})]
        if parts:
            files.append(output_path / f'{filename_base}_day{day}.parquet')
            print(f"  {files[-1].name}: {merge_files(parts, files[-1], metadata):,} rows")
    if not files:
        raise RuntimeError(f"No data was extracted for {names[0]}..{names[-1]}: there are no observations in the "
                           f"area for these dates and steps")
    shutil.rmtree(cache.dir, ignore_errors=True)
    return files
