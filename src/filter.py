"""
STEP 4: FILTER DATA
===================
Filter extracted point data by:
  - Period, forecast days and lead times
  - Area
  - Season (DJF, MAM, JJA, SON or groups of months)
  - Terrain (flat/hilly/complex, from the sub-grid standard deviation of orography)
  - Coastal stations (land-sea mask)
  - Quality control (physical limits)

The filter functions are used by both the deterministic path (run_step4) and the ensemble path
(run.py). A filter that cannot be applied is an error, so that a result is never labelled with
a season, area or terrain class that was not selected.
"""

import gc
import pandas as pd
import numpy as np
import re
from pathlib import Path
import areas
import season_utils
from utils import forecast_day_of_step, lead_time_days
from utils import physical_variable as _physical_variable

DEFAULT_OROGRAPHY_RANGES = {'flat': [0, 40], 'hilly': [40, 120], 'complex': [120, 3000]}
# Other names of the terrain classes, used in older configurations
TERRAIN_NAMES = {'low': 'flat', 'mid': 'hilly', 'high': 'complex', 'flat': 'low', 'hilly': 'mid', 'complex': 'high'}


def area_filter_needed(config):
    """filter.area to apply when scoring, or None.

    Applied when the extraction was not limited to an area, or when filter.area is inside
    extract_points.area (e.g. Europe scored on an extraction of the NH extratropics).
    """
    area = ((config or {}).get('filter') or {}).get('area')
    extracted = ((config or {}).get('extract_points') or {}).get('area')
    if not area or area == extracted:
        return None
    if extracted and not areas.contains(extracted, area):
        if not isinstance(area, dict) and areas.contains(area, extracted):
            print(f"  NOTE: filter.area {area} contains the whole extraction area {extracted}: nothing to remove")
            return None
        raise ValueError(f"filter.area {area} is not inside extract_points.area {extracted}")
    areas.include_exclude(area)      # raises if not valid
    return area


def _in_box(data, b):
    n, w, s_, e = b
    return (data['lat'] >= s_) & (data['lat'] <= n) & (data['lon'] >= w) & (data['lon'] <= e)


def apply_area_filter(data, area):
    """Rows whose station is inside the area (see areas.py)."""
    include, exclude = areas.include_exclude(area)
    if len(data) and data['lon'].max() > 180:
        data = data.assign(lon=(data['lon'] + 180) % 360 - 180)
    keep = _in_box(data, include[0])
    for b in include[1:]:
        keep |= _in_box(data, b)
    for b in exclude:
        keep &= ~_in_box(data, b)
    print(f"    Area filter ({area}): {int(keep.sum()):,} rows (removed {int((~keep).sum()):,})")
    return data[keep]


def filter_period(data, start_date, end_date):
    """Rows with initial dates from start_date to end_date (YYYY-MM-DD, both included)."""
    first, last = (str(d).replace('-', '')[:8] for d in (start_date, end_date))
    dates = data['date'].astype(str)
    return data[(dates >= first) & (dates <= last)]


def report_missing_dates(data, start_date, end_date):
    """Print the initial dates of the period without data (they are not in the scores)."""
    first, last = (pd.Timestamp(str(d)[:10]) for d in (start_date, end_date))
    expected = pd.date_range(first, last, freq='D').strftime('%Y%m%d')
    present = set(data['date'].astype(str).str[:8].unique()) & set(expected)
    if not present:
        raise RuntimeError(f"The extracted data have no initial dates from {start_date} to {end_date}. If the "
                           f"extraction was made for another period, set skip_extraction_if_exists: false or "
                           f"use another extract_points.output_path.")
    missing = [d for d in expected if d not in present]
    if missing:
        shown = ', '.join(missing[:10]) + (', ...' if len(missing) > 10 else '')
        print(f"    WARNING: {len(missing)} of the {len(expected)} initial dates have no data: {shown}")


def filter_season(data, season):
    """Rows whose initial date is in the season (see season_utils.resolve_season)."""
    label, months = season_utils.resolve_season(season)
    if months is None:
        return data
    keep = data['date'].astype(str).str[4:6].astype(int).isin(months)
    print(f"    Season filter ({label}, months {months}): {int(keep.sum()):,} rows (removed {int((~keep).sum()):,})")
    return data[keep]


def orography_range(orography_type, cfg):
    """[min, max) of sdfor (m) of a terrain class of filter.orography_ranges, or None for all."""
    if orography_type in (None, 'all'):
        return None
    ranges = cfg.get('orography_ranges') or DEFAULT_OROGRAPHY_RANGES
    if orography_type not in ranges and TERRAIN_NAMES.get(orography_type) in ranges:
        orography_type = TERRAIN_NAMES[orography_type]
    if orography_type not in ranges:
        raise ValueError(f"filter.orography_type '{orography_type}' is not in orography_ranges ({', '.join(ranges)})")
    return ranges[orography_type]


def filter_orography(data, orography_type, cfg):
    """Rows of one terrain class."""
    limits = orography_range(orography_type, cfg)
    if limits is None:
        return data
    if 'sdfor' not in data.columns or data['sdfor'].isna().all():
        raise ValueError("filter.orography_type needs the sdfor field, which is not in the extracted data")
    keep = (data['sdfor'] >= limits[0]) & (data['sdfor'] < limits[1])
    print(f"    Terrain filter ({orography_type}, sdfor {limits[0]}-{limits[1]} m): {int(keep.sum()):,} rows "
          f"(removed {int((~keep).sum()):,})")
    return data[keep]


def filter_coastal(data, cfg):
    """Remove coastal stations: land-sea mask <= coastal_lsm_threshold (default 0.9)."""
    if not cfg.get('remove_coastal_stations', True):
        return data
    if 'lsm' not in data.columns or data['lsm'].isna().all():
        raise ValueError("filter.remove_coastal_stations needs the land-sea mask, which is not in the extracted "
                         "data. Set it to false to verify all stations.")
    limit = cfg.get('coastal_lsm_threshold', 0.9)
    keep = data['lsm'] > limit
    print(f"    Coastal filter (lsm > {limit}): {int(keep.sum()):,} rows (removed {int((~keep).sum()):,})")
    return data[keep]


def valid_limits(variable, cfg):
    """(min, max) accepted by the quality control, in the unit of the scores; None for no limit."""
    physical = _physical_variable(variable)
    if physical == '2t':
        return cfg.get('min_valid_temperature', -60.0), cfg.get('max_valid_temperature', 60.0)
    if physical == '10ff':
        # Observed 6-hourly winds above 70 m/s are nearly always errors (in a year over Europe 532
        # values, while no forecast exceeded 32 m/s); they dominate the squared errors of the tail.
        return cfg.get('min_valid_wind_speed', 0.0), cfg.get('max_valid_wind_speed', 70.0)
    if physical in ('tp24', 'tp'):
        return 0.0, cfg.get('max_valid_precipitation')
    return None, None


def quality_control(data, variable, cfg):
    """Remove rows with values outside physical limits (missing-value flags, sensor errors).

    No statistical outlier test is made: mean + N standard deviations removes the real extremes of
    skewed variables. Observations are always checked; forecasts too for temperature and wind (for
    precipitation the forecasts are not limited, small negative values come from the differences
    of accumulated fields). A row is removed for both models.
    """
    low, high = valid_limits(variable, cfg)
    if low is None and high is None:
        return data
    columns = ['obs_value']
    if _physical_variable(variable) in ('2t', '10ff'):
        columns += [c for c in data.columns if c in ('fc1_value', 'fc2_value')
                    or c.startswith(('fc1_member_', 'fc2_member_'))]
    bad = pd.Series(False, index=data.index)
    for c in columns:
        if low is not None:
            bad |= data[c] < low
        if high is not None:
            bad |= data[c] > high
    if bad.any():
        print(f"    Quality control ({variable} from {low} to {high}): {int((~bad).sum()):,} rows "
              f"(removed {int(bad.sum()):,})")
    return data[~bad]


def select_rows(data, config, season=None, orography_type=None):
    """The rows of the extracted data that a configuration verifies.

    Period, area, coast and quality control of the configuration, and one season and terrain class
    (None for all). Used by the pipeline and by the diagnostics, so that they have the same sample.
    """
    cfg = config.get('filter') or {}
    data = filter_period(data, config['start_date'], config['end_date'])
    area = area_filter_needed(config)
    if area:
        data = apply_area_filter(data, area)
    if season:
        data = filter_season(data, season)
    data = filter_orography(data, orography_type, cfg)
    data = filter_coastal(data, cfg)
    return quality_control(data, config['variable'], cfg)


def load_extracted_data(variable, point_data_path, start_date, end_date, steps, fc1_name, fc2_name, save_format='pandas', config=None):
    """Load extracted point data - loads by forecast day for memory efficiency"""
    print("  Loading extracted point data for both forecast models...")
    
    point_data_path = Path(point_data_path)
    
    if save_format == 'pandas':
        # Check if we have forecast-day organized files (new memory-efficient format)
        day_pattern = f"{variable}_{fc1_name}_vs_{fc2_name}_day*.parquet"
        day_files = sorted(point_data_path.glob(day_pattern))
        
        if day_files:
            # Load day-by-day for memory efficiency, using iterative concat.
            # Key: apply orog, coastal, and dtype optimisations PER FILE so we
            # never hold more than (accumulated_so_far + one new file) in memory,
            # and each load is already filtered to the target subset.
            print(f"    Found {len(day_files)} forecast day files (memory-efficient mode)")

            # Determine filters to apply during loading
            cfg_f = config.get('filter', {}) if config else {}
            orog_type_load = cfg_f.get('orography_type', None)
            # orography_type may be a list when processing all types in sequence;
            # at load time we only apply filter when a single type is specified.
            if isinstance(orog_type_load, list):
                orog_type_load = None  # handled by caller iterating orog types
            orog_limits = orography_range(orog_type_load, cfg_f)
            wanted_days = (config or {}).get('forecast_days')
            wanted_lead_days = lead_time_days(cfg_f.get('lead_times'))

            df = None
            n_loaded = 0
            for day_file in day_files:
                match = re.search(r'_day(\d+)\.parquet$', day_file.name)
                if not match:
                    continue
                forecast_day = int(match.group(1))
                if (wanted_days and forecast_day not in wanted_days) or \
                        (wanted_lead_days and forecast_day not in wanted_lead_days):
                    continue
                df_day = pd.read_parquet(day_file)
                df_day['forecast_day'] = forecast_day

                if start_date and end_date:
                    df_day = filter_period(df_day, start_date, end_date)

                if steps:
                    df_day = df_day[df_day['step'].isin(steps)]

                # ---- EARLY FILTERS (reduces rows before concat) ----
                # Terrain class (key memory saving: about 1/3 of the rows per class)
                if orog_limits and 'sdfor' in df_day.columns:
                    df_day = df_day[(df_day['sdfor'] >= orog_limits[0]) & (df_day['sdfor'] < orog_limits[1])]

                # Coastal stations (same rule as filter_coastal)
                if cfg_f.get('remove_coastal_stations', True) and 'lsm' in df_day.columns:
                    df_day = df_day[df_day['lsm'] > cfg_f.get('coastal_lsm_threshold', 0.9)]

                # ---- DTYPE OPTIMISATION (halves numeric memory) ----
                float_cols = ['lat', 'lon', 'obs_height', 'fc1_height', 'fc2_height',
                              'sdfor', 'lsm', 'obs_value', 'fc1_value', 'fc2_value',
                              'fc1_value_uncorrected', 'fc2_value_uncorrected']
                for col in float_cols:
                    if col in df_day.columns and df_day[col].dtype == np.float64:
                        df_day[col] = df_day[col].astype(np.float32)
                if 'step' in df_day.columns:
                    df_day['step'] = df_day['step'].astype(np.int32)
                # Drop valid_time — date column is used for season filtering
                if 'valid_time' in df_day.columns:
                    df_day = df_day.drop(columns=['valid_time'])
                # ---- END OPTIMISATION ----

                if len(df_day) > 0:
                    print(f"      Loaded {day_file.name}: {len(df_day):,} rows")
                    if df is None:
                        df = df_day
                    else:
                        df = pd.concat([df, df_day], ignore_index=True)
                    n_loaded += 1

                del df_day
                gc.collect()

            if df is None:
                raise RuntimeError("No data matched the filter criteria")
            
        else:
            # Fallback: Load from single combined file (old format)
            filename_base = f"{variable}_{fc1_name}_vs_{fc2_name}"
            parquet_file = point_data_path / f"{filename_base}.parquet"
            pickle_file = point_data_path / f"{filename_base}.pkl"
            csv_file = point_data_path / f"{filename_base}.csv"
            
            if parquet_file.exists():
                print(f"    Reading from: {parquet_file.name}")
                df = pd.read_parquet(parquet_file)
            elif pickle_file.exists():
                print(f"    Reading from: {pickle_file.name}")
                df = pd.read_pickle(pickle_file)
            elif csv_file.exists():
                print(f"    Reading from: {csv_file.name}")
                df = pd.read_csv(csv_file)
            else:
                raise FileNotFoundError(f"No pandas data file found. Expected forecast day files or {parquet_file}, {pickle_file}, or {csv_file}")
            
            # Filter by date and step if needed
            if start_date and end_date:
                df = filter_period(df, start_date, end_date)
            
            if steps:
                df = df[df['step'].isin(steps)]
        
        print(f"  Loaded {len(df):,} valid forecast-observation pairs")
        return df
    
    raise ValueError(f"extract_points.save_format '{save_format}' is not supported: use 'pandas' (parquet files)")


def apply_lapse_rate_correction(data, lapse_rate=-0.0065,
                                max_correction=50.0, max_height_diff=10000.0):
    """Apply lapse-rate correction to temperature data for BOTH models.
    
    Formula: T_corrected = T_model + lapse_rate * (obs_height - model_height)
    With lapse_rate = -0.0065 K/m: if station is higher → forecast cools down.

    Rows whose correction magnitude exceeds ``max_correction`` (°C) or whose
    height difference exceeds ``max_height_diff`` (m) are dropped, mirroring the
    extraction-time quality cap in extract_points.py so every method agrees.
    """
    # Remove rows with missing/invalid station elevations
    if 'obs_height' in data.columns:
        valid_h = (data['obs_height'] > -500) & (data['obs_height'] < 9000)
        n_invalid = (~valid_h).sum()
        if n_invalid > 0:
            data = data[valid_h].copy()
            print(f"  Removed {n_invalid} rows with missing/invalid station elevations")

    # Each model has its own height field
    height_diff_fc1 = data['obs_height'] - data['fc1_height']
    height_diff_fc2 = data['obs_height'] - data['fc2_height']

    # Quality cap: drop stations with unrealistic corrections / height diffs
    # (matches extract_points.py so deterministic method3 agrees with method1/2).
    cap_mask = (
        ((lapse_rate * height_diff_fc1).abs() <= max_correction) &
        ((lapse_rate * height_diff_fc2).abs() <= max_correction) &
        (height_diff_fc1.abs() <= max_height_diff) &
        (height_diff_fc2.abs() <= max_height_diff)
    )
    n_capped = int((~cap_mask).sum())
    if n_capped > 0:
        data = data[cap_mask].copy()
        height_diff_fc1 = data['obs_height'] - data['fc1_height']
        height_diff_fc2 = data['obs_height'] - data['fc2_height']
        print(f"  Removed {n_capped} rows with extreme lapse corrections "
              f"(>{max_correction}°C) or height differences (>{max_height_diff}m)")

    data['fc1_value_uncorrected'] = data['fc1_value'].copy()
    data['fc2_value_uncorrected'] = data['fc2_value'].copy()
    data['fc1_value'] = data['fc1_value'] + lapse_rate * height_diff_fc1
    data['fc2_value'] = data['fc2_value'] + lapse_rate * height_diff_fc2

    # Correct ensemble members if present
    fc1_member_cols = sorted([c for c in data.columns if c.startswith('fc1_member_')],
                              key=lambda c: int(c.split('_')[-1]))
    fc2_member_cols = sorted([c for c in data.columns if c.startswith('fc2_member_')],
                              key=lambda c: int(c.split('_')[-1]))
    for col in fc1_member_cols:
        data[col] = data[col] + lapse_rate * height_diff_fc1
    for col in fc2_member_cols:
        data[col] = data[col] + lapse_rate * height_diff_fc2

    return data


def run_step4(config, extraction_info, preprocess_settings, model_names):
    """
    Execute Step 4: Filter Data
    Returns filtered DataFrame with both models
    """
    print("\n" + "="*80)
    print("STEP 4: FILTER DATA")
    print("="*80)
    
    # Extract info from step 3
    point_data_path = extraction_info['output_path']
    save_format = extraction_info.get('save_format', 'pandas')
    
    # Load data for BOTH models
    data = load_extracted_data(
        variable=config['variable'],
        point_data_path=point_data_path,
        start_date=config['start_date'],
        end_date=config['end_date'],
        steps=config.get('steps') if config.get('forecast_days') is None else None,
        fc1_name=model_names['fc1_name'],
        fc2_name=model_names['fc2_name'],
        save_format=save_format,
        config=config
    )
    
    # Check if lapse-rate correction was already applied during extraction
    has_uncorrected_columns = 'fc1_value_uncorrected' in data.columns

    # Apply lapse-rate correction for 2t, if enabled in config
    apply_lapse = preprocess_settings.get('lapse_rate_correction', True)
    if _physical_variable(config['variable']) == '2t' and apply_lapse:
        if has_uncorrected_columns:
            print(f"  ⚠️  Note: Lapse-rate correction already applied during extraction (Step 3)")
            print(f"     Skipping to avoid double-correction. Heights stored: fc1_height, fc2_height.")
        elif 'fc1_height' in data.columns and 'obs_height' in data.columns:
            lapse_rate = preprocess_settings.get('lapse_rate', -0.0065)
            data = apply_lapse_rate_correction(data, lapse_rate)
            print(f"  Applied lapse-rate correction ({lapse_rate} K/m) to both models")
        else:
            raise ValueError("preprocess.lapse_rate_correction needs the station and model heights, which are "
                             "not in the extracted data. Set it to false to verify without the correction.")
    elif _physical_variable(config['variable']) == '2t' and has_uncorrected_columns:
        print("  Lapse-rate correction disabled: using the uncorrected values stored by the extraction")
        data = data.assign(fc1_value=data['fc1_value_uncorrected'], fc2_value=data['fc2_value_uncorrected'])
    elif _physical_variable(config['variable']) == '2t':
        print("  Lapse-rate correction disabled in config (lapse_rate_correction: false)")
    
    report_missing_dates(data, config['start_date'], config['end_date'])
    print(f"\n  Initial dataset: {len(data)} rows")
    print(f"    Unique stations: {data['station_id'].nunique()}")
    print(f"    Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"    Steps: {sorted(data['step'].unique())}")
    
    cfg = config['filter']
    
    days = lead_time_days(cfg.get('lead_times'))
    if days:                                # whole forecast days, as in ensemble mode
        before = len(data)
        data = data[forecast_day_of_step(data['step']).isin(days)]
        print(f"    Lead times {cfg['lead_times']} (forecast days {days}): {len(data):,} rows (from {before:,})")

    data = select_rows(data, config, cfg.get('season'), cfg.get('orography_type'))
    if len(data) == 0:
        raise RuntimeError("No data left after the filters of step 4")

    print(f"\nFinal dataset: {len(data)} rows")
    print("\n✓ Step 4 complete")
    
    return data
