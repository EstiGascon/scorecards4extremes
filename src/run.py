#!/usr/bin/env python3
"""
Scorecards4Extremes - Main Workflow Runner
===========================================

USAGE:
  python run.py <config_file.yaml>

WORKFLOW STEPS:
  Step 1: Read data (check or retrieve the forecasts and observations)
  Step 2: Pre-processing settings (lapse-rate correction, precipitation accumulation)
  Step 3: Extract the forecasts at the observation stations
  Step 4: Filter (period, area, season, terrain, coast, quality control) and make daily values
  Step 5: Threshold of the extreme events
  Step 6: Verification scores
  Step 7: Bootstrap significance (inside step 6)
  Step 8: Save the results (CSV files)
  Step 9: Plot the scorecards

Deterministic and ensemble configurations (mode: ensemble) use the same steps. The ensemble data
are read one forecast day at a time to limit the memory.

The exit status is 1 when any region fails or gives no results.
"""

import copy
import gc
import importlib
import os
import sys
import traceback
from pathlib import Path

# Temporary folder for Metview and MARS, before they are imported
if 'TMPDIR' not in os.environ:
    _user = os.environ.get('USER', os.environ.get('USERNAME', 'user'))
    _tmpdir = f'/ec/res4/scratch/{_user}/tmp' if os.path.exists('/ec/res4/scratch') else f'/tmp/{_user}'
    os.makedirs(_tmpdir, exist_ok=True)
    os.environ['TMPDIR'] = _tmpdir
    print(f"TMPDIR set to: {_tmpdir}")
os.environ.setdefault('METVIEW_PYTHON_START_TIMEOUT', '30')

import pandas as pd
import yaml

import areas
import daily_aggregation
import det_scores
import ens_scores
import extraction_cache
import filter
import plot
import preprocess
import read_data
import save
import season_utils
import threshold as threshold_module
from utils import compute_steps, forecast_day_of_step, lead_time_days

# Extraction modules. They are imported only when they are needed: some require Metview or VTB.
EXTRACTION_MODULES = {
    'local': 'extract_points',
    'quaver_extract': 'quaver_extract',
    'cams_extract': 'cams_extract',
    'harp_extract': 'harp_extract',
}
SURFACE_VARIABLES = ('2t', 'mx2t', 'mn2t', '10ff', 'mx10ff', 'tp24', 'tp')
REQUIRED_SECTIONS = ('variable', 'start_date', 'end_date', 'read_data', 'extract_points', 'threshold', 'save')


# ------------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------------
def load_config(config_file):
    """Load and check a YAML configuration."""
    try:
        with open(config_file) as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        sys.exit(f"ERROR: configuration file not found: {config_file}")
    except yaml.YAMLError as e:
        sys.exit(f"ERROR: {config_file} is not a valid YAML file: {e}")
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {config_file} is not a configuration (see config_example.yaml)")
    missing = [k for k in REQUIRED_SECTIONS if config.get(k) is None]
    if missing:
        sys.exit(f"ERROR: {config_file} has no {', '.join(missing)} (see config_example.yaml)")
    for section in ('preprocess', 'filter', 'scores'):
        config[section] = config.get(section) or {}
    for key in ('start_date', 'end_date'):      # unquoted YAML dates are not strings
        config[key] = str(config[key])
    if not config.get('forecast_days') and not config.get('steps'):
        sys.exit(f"ERROR: {config_file} needs forecast_days or steps")
    if config.get('mode', 'deterministic') not in ('deterministic', 'ensemble'):
        sys.exit(f"ERROR: mode '{config['mode']}' is not valid: use deterministic or ensemble")
    for key in ('forecast_model1', 'forecast_model2'):
        model = config['read_data'].get(key) or {}
        for source in ('local_grib', 'mars', 'quaver'):
            time = (model.get(source) or {}).get('time')
            if model.get('source') == source and time is not None and int(str(time).split(':')[0]) != 0:
                sys.exit(f"ERROR: read_data.{key}.{source}.time is {time}: only forecasts from 00 UTC are supported")
    return config


def print_config_summary(config):
    """Print configuration summary"""
    print("\nConfiguration summary:")
    print(f"  Variable: {config['variable']} ({config.get('mode', 'deterministic')})")
    print(f"  Dates: {config['start_date']} to {config['end_date']}")
    print(f"  Steps (h): {compute_steps(config)[0]}")
    print(f"  Model 1 (reference): {config['read_data']['forecast_model1']['name']}")
    print(f"  Model 2 (evaluated): {config['read_data']['forecast_model2']['name']}")
    print(f"  Threshold method: {config['threshold']['method']}")
    print(f"  Output: {config['save']['output_directory']}")


def requested_days(config):
    """Forecast days of forecast_days or steps."""
    return sorted({int(forecast_day_of_step(int(s))) for s in compute_steps(config)[0] if s > 0})


def days_to_score(config):
    """Forecast days to verify: the requested ones, limited by filter.lead_times."""
    days = requested_days(config)
    selected = lead_time_days(config['filter'].get('lead_times'))
    if selected:
        absent = [d for d in selected if d not in days]
        if absent:
            raise ValueError(f"filter.lead_times selects forecast days {absent}, which are not in "
                             f"forecast_days or steps (days {days})")
        days = selected
    return days


def restrict_to_days(config, days):
    """Copy of the configuration limited to some forecast days."""
    config = copy.deepcopy(config)
    if config.get('forecast_days') is not None:
        config['forecast_days'] = days
    else:
        config['steps'] = [s for s in config['steps'] if s > 0 and forecast_day_of_step(int(s)) in days]
    return config


def orography_types(config):
    """Terrain classes to verify separately; [None] for all the stations together."""
    value = config['filter'].get('orography_type')
    if value is None or value == 'all':
        return [None]
    return [None if v == 'all' else v for v in value] if isinstance(value, list) else [value]


# ------------------------------------------------------------------------------------------------
# Step 3: extraction
# ------------------------------------------------------------------------------------------------
def extraction_backend(config, paths):
    """Name of the extraction backend of a configuration."""
    backend = config.get('backend', 'local')
    if paths['fc1_source'] == 'harp_sqlite':        # tables already at the stations
        return 'harp_extract'
    if backend == 'local' and config['variable'] not in SURFACE_VARIABLES:
        if config['variable'] not in importlib.import_module('cams_extract').SPECIES:
            raise ValueError(f"Unknown variable '{config['variable']}': use {', '.join(SURFACE_VARIABLES)} "
                             f"or a CAMS species")
        return 'cams_extract'
    if backend == 'quaver':
        print("  NOTE: backend 'quaver' is now 'quaver_extract' (same data source, scores calculated "
              "by this tool)")
        return 'quaver_extract'
    if backend == 'quaver_compute':
        raise ValueError("backend 'quaver_compute' is no longer supported: its scores did not follow the "
                         "definitions of this tool. Use backend: quaver_extract.")
    if backend not in EXTRACTION_MODULES:
        raise ValueError(f"Unknown backend '{backend}': use {', '.join(EXTRACTION_MODULES)}")
    return backend


def point_data_file(config, paths, day):
    """Extracted data of a forecast day."""
    ens = '_ens' if config.get('mode') == 'ensemble' else ''
    name = f"{config['variable']}_{paths['fc1_name']}_vs_{paths['fc2_name']}{ens}_day{day}.parquet"
    return Path(config['extract_points']['output_path']) / name


def run_step3(config, paths, preprocess_settings):
    """Execute Step 3: extract the forecast days that are not available yet."""
    ensemble = config.get('mode') == 'ensemble'
    backend = extraction_backend(config, paths)
    all_days = requested_days(config)
    needed = all_days if config.get('extraction_only') else days_to_score(config)
    to_extract = all_days
    if config.get('skip_extraction_if_exists', False):
        existing = [d for d in all_days if point_data_file(config, paths, d).exists()]
        for day in existing:
            extraction_cache.check_existing_file(config, point_data_file(config, paths, day))
        if set(needed) <= set(existing):
            print("\n" + "="*80)
            print("STEP 3: EXTRACT POINT DATA")
            print("="*80)
            print(f"\n✓ Skipped - the data of forecast days {needed} are in "
                  f"{config['extract_points']['output_path']}")
            print("  Set skip_extraction_if_exists: false to extract them again")
            return
        to_extract = [d for d in all_days if d not in existing]
        if to_extract != all_days:
            print(f"\n  Forecast days already extracted: {existing}; "
                  f"to extract: {to_extract}")

    config_extract = restrict_to_days(config, to_extract)
    if ensemble and backend not in ('local', 'quaver_extract'):
        raise ValueError(f"mode: ensemble is not available for backend {backend}")
    try:
        module = importlib.import_module(EXTRACTION_MODULES[backend])
    except ImportError as e:
        raise RuntimeError(f"The extraction backend '{backend}' cannot be loaded ({e}). See the "
                           f"installation section of docs/USER_GUIDE.md.") from e
    module.run_step3(config_extract, paths, preprocess_settings)

    if (config['extract_points'].get('defer_merge') and config.get('extraction_only')):
        return
    absent = [d for d in needed if not point_data_file(config, paths, d).exists()]
    if absent:
        raise RuntimeError(f"The extraction gave no data for forecast days {absent}")


# ------------------------------------------------------------------------------------------------
# Steps 4-8
# ------------------------------------------------------------------------------------------------
def score_deterministic(config, paths, preprocess_settings, model_names, conditions):
    """Steps 4-7 of the deterministic mode. Yields (condition, overall scores, results)."""
    point_data = {'output_path': config['extract_points']['output_path'],
                  'save_format': config['extract_points'].get('save_format', 'pandas')}
    for season, orog_type in conditions:
        label = season_utils.resolve_season(season)[0]
        print(f"\n{'='*70}\nSEASON: {label or 'all'}   TERRAIN: {orog_type or 'all'}\n{'='*70}")
        # Only the data of this terrain class are loaded, to limit the memory
        cfg = copy.deepcopy(config)
        cfg['filter'].update(season=season, orography_type=orog_type)
        data = filter.run_step4(cfg, point_data, preprocess_settings, model_names)
        if daily_aggregation.is_subdaily(cfg):
            data, _ = daily_aggregation.aggregate_to_daily(data, None, cfg)
        threshold, event_type = threshold_module.run_step5(cfg, data)
        overall, results = det_scores.run_step6(cfg, data, threshold, event_type, model_names)
        del data
        gc.collect()
        yield (season, orog_type), overall, results


def score_ensemble(config, paths, preprocess_settings, model_names, conditions):
    """Steps 4-7 of the ensemble mode, one forecast day at a time. Yields as score_deterministic."""
    cfg_filter = config['filter']
    day_scores = {c: [] for c in conditions}
    days = days_to_score(config)
    print(f"\n{'='*70}\nSTEPS 4-7 (ensemble), forecast days {days}\n{'='*70}")
    for i, day in enumerate(days):
        file = point_data_file(config, paths, day)
        print(f"\n  [{i + 1}/{len(days)}] {file.name}", flush=True)
        data = pd.read_parquet(file)
        doubles = data.select_dtypes(include='float64').columns
        data[doubles] = data[doubles].astype('float32')
        print(f"    {len(data):,} rows", flush=True)
        filter.report_missing_dates(data, config['start_date'], config['end_date'])
        if config.get('steps') and config.get('forecast_days') is None:
            data = data[data['step'].isin(config['steps'])]
        data = filter.select_rows(data, config).reset_index(drop=True)
        if data.empty:
            print("    No data left after the filters")
            continue
        if daily_aggregation.is_subdaily(config):
            data, _ = daily_aggregation.aggregate_to_daily(data, None, config)

        for season, orog_type in conditions:
            selected = data
            if season:
                selected = filter.filter_season(selected, season)
            selected = filter.filter_orography(selected, orog_type, cfg_filter)
            if selected.empty:
                continue
            selected = selected.reset_index(drop=True)
            threshold, event_type = threshold_module.run_step5(config, selected)
            scores = ens_scores.score_single_day_file(config, day, selected, threshold, event_type, model_names)
            if scores is not None:
                day_scores[(season, orog_type)].append(scores)
                label = season_utils.resolve_season(season)[0]
                print(f"    {label or 'all'} / {orog_type or 'all'}: n={scores['n_samples']:,}", flush=True)
        del data
        gc.collect()

    for condition, scores in day_scores.items():
        if scores:
            overall, results = ens_scores.aggregate_day_results(scores, model_names)
            yield condition, overall, results


def verify(config, paths, preprocess_settings, model_names):
    """Steps 4-8: results of all the seasons and terrain classes."""
    seasons = [tuple(s) if isinstance(s, list) else s
               for s in season_utils.parse_seasons_config(config['filter'].get('season'))]
    labels = [season_utils.resolve_season(s)[0] for s in seasons]
    if len(set(labels)) < len(labels):
        raise ValueError(f"filter.season has groups of months with the same name ({', '.join(map(str, labels))}): "
                         f"their results would have the same file name. Use separate configurations.")
    # Order of the columns of the scorecard: all the seasons of each terrain class
    conditions = [(s, o) for o in orography_types(config) for s in seasons]
    found = {}
    if config.get('skip_scoring_if_exists', False):
        found = {c: save.load_results(config, c[1], c[0]) for c in conditions}
        found = {c: r for c, r in found.items() if r is not None}
        if found:
            print(f"\n✓ Using the saved scores of {len(found)} of {len(conditions)} conditions in "
                  f"{config['save']['output_directory']}")
            print("  Set skip_scoring_if_exists: false to calculate them again")

    pending = [c for c in conditions if c not in found]
    if pending:
        score = score_ensemble if config.get('mode') == 'ensemble' else score_deterministic
        for condition, overall, results in score(config, paths, preprocess_settings, model_names, pending):
            season, orog_type = condition
            save.run_step8(config, overall, results, orog_type, season)
            found[condition] = save.condition_result(orog_type, season_utils.resolve_season(season)[0],
                                                     results, overall)
    without = [c for c in conditions if c not in found]
    if without:
        names = [f"{season_utils.resolve_season(s)[0] or 'all'}/{o or 'all'}" for s, o in without]
        message = f"no scores for season/terrain {', '.join(names)}: no data after the filters"
        if len(without) == len(conditions):
            raise RuntimeError(message)
        print(f"\n  WARNING: {message}")
    return [found[c] for c in conditions if c in found]


# ------------------------------------------------------------------------------------------------
# Workflow
# ------------------------------------------------------------------------------------------------
def run_region(config):
    """All the steps for one region."""
    paths = read_data.run_step1(config)
    preprocess_settings = preprocess.run_step2(config, paths)
    model_names = {'fc1_name': paths['fc1_name'], 'fc2_name': paths['fc2_name']}
    run_step3(config, paths, preprocess_settings)
    if config.get('extraction_only'):
        print("\n✓ extraction_only: true - stopping after the extraction")
        return
    results = verify(config, paths, preprocess_settings, model_names)
    output_dir = Path(config['save']['output_directory'])
    save.save_observation_counts(results, output_dir, config)
    plot.run_step9(config, results, output_dir, model_names)
    print(f"\n✓ Results saved to: {output_dir}")


def region_configs(config):
    """[(name, configuration)] of the regions of extract_points.area."""
    regions = areas.as_list(config['extract_points'].get('area'))
    if len(regions) == 1:
        config['extract_points']['area'] = regions[0]
        return [(areas.area_label(regions[0]), config)]
    configs = []
    for area in regions:
        name = areas.area_label(area)
        c = copy.deepcopy(config)
        c['extract_points']['area'] = area
        c['extract_points']['output_path'] = f"{config['extract_points']['output_path']}_{name}"
        c['save']['output_directory'] = f"{config['save']['output_directory']}_{name}"
        configs.append((name, c))
    return configs


def main():
    """Main workflow execution"""
    print("\n" + "="*80)
    print("SCORECARDS FOR EXTREMES")
    print("="*80)
    if len(sys.argv) != 2:
        sys.exit("ERROR: no configuration file given.\nUsage: python run.py <config_file.yaml>\n"
                 "Example: python run.py config_example.yaml")
    print(f"\nConfiguration: {sys.argv[1]}")
    config = load_config(sys.argv[1])
    print_config_summary(config)

    failed = []
    configs = region_configs(config)
    for name, region_config in configs:
        if len(configs) > 1:
            print("\n" + "="*80 + f"\nREGION: {name}\n" + "="*80)
        try:
            run_region(region_config)
        except KeyboardInterrupt:
            sys.exit("\nInterrupted by the user")
        except Exception as e:
            traceback.print_exc()
            print(f"\nERROR in region '{name}': {e}")
            failed.append(name)

    print("\n" + "="*80)
    if failed:
        print(f"FAILED: {len(failed)} of {len(configs)} regions ({', '.join(failed)})")
        print("="*80)
        sys.exit(1)
    print("WORKFLOW COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
