"""
STEP 8: SAVE RESULTS
====================
Save the verification scores to CSV files.

For every season and terrain class three files are written:
  scores_by_leadtime_<variable><suffix>.csv   scores of every forecast day
  overall_scores_<variable><suffix>.csv       scores over all the forecast days
  settings_<variable><suffix>.json            the settings that produced them

<suffix> is made of the threshold (when it is a single value or percentile), the season and the
terrain class. The settings file allows skip_scoring_if_exists to verify that the saved scores
belong to the configuration that is being run.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import bootstrap
import season_utils
from filter import orography_range
from utils import compute_steps, format_threshold_string

# Increase it when a change in the code changes the scores.
SCORING_VERSION = 2


class SettingsMismatch(ValueError):
    """The saved scores were made with other settings."""


def result_files(config, orog_type=None, season_label=None):
    """Paths of the result files of a season and terrain class: by_leadtime, overall, settings."""
    parts = [format_threshold_string(config), season_label, orog_type]
    name = config['variable'] + ''.join(f"_{p}" for p in parts if p)
    folder = Path(config['save']['output_directory'])
    return {'by_leadtime': folder / f"scores_by_leadtime_{name}.csv",
            'overall': folder / f"overall_scores_{name}.csv",
            'settings': folder / f"settings_{name}.json"}


def scoring_settings(config, orog_type=None, season=None):
    """The settings of a configuration that determine the scores."""
    threshold = config['threshold']
    method = threshold['method']
    event_type = threshold.get('event_type') or (threshold.get('fixed') or {}).get('event_type')
    cfg_filter = {k: v for k, v in (config.get('filter') or {}).items()
                  if k not in ('season', 'orography_type', 'orography_ranges')}
    models = {m: config['read_data'][m] for m in ('forecast_model1', 'forecast_model2')}
    settings = {
        'scoring_version': SCORING_VERSION,
        'variable': config['variable'],
        'mode': config.get('mode', 'deterministic'),
        'models': models,
        'period': [str(config['start_date']), str(config['end_date'])],
        'steps': sorted(int(s) for s in compute_steps(config)[0]),
        'area': (config.get('extract_points') or {}).get('area'),
        'preprocess': config.get('preprocess') or {},
        'skip_daily_aggregation': bool(config.get('skip_daily_aggregation', False)),
        'filter': cfg_filter,
        'season_months': season_utils.resolve_season(season)[1],
        'orography_range': orography_range(orog_type, config.get('filter') or {}),
        'threshold': {'method': method, 'event_type': event_type,
                      method: threshold.get(method)},
        'scores': {k: v for k, v in (config.get('scores') or {}).items() if k != 'backend'},
        'bootstrap': list(bootstrap.settings(config)),
    }
    return json.loads(json.dumps(settings, default=str))


def load_results(config, orog_type=None, season=None):
    """Saved results of a season and terrain class, or None when they do not exist.

    Raises SettingsMismatch when they were made with other settings.
    """
    label = season_utils.resolve_season(season)[0]
    files = result_files(config, orog_type, label)
    if not (files['by_leadtime'].exists() and files['overall'].exists()):
        return None
    if files['settings'].exists():
        saved = json.loads(files['settings'].read_text())
        current = scoring_settings(config, orog_type, season)
        different = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
        if different:
            details = '\n'.join(f"    {k}: saved {saved.get(k)}\n    {' ' * len(k)}  now   {current.get(k)}"
                                for k in different)
            raise SettingsMismatch(
                f"{files['by_leadtime']} was made with other settings:\n{details}\n"
                f"Set skip_scoring_if_exists: false to calculate the scores again (the files are "
                f"overwritten), or choose another save.output_directory.")
    else:
        print(f"  WARNING: {files['by_leadtime'].name} has no settings file (made by an earlier version): "
              f"it is not possible to verify that it corresponds to this configuration")
    by_leadtime = pd.read_csv(files['by_leadtime'])
    overall = pd.read_csv(files['overall'])
    return condition_result(orog_type, label, {'by_leadtime': by_leadtime},
                            overall.to_dict('records')[0] if len(overall) else {})


def condition_result(orog_type, season_label, results, overall_scores):
    """Results of a season and terrain class in the form used by the plots."""
    by_leadtime = results['by_leadtime']
    threshold = by_leadtime['threshold'].iloc[0] if 'threshold' in by_leadtime and len(by_leadtime) else None
    return {'orog_type': orog_type, 'season': season_label, 'data': None, 'results': results,
            'overall_scores': overall_scores, 'threshold_value': threshold}


def run_step8(config, overall_scores, results, orog_type=None, season=None):
    """
    Execute Step 8: Save Results
    Returns output directory
    """
    print("\n" + "="*80)
    print("STEP 8: SAVE RESULTS")
    print("="*80)

    label = season_utils.resolve_season(season)[0]
    files = result_files(config, orog_type, label)
    output_dir = files['overall'].parent
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    if config['save'].get('save_scores_csv', True):
        files['settings'].unlink(missing_ok=True)       # never next to scores of other settings
        results['by_leadtime'].to_csv(files['by_leadtime'], index=False)
        pd.DataFrame([overall_scores]).to_csv(files['overall'], index=False)
        files['settings'].write_text(json.dumps(scoring_settings(config, orog_type, season), indent=1))
        for f in files.values():
            print(f"  ✓ Saved: {f.name}")

    print("\n✓ Step 8 complete")
    return output_dir


def save_observation_counts(all_results, output_dir, config):
    """
    Write a CSV summarising the number of observations per condition
    (season × orography × forecast day).
    """
    rows = []
    for r in all_results:
        by_lt = r.get('results', {}).get('by_leadtime')
        if by_lt is None or by_lt.empty:
            continue
        for _, lt_row in by_lt.iterrows():
            rows.append({
                'season': r.get('season') or 'all',
                'orography': (r.get('orog_type') or 'all').upper(),
                'forecast_day': lt_row.get('forecast_day', ''),
                'lead_time_h': lt_row.get('lead_time', ''),
                'n_observations': lt_row.get('n_samples', ''),
                'mean_threshold': lt_row.get('threshold', np.nan),
            })
    if not rows:
        return
    out_file = Path(output_dir) / f"observation_counts_{config.get('variable', '')}.csv"
    pd.DataFrame(rows).to_csv(out_file, index=False)
    print(f"\n  ✓ Saved observation counts: {out_file.name}")
