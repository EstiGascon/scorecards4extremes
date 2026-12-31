"""
STEP 9: PLOT RESULTS
====================
Create heatmaps comparing two forecast models
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from utils import lead_time_days


def _save_figure(output_dir, filename_stem, config=None):
    """Save the current matplotlib figure, honoring plot.dpi and plot.format.

    Reads `plot.dpi` (default 300) and `plot.format` (default 'png') from the
    config so users can control output resolution and file type (e.g. 'pdf',
    'svg'). Returns the written file's name (with extension).
    """
    plot_cfg = (config or {}).get('plot', {})
    dpi = plot_cfg.get('dpi', 300)
    fmt = str(plot_cfg.get('format', 'png')).lower().lstrip('.')
    output_file = output_dir / f"{filename_stem}.{fmt}"
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    return output_file.name


# All known score names in both deterministic and ensemble modes
_DETERMINISTIC_SCORES = ['ETS', 'PSS', 'SEDI', 'EDI', 'POD', 'FAR',
                         'twMAE', 'twMAE_hits', 'twMAE_misses', 'twMAE_FA',
                         'twMAE_hit_mae', 'twMAE_miss_severity', 'twMAE_fa_severity',
                         'twRMSE', 'bias', 'mae', 'rmse', 'correlation', 'SEEPS']
# Per-level tw_quantile_score keys. Current default levels (src/ens_scores.py::
# _TW_QS_ALPHAS): q090/q095/q098 (upper tail) and q010/q005/q002 (lower tail).
# q099/q0995/q0999 and q001/q0005/q0001 were the default until 2026-12-07 and are
# kept so existing results still plot. The mean summary key is tw_quantile_score.
# All are registered so _detect_plottable_scores finds them.
_TW_QS_LEVEL_SCORES = [
    'tw_quantile_score_q002', 'tw_quantile_score_q005', 'tw_quantile_score_q010',
    'tw_quantile_score_q090', 'tw_quantile_score_q095', 'tw_quantile_score_q098',
    'tw_quantile_score_q001', 'tw_quantile_score_q099',
    'tw_quantile_score_q0001', 'tw_quantile_score_q0005',
    'tw_quantile_score_q0995', 'tw_quantile_score_q0999',
]
_ENSEMBLE_SCORES = ['CRPS', 'fCRPS', 'twCRPS', 'twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
                    'twCRPS_accuracy', 'twCRPS_spread',
                    'count_hits_pct', 'count_misses_pct', 'count_FA_pct',
                    'Brier', 'BSS', 'CRPSS', 'reliability',
                    'tw_quantile_score', 'diagonal_score',
                    'ens_mean_bias', 'ens_mean_mae', 'ens_mean_rmse', 'ens_mean_rmse_fair', 'ens_spread',
                    'spread_skill_ratio',
                    'extreme_spread_skill_ratio'] + _TW_QS_LEVEL_SCORES
_ALL_KNOWN_SCORES = _DETERMINISTIC_SCORES + _ENSEMBLE_SCORES

# Scores where lower is better (error metrics) - negative % diff = blue = better.
# NOTE: 'bias'/'ens_mean_bias' are deliberately NOT here — they are signed, zero-crossing
# quantities handled by _SIGNED_SCORES below (a relative-% of bias is meaningless).
_ERROR_SCORES = {'twMAE', 'twMAE_hits', 'twMAE_misses', 'twMAE_FA',
                 'twMAE_hit_mae', 'twMAE_miss_severity', 'twMAE_fa_severity',
                 'twRMSE', 'mae', 'rmse', 'CRPS', 'fCRPS', 'twCRPS', 'SEEPS',
                 'twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA', 'twCRPS_accuracy',
                 'count_misses_pct', 'count_FA_pct',
                 'tw_quantile_score', 'diagonal_score',
                 'ens_mean_mae', 'ens_mean_rmse', 'ens_mean_rmse_fair'} | set(_TW_QS_LEVEL_SCORES)

# Scores where HIGHER is better but using (fc2-fc1)/fc1 formula (not skill-score denominator).
# positive % diff = fc2 better = blue. ens_spread > 1.0 K/m·s so (1-fc1) would flip sign.
# twCRPS_spread: larger fair-spread term lowers twCRPS (twCRPS = accuracy - spread), so treat like ens_spread.
# count_hits_pct: more hit cases (ensemble-mean correctly crossed T when obs did) is better.
_HIGHER_IS_BETTER_SCORES = {'ens_spread', 'twCRPS_spread', 'count_hits_pct'}

# Bounded error scores [0,1] where lower is better - use (fc1-fc2)/fc1 normalization
# (like skill scores but with 0 as perfect instead of 1)
# FAR is here too: perfect = 0, so the (fc2-fc1)/(1-fc1) skill branch (perfect = 1) would
# invert its normalisation. POD (perfect = 1) correctly stays in the skill branch.
_BOUNDED_ERROR_SCORES = {'Brier', 'reliability', 'FAR'}

# Signed, zero-crossing scores (bias). A relative % of a quantity whose target is 0 is
# meaningless: (fc2-fc1)/fc1 explodes near zero bias and flips sign. These are compared
# by the reduction in |bias|, normalised by the larger of the two |bias| values, so the
# result is bounded to [-100, 100] with positive = model 2 less biased (better). They are
# NOT in _ERROR_SCORES, so the colormap selection gives them the skill palette
# (positive = blue = fc2 better), which matches this orientation.
_SIGNED_SCORES = {'bias', 'ens_mean_bias', 'spread_skill_ratio', 'extreme_spread_skill_ratio'}
# Signed scores whose perfect value is 1 rather than 0: the size-corrected spread-skill
# ratios (< 1 under-, > 1 over-dispersive). Compared by closeness to 1, like bias to 0.
_TARGET_ONE_SCORES = {'spread_skill_ratio', 'extreme_spread_skill_ratio'}


def _signed_pct(score_type, fc1, fc2):
    """Closeness-to-target % for _SIGNED_SCORES (target 0 for bias, 1 for spread-skill ratios)."""
    if score_type in _TARGET_ONE_SCORES:
        return _signed_bias_pct(np.asarray(fc1, dtype=float) - 1.0, np.asarray(fc2, dtype=float) - 1.0)
    return _signed_bias_pct(fc1, fc2)


def _signed_bias_pct(fc1, fc2):
    """Relative reduction in |bias|: 100 * (|fc1| - |fc2|) / max(|fc1|, |fc2|).

    Bounded to [-100, 100]; positive => model 2 has the smaller |bias| (better).
    Returns 0 where both biases are ~0 (both effectively unbiased). Never divides by a
    near-zero baseline, so it cannot explode the way (fc2-fc1)/fc1 does for bias.
    """
    a1 = np.abs(np.asarray(fc1, dtype=float))
    a2 = np.abs(np.asarray(fc2, dtype=float))
    denom = np.maximum(a1, a2)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(denom > 0, (a1 - a2) / np.where(denom > 0, denom, 1.0) * 100.0, 0.0)
    return out

# Human-readable display names for heatmap titles
_SCORE_DISPLAY_NAMES = {
    'POD':                     'POD (Probability of Detection)',
    'FAR':                     'FAR (False Alarm Ratio)',
    'SEDI':                    'SEDI (Symmetric Extremal Dependence Index)',
    'spread_skill_ratio':      'Spread/skill ratio (size-corrected, 1 = perfect)',
    'extreme_spread_skill_ratio': 'Spread/skill ratio of the extremes (1 = perfect)',
    'ens_mean_rmse_fair':      'Ensemble-mean RMSE (size-corrected)',
    'EDI':                     'EDI (Extremal Dependence Index)',
    'SEEPS':                   'SEEPS (Stable Equitable Error in Probability Space)',
    'CRPSS':                   'CRPSS (CRPS skill vs climatology)',
    'reliability':             'Reliability (Brier reliability component)',
    'twMAE_hits':              'twMAE — Hit contribution',
    'twMAE_misses':            'twMAE — Miss contribution',
    'twMAE_FA':                'twMAE — False Alarm contribution',
    'twCRPS_hits':             'twCRPS — Hit contribution',
    'twCRPS_misses':           'twCRPS — Miss contribution',
    'twCRPS_FA':               'twCRPS — False Alarm contribution',
    'twCRPS_accuracy':         'twCRPS — Accuracy term',
    'twCRPS_spread':           'twCRPS — Spread term',
    'count_hits_pct':          'Hit count (% of cases, no magnitude)',
    'count_misses_pct':        'Miss count (% of cases, no magnitude)',
    'count_FA_pct':            'False Alarm count (% of cases, no magnitude)',
    'tw_quantile_score':       'twQS (mean over \u03b1 levels)',
    'tw_quantile_score_q0001': 'twQS \u03b1=0.001 (lower tail)',
    'tw_quantile_score_q0005': 'twQS \u03b1=0.005 (lower tail)',
    'tw_quantile_score_q001':  'twQS \u03b1=0.01 (lower tail)',
    'tw_quantile_score_q002':  'twQS \u03b1=0.02 (lower tail)',
    'tw_quantile_score_q005':  'twQS \u03b1=0.05 (lower tail)',
    'tw_quantile_score_q010':  'twQS \u03b1=0.10 (lower tail)',
    'tw_quantile_score_q090':  'twQS \u03b1=0.90 (upper tail)',
    'tw_quantile_score_q095':  'twQS \u03b1=0.95 (upper tail)',
    'tw_quantile_score_q098':  'twQS \u03b1=0.98 (upper tail)',
    'tw_quantile_score_q099':  'twQS \u03b1=0.99 (upper tail)',
    'tw_quantile_score_q0995': 'twQS \u03b1=0.995 (upper tail)',
    'tw_quantile_score_q0999': 'twQS \u03b1=0.999 (upper tail)',
}

# Per-score colorbar limits (±%) for heatmaps.
# Ensemble scores tend to show larger relative differences than deterministic ones.
_SCORE_COLOR_LIMITS = {
    'SEDI':                   20,
    'EDI':                    20,
    'bias':                   50,   # % reduction in |bias| (bounded to ±100)
    'ens_mean_bias':          50,
    'SEEPS':                  30,
    'CRPSS':                  20,
    'reliability':            50,
    'twMAE':                  50,
    'twMAE_hits':             50,
    'twMAE_misses':           50,
    'twMAE_FA':               50,
    'Brier':                  30,
    'ens_spread':             20,
    'extreme_spread_skill_ratio':  50,   # % closer to 1 (bounded to ±100)
    'spread_skill_ratio':          50,
    'tw_quantile_score':      20,
    'tw_quantile_score_q001': 20,
    'tw_quantile_score_q002': 20,
    'tw_quantile_score_q005': 20,
    'tw_quantile_score_q010': 20,
    'tw_quantile_score_q090': 20,
    'tw_quantile_score_q095': 20,
    'tw_quantile_score_q098': 20,
    'tw_quantile_score_q099': 20,
    'tw_quantile_score_q0001': 20,
    'tw_quantile_score_q0005': 20,
    'tw_quantile_score_q0995': 20,
    'tw_quantile_score_q0999': 20,
    'twCRPS':                 30,
    'twCRPS_hits':            30,
    'twCRPS_misses':          30,
    'twCRPS_FA':              30,
    'twCRPS_accuracy':        20,
    'twCRPS_spread':          20,
    'count_hits_pct':         50,
    'count_misses_pct':       50,
    'count_FA_pct':           50,
    'CRPS':                   30,
    'diagonal_score':         30,
}
_DEFAULT_COLOR_LIMIT = 20   # % for error/bounded-error scores not listed above
_DEFAULT_SKILL_LIMIT = 20   # % for skill scores (ETS, BSS, PSS, …)
# Per-run overrides from config plot.color_limits ({score: ±%} or {'default': ±%}).
_CONFIG_COLOR_LIMITS = {}


def _get_color_limit(score_type):
    """Return the symmetric ±limit (%) for a given score's heatmap colorbar."""
    if score_type in _CONFIG_COLOR_LIMITS:
        return _CONFIG_COLOR_LIMITS[score_type]
    if 'default' in _CONFIG_COLOR_LIMITS:
        return _CONFIG_COLOR_LIMITS['default']
    if (score_type in _ERROR_SCORES or score_type in _BOUNDED_ERROR_SCORES
            or score_type in _HIGHER_IS_BETTER_SCORES or score_type in _SIGNED_SCORES):
        return _SCORE_COLOR_LIMITS.get(score_type, _DEFAULT_COLOR_LIMIT)
    return _DEFAULT_SKILL_LIMIT


def _make_bounds(limit):
    """Generate 12 proportionally-spaced boundary values within ±limit."""
    fracs = [1.0, 0.75, 0.50, 0.25, 0.10, 0.025]
    return sorted([-f * limit for f in fracs]) + sorted([f * limit for f in fracs])


_AREA_DISPLAY_NAMES = {
    'europe': 'Europe',
    'nh_extratropics': 'NH Extratropics',
    'tropics': 'Tropics',
    'nh_extratropics_tropics': 'NH Extratropics + Tropics',
    'north_america': 'North America',
}


def _area_title_suffix(config):
    """Return a ' — <Area>' suffix for plot titles from the configured area, or ''.

    Prefers filter.area (applied to loaded data); falls back to extract_points.area.
    """
    if not config:
        return ''
    area = (config.get('filter', {}) or {}).get('area') \
        or (config.get('extract_points', {}) or {}).get('area')
    if not area:
        return ''
    if not isinstance(area, str):
        return ' — custom area'
    return f" — {_AREA_DISPLAY_NAMES.get(area, str(area))}"


def _blank_if_all(value):
    """Return '' for an unfiltered condition dimension ('all'/'null'/None), else str(value).

    Used so scorecards omit a label when there is no specific filter for that
    dimension (e.g. no season split, or no orography stratification).
    """
    if value is None:
        return ''
    s = str(value)
    return '' if s.strip().lower() in ('all', 'null', '') else s


VARIABLE_NAMES = {'2t': '2m Temperature', 'mx2t': '2m Max Temperature', 'mn2t': '2m Min Temperature',
                  '10ff': '10m Wind Speed', 'mx10ff': '10m Daily Max Wind Speed', 'tp24': '24h Precipitation',
                  'aod500': 'AOD 500 nm', 'pm2p5': 'PM2.5', 'go3': 'Ozone (O3)'}
UNITS = {'2t': '°C', 'mx2t': '°C', 'mn2t': '°C', '10ff': 'm/s', 'mx10ff': 'm/s', 'tp24': 'mm',
         'pm2p5': 'µg/m³', 'go3': 'ppb'}


def lower_is_better(score_type):
    """True when a negative percentage difference means that model 2 is better (drawn in blue)."""
    return score_type.startswith('tw_quantile_score') or score_type in _ERROR_SCORES or score_type in _BOUNDED_ERROR_SCORES


def percentage_difference(score_type, fc1, fc2):
    """Difference between model 2 (fc2) and model 1 (fc1, the reference) in %.

    Error scores: (fc2 - fc1) / fc1, negative = model 2 better. Skill scores: (fc2 - fc1) /
    (1 - fc1), the share of the possible improvement. Signed scores (bias, spread-skill ratio):
    reduction of the distance to the perfect value, positive = model 2 better.
    """
    fc1, fc2 = np.asarray(fc1, dtype=float), np.asarray(fc2, dtype=float)
    if score_type in _SIGNED_SCORES:
        return _signed_pct(score_type, fc1, fc2)
    reference = fc1 if lower_is_better(score_type) or score_type in _HIGHER_IS_BETTER_SCORES else 1 - fc1
    return 100 * (fc2 - fc1) / np.where(reference == 0, np.nan, reference)


def difference_label(model_names, score_type=None):
    """Label of the colour bar, with the meaning of the colours."""
    meaning = 'more spread' if score_type in ('ens_spread', 'twCRPS_spread') else 'better'
    return f"Difference (%), blue: {model_names.get('fc2_display', model_names['fc2_name'])} {meaning}"


def models_title(model_names):
    """'model 2 vs model 1': the difference shown is model 2 against the reference, model 1."""
    names = [model_names.get(f'{m}_display', model_names[f'{m}_name']) for m in ('fc2', 'fc1')]
    return ' vs '.join(names)


def threshold_title(config, variable, by_leadtime=None):
    """' - <threshold>' for the titles, from the threshold section of the configuration."""
    cfg = (config or {}).get('threshold') or {}
    method = cfg.get('method', 'fixed')
    percentile = (cfg.get(method) or {}).get('percentile')
    sources = {'local_obs_climatology': 'obs climatology (per station)', 'dataset_climatology': 'of the verified obs',
               'model_percentile': 'of the model (per station)'}
    if method in sources:
        return f" - p{percentile:g} {sources[method]}" if percentile is not None else f" - percentile {sources[method]}"
    value = (cfg.get('fixed') or {}).get('value')
    if value is None and by_leadtime is not None and 'threshold' in by_leadtime and len(by_leadtime):
        value = by_leadtime['threshold'].iloc[0]
    return '' if value is None or pd.isna(value) else f" - thr: {value:.1f}{UNITS.get(variable, '')}"


def restrict_days(by_leadtime, config):
    """Rows of the forecast days to plot: plot.forecast_days (or forecast_days) and filter.lead_times."""
    if by_leadtime is None or by_leadtime.empty or 'forecast_day' not in by_leadtime.columns:
        return by_leadtime
    config = config or {}
    keep = by_leadtime['forecast_day'].notna()
    for days in ((config.get('plot') or {}).get('forecast_days') or config.get('forecast_days'),
                 lead_time_days((config.get('filter') or {}).get('lead_times'))):
        if days:
            keep &= by_leadtime['forecast_day'].isin(days)
    return by_leadtime[keep].reset_index(drop=True)


def _rows(all_results):
    """(column that identifies the rows, sorted values in any condition, labels)."""
    tables = [r['results']['by_leadtime'] for r in all_results]
    column = 'forecast_day' if all('forecast_day' in t.columns for t in tables) else 'lead_time'
    keys = sorted(set().union(*(t[column].unique() for t in tables)))
    return column, keys, [f"Day {int(k)}" if column == 'forecast_day' else f"{int(k)}h" for k in keys]


def _cells(table, value, column, keys, missing=np.nan):
    """Values of a column of the results table for the rows `keys`; `missing` where absent."""
    if value not in table.columns:
        return pd.Series([missing] * len(keys), index=keys)
    cells = table.drop_duplicates(column).set_index(column)[value].reindex(keys)
    return cells if pd.isna(missing) else cells.where(cells.notna(), missing)


def _detect_plottable_scores(by_leadtime_df):
    """Detect which scores are available in a by_leadtime DataFrame."""
    available = []
    for score_name in _ALL_KNOWN_SCORES:
        if f'{score_name}_fc1' in by_leadtime_df.columns:
            available.append(score_name)
    # Also pick up any tw_quantile_score_q* keys not pre-listed (forward-compatible)
    for col in by_leadtime_df.columns:
        if col.endswith('_fc1') and col.startswith('tw_quantile_score_q'):
            name = col[:-4]
            if name not in available:
                available.append(name)
    return available


_ERROR_PALETTE = [          # negative (model 2 better) blue, positive (model 2 worse) red
    "#0044cf", "#274ed3", "#3a5ad6", "#4865da", "#546fdd", "#5f7be1",
    "#6886e4", "#7291e7", "#7a9ceb", "#83a8ee", "#8ab3f1", "#92c0f4",
    "#99ccf7", "#a0d8fa", "#a7e4fd", "#d3d3d3",
    "#fbd5c0", "#f8c7b1", "#f4bba2", "#f0ad94", "#eba086", "#e69478",
    "#e1876a", "#db7a5d", "#d56d4f", "#cf6043", "#c85235", "#c14329",
    "#b9341c", "#b2210e", "#aa0000",
]
_ERROR_STEPS = ['#000099', '#0000cc', '#0000ff', '#4d4dff', '#8080ff', '#ffffff',
                '#ff8080', '#ff4d4d', '#ff0000', '#cc0000', '#990000']
# Hit, miss and false-alarm parts of a score, which add up to the total
_SHARE_OF = {f'{total}_{part}': total for total in ('twCRPS', 'twMAE') for part in ('hits', 'misses', 'FA')}


def draw_scorecard(ax, all_results, score_type, box_size=0.6, style='smooth', values_only=False, font_scale=1.0):
    """Draw one scorecard: rows = forecast days, columns = conditions (terrain and season).

    Centre of a cell: difference in % between model 2 and model 1 (percentage_difference), blue
    when model 2 is better. Black border: significant difference. Unless values_only, top right:
    number of observed events; bottom right: score of model 2; top left (hit, miss and
    false-alarm parts of a score): share of the total score of model 2.
    Returns the image and the colour limit in %.
    """
    column, keys, row_labels = _rows(all_results)
    fc2_col = f'{score_type}_fc2'
    limit = float(_get_color_limit(score_type))
    flip = 1 if lower_is_better(score_type) else -1
    if style == 'smooth':
        cmap = mcolors.LinearSegmentedColormap.from_list('scorecard', _ERROR_PALETTE[::flip])
        norm = mcolors.Normalize(-limit, limit)
    else:
        cmap = mcolors.ListedColormap(_ERROR_STEPS[::flip])
        norm = mcolors.BoundaryNorm(_make_bounds(limit), cmap.N)

    size = {k: max(3, int(box_size * v * font_scale)) for k, v in
            {'main': 10 if style == 'smooth' else 12, 'corner': 7, 'score': 8, 'label': 10, 'title': 11}.items()}
    columns = []
    for result in all_results:
        table = result['results']['by_leadtime'].copy()
        table['_pct'] = percentage_difference(score_type, table[f'{score_type}_fc1'], table[fc2_col])
        total = f'{_SHARE_OF.get(score_type)}_fc2'
        if total in table.columns:
            table['_share'] = 100 * table[fc2_col] / table[total].replace(0, np.nan)
        columns.append({k: _cells(table, name, column, keys, missing) for k, name, missing in (
            ('pct', '_pct', np.nan), ('score', fc2_col, np.nan), ('events', 'n_exceedances', np.nan),
            ('share', '_share', np.nan), ('significant', f'{score_type}_is_significant', False))})
    n_rows, n_cols = len(keys), len(columns)
    image = ax.imshow(np.column_stack([c['pct'].to_numpy(dtype=float) for c in columns]),
                      cmap=cmap, norm=norm, aspect='equal', interpolation='nearest')

    for j, cells in enumerate(columns):
        for i in range(n_rows):
            pct, score, events, share = (cells[k].iloc[i] for k in ('pct', 'score', 'events', 'share'))
            if np.isfinite(pct):
                dark = style != 'smooth' and abs(pct) >= 0.25 * limit
                ax.text(j, i, f'{pct:.1f}'.replace('-0.0', '0.0'), ha='center', va='center', fontsize=size['main'],
                        fontweight='bold', color='white' if dark else 'black')
            if not values_only:
                if np.isfinite(events):
                    ax.text(j + 0.45, i - 0.35, f'{int(events)}', ha='right', va='top',
                            fontsize=size['corner'], style='italic', color='dimgray')
                if np.isfinite(score):
                    ax.text(j + 0.45, i + 0.44, f'{score:.2f}', ha='right', va='bottom',
                            fontsize=size['score'], color='darkblue')
                if np.isfinite(share):
                    ax.text(j - 0.45, i - 0.35, f'{share:.0f}%', ha='left', va='top',
                            fontsize=size['corner'], style='italic', color='teal')
            if bool(cells['significant'].iloc[i]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='black',
                                           lw=box_size * 3.5, zorder=10))

    terrain = [_blank_if_all(r.get('orog_type')).upper() for r in all_results]
    ax.set_frame_on(False)
    ax.set_yticks(range(n_rows), row_labels, fontsize=size['label'])
    ax.set_xticks(range(n_cols), terrain, fontsize=size['title'], weight='bold')
    ax.xaxis.set_ticks_position('top')
    ax.tick_params(axis='x', length=0, pad=3)
    ax.tick_params(axis='y', length=0, pad=5)
    for j, result in enumerate(all_results):
        ax.text(j, n_rows - 0.45, _blank_if_all(result.get('season')), ha='center', va='top',
                fontsize=size['label'], weight='bold', clip_on=False)
        if j and terrain[j] != terrain[j - 1]:
            ax.axvline(x=j - 0.5, color='white', linewidth=2, zorder=1000)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), n_cols, n_rows, fill=False, edgecolor='black',
                               linewidth=2, zorder=1001))
    return image, limit


def _colour_bar(fig, image, limit, position, label, fontsize, style='smooth'):
    axis = fig.add_axes(position)
    bar = fig.colorbar(image, cax=axis, extend='both')
    ticks = np.linspace(-limit, limit, 9) if style == 'smooth' else _make_bounds(limit)
    bar.set_ticks(ticks, labels=[f'{t:g}' if abs(t) >= 1 or t == 0 else f'{t:.2g}' for t in ticks])
    bar.ax.tick_params(labelsize=fontsize)
    bar.set_label(label, fontsize=fontsize, weight='bold')


def scorecard_figure(all_results, score_type, title, bar_label, style='smooth', values_only=False, font_scale=1.0):
    """Figure with one scorecard, its colour bar and title. The margins do not depend on its size."""
    cell, left, right, top, bottom = 0.6, 0.8, 0.9, 0.85, 0.35         # inches
    width, height = cell * len(all_results), cell * len(_rows(all_results)[1])
    total = left + width + right, bottom + height + top
    fig = plt.figure(figsize=total)
    ax = fig.add_axes([left / total[0], bottom / total[1], width / total[0], height / total[1]])
    image, limit = draw_scorecard(ax, all_results, score_type, cell, style, values_only, font_scale)
    font = int(cell * 10 * font_scale)
    ax.set_ylabel("Forecast period", fontsize=font, weight='bold')
    _colour_bar(fig, image, limit, [(left + width + 0.15) / total[0], bottom / total[1], 0.1 / total[0],
                                    height / total[1]], bar_label, font, style)
    fig.suptitle(title, fontsize=font + 1, fontweight='bold', x=(left + width / 2) / total[0],
                 y=1 - 0.05 / total[1], va='top')
    return fig


def _has_score(all_results, score_type):
    return all({f'{score_type}_fc1', f'{score_type}_fc2'} <= set(r['results']['by_leadtime'].columns)
               for r in all_results)


def create_heatmap(all_results, variable, output_dir, model_names, score_type='twMAE', season=None, config=None,
                   style='smooth', suffix=None):
    """Scorecard of one score. style: 'smooth' (continuous colours) or 'normal' (colour classes)."""
    if not _has_score(all_results, score_type):
        print(f"  ⚠ {score_type} is not in all the results: no scorecard")
        return
    season_title = f" - {season}" if _blank_if_all(season) else ""
    threshold = threshold_title(config, variable, all_results[0]['results']['by_leadtime'])
    title = (f"{_SCORE_DISPLAY_NAMES.get(score_type, score_type)} - {VARIABLE_NAMES.get(variable, variable)}"
             f"{season_title}{threshold}\n{models_title(model_names)}{_area_title_suffix(config)}")
    fig = scorecard_figure(all_results, score_type, title, difference_label(model_names, score_type), style)
    if suffix is None:
        suffix = f"_{season}" if season else "_all_conditions"
    prefix = 'heatmap_smooth' if style == 'smooth' else 'heatmap'
    saved = _save_figure(output_dir, f"{prefix}_{score_type}_{variable}_{model_names['fc1_name']}_vs_"
                                     f"{model_names['fc2_name']}{suffix}", config)
    plt.close(fig)
    print(f"    ✓ Saved: {saved}")


def create_panel_heatmap(all_results, variable, output_dir, model_names, season=None, config=None):
    """Four scorecards in one figure: twCRPS, spread-skill ratio of the extremes and the two most
    extreme levels of the threshold-weighted quantile score."""
    above = ((config or {}).get('threshold') or {}).get('event_type', 'above') == 'above'
    levels = sorted((s for s in _detect_plottable_scores(all_results[0]['results']['by_leadtime'])
                     if s.startswith('tw_quantile_score_q')),
                    key=lambda s: float('0.' + s.split('_q')[-1][1:]), reverse=above)[:2][::-1]
    scores = [s for s in ['twCRPS', 'extreme_spread_skill_ratio'] + levels if _has_score(all_results, s)]
    if len(scores) < 2:
        print(f"  ⚠ Not enough scores for the panel figure (found: {scores}), skipping")
        return
    box_size = 0.52
    height, width = box_size * len(_rows(all_results)[1]), box_size * len(all_results)
    n_rows = (len(scores) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, squeeze=False, figsize=(2 * (width + 1.3) + 0.5, n_rows * (height + 1.4) + 0.6),
                             gridspec_kw={'hspace': 1.4 / height, 'wspace': 1.3 / width})
    for k, ax in enumerate(axes.flat):
        if k >= len(scores):
            ax.set_visible(False)
            continue
        image, limit = draw_scorecard(ax, all_results, scores[k], box_size, font_scale=1.1)
        if k % 2:
            ax.set_yticklabels([])
        ax.set_title(f"({'ABCD'[k]}) {_SCORE_DISPLAY_NAMES.get(scores[k], scores[k])}",
                     fontsize=int(box_size * 11) + 1, fontweight='bold', pad=16)
        box = ax.get_position()
        _colour_bar(fig, image, limit, [box.x1 + 0.01, box.y0, 0.012, box.height], '%', 6)
    fig.suptitle(f"{VARIABLE_NAMES.get(variable, variable)}"
                 f"{threshold_title(config, variable, all_results[0]['results']['by_leadtime'])}\n"
                 f"{models_title(model_names)}{_area_title_suffix(config)}\n{difference_label(model_names)}",
                 fontsize=10, fontweight='bold', y=1.03)
    saved = _save_figure(output_dir, f"heatmap_smooth_panel_{variable}_{model_names['fc1_name']}_vs_"
                                     f"{model_names['fc2_name']}{f'_{season}' if season else '_all_conditions'}", config)
    plt.close(fig)
    print(f"    ✓ Saved: {saved}")


def run_step9(config, all_results, output_dir, model_names):
    """
    Execute Step 9: Plot Results

    all_results: one result per season and terrain class (save.condition_result), in the order of
    the columns of the scorecards.
    """
    print("\n" + "="*80)
    print("STEP 9: PLOT RESULTS")
    print("="*80)
    cfg = config.get('plot') or {}
    if not cfg.get('enabled', True):
        print("\n  Skipped (disabled in config)")
        return
    _CONFIG_COLOR_LIMITS.clear()
    _CONFIG_COLOR_LIMITS.update({k: float(v) for k, v in (cfg.get('color_limits') or {}).items()})
    style = cfg.get('heatmap_style', 'normal')
    if style not in ('normal', 'smooth'):
        raise ValueError(f"plot.heatmap_style '{style}' is not valid: use normal or smooth")

    results = []
    for r in all_results:
        table = restrict_days(r['results'].get('by_leadtime'), config)
        if table is not None and not table.empty:
            results.append({**r, 'results': {**r['results'], 'by_leadtime': table}})
    if not results:
        print("  ⚠ No results of the forecast days to plot")
        return

    single = len(results) == 1
    season = results[0].get('season') if single else None
    suffix = None
    if single and style == 'normal':        # one condition: named after its terrain class
        suffix = f"_{results[0]['orog_type']}" if results[0].get('orog_type') else ''
    scores = _detect_plottable_scores(results[0]['results']['by_leadtime'])
    print(f"\n  Scorecards ({style}) of {len(scores)} scores for {len(results)} conditions:")
    for score_type in scores:
        create_heatmap(results, config['variable'], output_dir, model_names, score_type, season, config, style, suffix)
    if style == 'smooth':
        create_panel_heatmap(results, config['variable'], output_dir, model_names, season, config)

    # Line plots of both models against lead time and season (plot.line_plots)
    import line_plots
    line_plots.run_from_results(config, results, output_dir, model_names)
    print("\n✓ Step 9 complete")
