"""
STEP 5: CALCULATE THRESHOLD FOR EXTREMES
=========================================
Methods:
  1. fixed              : User-specified value (e.g., -5°C)
  2. dataset_climatology: Percentile from the extracted observation data
  3. station_climatology: Per-station percentile from STVL observation climatology (quaver backend)
  4. area_mean_climatology: Area-mean of station clim percentile (quaver backend)
  5. model_percentile   : Percentile of one model's forecast distribution per station
  6. local_obs_climatology: Per-station per-month percentile from locally computed obs climatology files
                            (GEO NCOLS files produced by obs_clim_local/obsclim.py)
"""

import os
import numpy as np
import pandas as pd


def run_step5(config, data):
    """
    Execute Step 5: Calculate Threshold
    Returns threshold value (scalar or per-station Series) and event type
    """
    print("\n" + "="*80)
    print("STEP 5: CALCULATE THRESHOLD FOR EXTREMES")
    print("="*80)
    
    cfg = config['threshold']
    method = cfg['method']

    # event_type lives at the top level of the threshold block for all methods.
    # For backwards compatibility also check inside the fixed sub-block.
    if 'event_type' in cfg:
        event_type = cfg['event_type']
    elif method == 'fixed' and 'event_type' in cfg.get('fixed', {}):
        event_type = cfg['fixed']['event_type']
    else:
        event_type = cfg['event_type']  # will raise a clear KeyError if missing

    print(f"\nMethod: {method}")
    print(f"Event type: {event_type}")
    
    if method == 'station_climatology':
        backend = config.get('backend', 'local')
        if backend == 'quaver':
            import quaver_backend
            threshold, event_type = quaver_backend.compute_threshold_quaver(config, data)
        else:
            print("\n  [Station climatology not yet implemented for local backend]")
            print("  Falling back to dataset climatology...")
            percentile = cfg['station_climatology']['percentile']
            threshold = np.percentile(data['obs_value'], percentile)
            print(f"  {percentile}th percentile: {threshold:.2f}")
    
    elif method == 'fixed':
        threshold = cfg['fixed']['value']
        print(f"  Fixed threshold: {threshold:.2f}")
        if event_type == 'above':
            n_events = np.sum(data['obs_value'] > threshold)
        else:
            n_events = np.sum(data['obs_value'] < threshold)
        pct_events = 100 * n_events / len(data)
        print(f"  Events in dataset: {n_events} ({pct_events:.1f}%)")
    
    elif method == 'dataset_climatology':
        percentile = cfg['dataset_climatology']['percentile']
        use_filtered = cfg['dataset_climatology']['use_filtered_data']

        if use_filtered:
            print(f"  Using filtered data for climatology")

        if 'forecast_day' in data.columns:
            # Per-forecast-day threshold: pool obs for each forecast day separately
            # so each heatmap box (condition) gets its own climatological threshold.
            print(f"  Computing per-forecast-day p{percentile} from dataset observations")
            threshold = data.groupby('forecast_day')['obs_value'].transform(
                lambda x: np.nanpercentile(x, percentile)
            )
            for day, grp in data.groupby('forecast_day'):
                thr_day = float(np.nanpercentile(grp['obs_value'], percentile))
                if event_type == 'above':
                    n_ev = int(np.sum(grp['obs_value'] > thr_day))
                else:
                    n_ev = int(np.sum(grp['obs_value'] < thr_day))
                pct_ev = 100 * n_ev / len(grp)
                print(f"    Day {int(day)}: p{percentile} = {thr_day:.2f}, events = {n_ev} ({pct_ev:.1f}%)")
        else:
            # Fallback: single global threshold (no forecast_day column)
            threshold = np.percentile(data['obs_value'], percentile)
            print(f"  {percentile}th percentile threshold (global): {threshold:.2f}")
            if event_type == 'above':
                n_events = np.sum(data['obs_value'] > threshold)
            else:
                n_events = np.sum(data['obs_value'] < threshold)
            pct_events = 100 * n_events / len(data)
            print(f"  Events in dataset: {n_events} ({pct_events:.1f}%)")

    elif method == 'area_mean_climatology':
        import quaver_backend
        threshold, event_type = quaver_backend.compute_threshold_quaver(config, data)

    elif method == 'model_percentile':
        cfg_mp = cfg['model_percentile']
        percentile = cfg_mp['percentile']
        model = cfg_mp.get('model', 'fc1')
        col = f'{model}_value' if f'{model}_value' in data.columns else 'fc1_value'
        print(f"\n  Model percentile: p{percentile} of {model} at each station")

        if 'station_id' in data.columns:
            threshold = data.groupby('station_id')[col].transform(
                lambda x: np.nanpercentile(x, percentile)
            )
        else:
            threshold = np.nanpercentile(data[col], percentile)
            print(f"  (no station_id column — using global percentile)")

        mean_thr = float(np.nanmean(threshold))
        print(f"  Mean threshold across stations: {mean_thr:.2f}")

    elif method == 'local_obs_climatology':
        threshold = _compute_local_obs_climatology_threshold(config, data)

    else:
        raise ValueError(f"Unknown threshold method: {method}")
    
    print("\n✓ Step 5 complete")
    
    return threshold, event_type


# =============================================================================
# LOCAL OBS CLIMATOLOGY — helper functions
# =============================================================================

def _parse_geo_ncols(filepath):
    """
    Parse a Metview GEO NCOLS file (as written by obsclim.py) into a DataFrame.

    The file format is:
      #GEO
      #FORMAT NCOLS
      #COLUMNS
      stnid  latitude  longitude  level  date  time  height  q0 q1 ... q100
      # Missing values represented by 3e+38
      #METADATA
      ...
      #DATA
      <data rows>

    Returns a DataFrame indexed by stnid (int) with all quantile columns as floats.
    Missing values (3e38) are replaced with NaN.
    """
    rows = []
    header = None
    in_data = False
    with open(filepath, 'r') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if line.startswith('#DATA'):
                in_data = True
                continue
            if not in_data:
                if line.startswith('#COLUMNS'):
                    continue
                # The column header line immediately follows #COLUMNS (no leading #)
                if not line.startswith('#') and header is None and 'stnid' in line:
                    header = line.split()
                continue
            if line.startswith('#') or not line.strip():
                continue
            rows.append(line.split())

    if header is None or not rows:
        raise ValueError(f"Could not parse GEO NCOLS file: {filepath}")

    df = pd.DataFrame(rows, columns=header[:len(rows[0])])
    # Some STVL ids are non-numeric (e.g. '_1961389'); matching is by lat/lon, so keep them as strings.
    numeric_ids = pd.to_numeric(df['stnid'], errors='coerce')
    df['stnid'] = numeric_ids.astype(int) if numeric_ids.notna().all() else df['stnid']
    df = df.set_index('stnid')

    # Convert all quantile columns to float, replace missing (3e38)
    # Handles integer percentiles (q0..q100) and fractional ones (q99p5, q99p9)
    import re as _re
    quant_cols = [c for c in df.columns
                  if c.startswith('q') and (_re.match(r'^\d+$', c[1:]) or _re.match(r'^\d+p\d+$', c[1:]))]
    df[quant_cols] = df[quant_cols].astype(float).replace(3e38, np.nan)
    # Also replace values very close to 3e38 (floating point representation)
    for col in quant_cols:
        df.loc[df[col] > 1e37, col] = np.nan

    return df, quant_cols


def _load_clim_file_for_month(clim_dir, param, window_days, month, n_years, first_year, last_year, min_avail_pct):
    """
    Build the climatology filename for a given month and load it.

    Filename pattern: clim_{param}_{window}_{mm}_{nyears}years_{fyear}_{lyear}_{pct}
    e.g.: clim_tp_1_01_20years_2005_2024_65
    """
    mm = f"{month:02d}"
    fname = (f"clim_{param}_{window_days}_{mm}_{n_years}years"
             f"_{first_year}_{last_year}_{min_avail_pct}")
    fpath = os.path.join(clim_dir, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(
            f"Local obs climatology file not found: {fpath}\n"
            f"  Expected pattern: clim_{param}_<window>_<MM>_<N>years_<Y1>_<Y2>_<pct>"
        )
    return _parse_geo_ncols(fpath)


def _valid_months(data):
    """Calendar month of the VALID time (init date + step) for every row.

    Using the init-date month is wrong at long lead times where the valid date
    crosses a month boundary (e.g. init Nov-28 + 120h = valid Dec-3 → need Dec clim).
    Falls back to the init-date month when there is no 'step' column.
    """
    date_col = data['date']
    if pd.api.types.is_datetime64_any_dtype(date_col):
        init_dates = date_col
    else:
        init_dates = pd.to_datetime(date_col.astype(str).str[:8], format='%Y%m%d')
    if 'step' in data.columns:
        return (init_dates + pd.to_timedelta(data['step'], unit='h')).dt.month
    return init_dates.dt.month


_CLIM_QUANTILE_CACHE = {}


def local_clim_quantiles(config, data, levels=range(1, 100)):
    """Station-month climatological percentiles for every row of `data`.

    Uses the same files, valid-month rule and nearest-station matching (within
    max_match_dist) as the local_obs_climatology threshold, so the climatological
    reference distribution belongs to the same station as the threshold.
    Returns a float32 array (n_rows, len(levels)) of the percentiles q{k}, k in
    `levels` (default q1..q99, equally spaced probability levels 0.01..0.99);
    rows without a matching station (or with a missing percentile) contain NaN.
    """
    from scipy.spatial import cKDTree

    cfg = config['threshold']['local_obs_climatology']
    args = (cfg['path'], cfg.get('parameter', 'tp'), cfg.get('window_days', 1),
            cfg.get('n_years', 20), str(cfg.get('first_year', 2005)),
            str(cfg.get('last_year', 2024)), int(cfg.get('min_availability_pct', 65)))
    max_dist = float(cfg.get('max_match_dist', 0.1))
    cols = [f'q{k}' for k in levels]

    months = _valid_months(data).values
    lat = data['lat'].to_numpy(dtype=float)
    lon = data['lon'].to_numpy(dtype=float)
    out = np.full((len(data), len(cols)), np.nan, dtype=np.float32)
    for month in np.unique(months):
        key = args + (int(month), tuple(cols))
        if key not in _CLIM_QUANTILE_CACHE:
            try:
                df_clim, _ = _load_clim_file_for_month(args[0], args[1], args[2], int(month),
                                                       args[3], args[4], args[5], args[6])
            except FileNotFoundError as e:
                print(f"  WARNING: {e}")
                _CLIM_QUANTILE_CACHE[key] = None
                continue
            if not set(cols).issubset(df_clim.columns):
                print(f"  WARNING: percentile columns missing in climatology (month {int(month):02d})")
                _CLIM_QUANTILE_CACHE[key] = None
                continue
            tree = cKDTree(np.column_stack([df_clim['latitude'].astype(float).values,
                                            df_clim['longitude'].astype(float).values]))
            _CLIM_QUANTILE_CACHE[key] = (df_clim[cols].to_numpy(dtype=np.float32), tree)
        entry = _CLIM_QUANTILE_CACHE[key]
        if entry is None:
            continue
        qmat, tree = entry
        rows = np.where(months == month)[0]
        dists, nn = tree.query(np.column_stack([lat[rows], lon[rows]]))
        ok = dists <= max_dist
        out[rows[ok]] = qmat[nn[ok]]
    return out


def _compute_local_obs_climatology_threshold(config, data):
    """
    Compute a per-row threshold from locally produced obs climatology files.

    Config keys (under threshold.local_obs_climatology):
      path            : directory containing the clim_* files
      parameter       : e.g. 'tp'
      window_days     : aggregation window in days (1 for tp24)
      n_years         : number of years in climatology (e.g. 20)
      first_year      : first year of climatology period (e.g. 2005)
      last_year       : last year of climatology period (e.g. 2024)
      min_availability_pct : minimum data availability % used when generating files (e.g. 65)
      percentile      : which percentile to use as threshold (e.g. 99)
      max_match_dist  : max lat/lon distance (degrees) for station matching (default 0.1)

    Station matching is done by nearest lat/lon (within max_match_dist) because the
    parquet pipeline uses internal sequential station IDs (e.g. 'S168') while the
    climatology files use WMO station IDs. Stations with no nearby clim entry get NaN.

    The data DataFrame must have:
      - 'station_id' column
      - 'lat' and 'lon' columns
      - 'date' column (YYYYMMDD string)

    Returns a pd.Series aligned to data.index with per-row thresholds.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("scipy is required for local_obs_climatology (lat/lon matching)")

    cfg = config['threshold']['local_obs_climatology']
    clim_dir     = cfg['path']
    param        = cfg.get('parameter', 'tp')
    window_days  = cfg.get('window_days', 1)
    n_years      = cfg.get('n_years', 20)
    first_year   = str(cfg.get('first_year', 2005))
    last_year    = str(cfg.get('last_year', 2024))
    min_avail    = int(cfg.get('min_availability_pct', 65))
    _pct_raw     = cfg.get('percentile', 99)
    percentile   = float(_pct_raw)
    max_dist     = float(cfg.get('max_match_dist', 0.1))
    # Build column key: integer percentiles → 'q99', fractional → 'q99p5'
    if percentile == int(percentile):
        quant_col = f'q{int(percentile)}'
    else:
        quant_col = f'q{percentile}'.replace('.', 'p')

    months = _valid_months(data)

    threshold_vals = np.full(len(data), np.nan)
    clim_cache = {}
    missing_months = set()

    for month in sorted(months.unique()):
        row_mask = (months == month).values
        if month not in clim_cache:
            try:
                df_clim, _ = _load_clim_file_for_month(
                    clim_dir, param, window_days, month,
                    n_years, first_year, last_year, min_avail
                )
                # Build a KD-tree over clim stations (lat/lon)
                clim_lats = df_clim['latitude'].astype(float).values
                clim_lons = df_clim['longitude'].astype(float).values
                clim_tree = cKDTree(np.column_stack([clim_lats, clim_lons]))
                clim_cache[month] = (df_clim, clim_tree)
            except FileNotFoundError as e:
                missing_months.add(month)
                print(f"  WARNING: {e}")
                continue

        df_clim, clim_tree = clim_cache[month]

        if quant_col not in df_clim.columns:
            print(f"  WARNING: column '{quant_col}' not in climatology file (month {month:02d})")
            continue

        # For each row in this month, find the threshold via nearest clim station.
        # NOTE: station_id in the parquet is a per-date row index, NOT a persistent
        # station identifier, so it cannot be used to deduplicate lat/lon lookups.
        # We use the actual per-row lat/lon directly.
        row_indices = np.where(row_mask)[0]
        row_lats    = data['lat'].iloc[row_indices].values
        row_lons    = data['lon'].iloc[row_indices].values

        dists, nn_idxs = clim_tree.query(np.column_stack([row_lats, row_lons]))

        # Map distance → threshold; set NaN where too far
        row_thresholds = np.where(
            dists <= max_dist,
            df_clim[quant_col].values[nn_idxs],
            np.nan
        )

        threshold_vals[row_indices] = row_thresholds

    # Round the thresholds to float32 precision (kept as float64). Observations,
    # forecasts and ensemble members are stored as float32, while the climatology
    # text files are read as float64; in mixed precision an exact tie such as
    # obs = T = -4.1 compares as -4.0999999 > -4.1, so whether it counts as an
    # event depended on rounding. After this rounding a tie compares exactly
    # (>= / <= count it as an event) in every scoring path (det_scores, ens_scores).
    threshold_vals = threshold_vals.astype(np.float32).astype(np.float64)
    result = pd.Series(threshold_vals, index=data.index)

    n_total   = len(data)
    n_matched = result.notna().sum()
    unique_months = sorted(months.unique())
    print(f"\n  Local obs climatology: p{percentile} from {param} clim files")
    print(f"  Clim dir:   {clim_dir}")
    print(f"  Window:     {window_days} day(s),  period: {first_year}–{last_year}")
    print(f"  Matching:   lat/lon nearest-neighbour, max dist {max_dist}°")
    print(f"  Months in data: {[f'{m:02d}' for m in unique_months]}")
    if missing_months:
        print(f"  WARNING: no clim files for months: {sorted(missing_months)}")
    print(f"  Rows matched: {n_matched}/{n_total}  ({100*n_matched/n_total:.1f}%)")
    n_unmatched_stns = result.isna().groupby(data['station_id']).all().sum()
    print(f"  Stations with no clim match: {n_unmatched_stns}")

    valid = threshold_vals[~np.isnan(threshold_vals)]
    if len(valid):
        print(f"  Threshold stats — mean: {np.mean(valid):.2f},  median: {np.median(valid):.2f}")

    return result


def _seeps_params_from_quantiles(qmat, dry_threshold=0.2):
    """Per-station SEEPS climatology from a (n_stations, 101) matrix of the
    climatological quantiles q0..q100 of 24 h precipitation.

    p1  = P(obs <= dry_threshold), interpolated linearly between percentiles;
    tlh = light/heavy boundary, the climatological quantile at (2 + p1)/3,
          so that wet days split 2:1 into light and heavy (Rodwell et al. 2010).
    Returns (p1, tlh); NaN where the quantiles are incomplete or tlh <= dry_threshold.
    """
    n = qmat.shape[0]
    p1 = np.full(n, np.nan)
    tlh = np.full(n, np.nan)
    pct = np.arange(qmat.shape[1], dtype=float)
    for i in range(n):
        q = qmat[i]
        if np.isnan(q).any():
            continue
        dry = q <= dry_threshold + 1e-6
        if not dry.any():
            p = 0.0
        elif dry.all():
            p = 1.0
        else:
            k = int(np.where(dry)[0].max())
            lo, hi = q[k], q[k + 1]
            frac = (dry_threshold - lo) / (hi - lo) if hi > lo else 0.0
            p = (k + min(max(frac, 0.0), 1.0)) / 100.0
        t = float(np.interp(100.0 * (2.0 + p) / 3.0, pct, q))
        p1[i] = p
        if t > dry_threshold:
            tlh[i] = t
    return p1, tlh


def compute_seeps_climatology(config, data):
    """Per-row SEEPS climatology (dry probability p1 and light/heavy boundary)
    from the local observed climatology files (same files, month selection by
    VALID date and lat/lon station matching as _compute_local_obs_climatology_threshold).

    Settings are read from scores.seeps (path, parameter, window_days, n_years,
    first_year, last_year, min_availability_pct, max_match_dist, dry_threshold),
    falling back to threshold.local_obs_climatology for the file settings.
    Returns (p1, tlh) as pd.Series aligned to data.index (NaN where unmatched).
    """
    from scipy.spatial import cKDTree

    base = dict(config.get('threshold', {}).get('local_obs_climatology', {}) or {})
    base.update(config.get('scores', {}).get('seeps', {}) or {})
    clim_dir    = base.get('path', './obs_clim_local')
    param       = base.get('parameter', 'tp')
    window_days = base.get('window_days', 1)
    n_years     = base.get('n_years', 20)
    first_year  = str(base.get('first_year', 2005))
    last_year   = str(base.get('last_year', 2024))
    min_avail   = int(base.get('min_availability_pct', 65))
    max_dist    = float(base.get('max_match_dist', 0.1))
    dry_thr     = float(base.get('dry_threshold', 0.2))

    init = pd.to_datetime(data['date'].astype(str), format='%Y%m%d')
    months = (init + pd.to_timedelta(data['step'], unit='h')).dt.month
    p1_vals = np.full(len(data), np.nan)
    tlh_vals = np.full(len(data), np.nan)
    qcols = [f'q{k}' for k in range(101)]
    for month in sorted(months.unique()):
        rows = np.where((months == month).values)[0]
        try:
            df_clim, _ = _load_clim_file_for_month(clim_dir, param, window_days, month,
                                                   n_years, first_year, last_year, min_avail)
        except FileNotFoundError as e:
            print(f"  WARNING (SEEPS clim): {e}")
            continue
        p1_st, tlh_st = _seeps_params_from_quantiles(df_clim[qcols].values.astype(float), dry_thr)
        tree = cKDTree(np.column_stack([df_clim['latitude'].astype(float).values,
                                        df_clim['longitude'].astype(float).values]))
        dists, nn = tree.query(np.column_stack([data['lat'].iloc[rows].values,
                                                data['lon'].iloc[rows].values]))
        near = dists <= max_dist
        p1_vals[rows] = np.where(near, p1_st[nn], np.nan)
        tlh_vals[rows] = np.where(near, tlh_st[nn], np.nan)

    p1 = pd.Series(p1_vals, index=data.index)
    tlh = pd.Series(tlh_vals, index=data.index)
    ok = p1.notna() & tlh.notna()
    stable = ok & p1.between(0.1, 0.85)
    print(f"\n  SEEPS climatology: {param} clim files {first_year}–{last_year} ({clim_dir}), dry <= {dry_thr} mm")
    print(f"  Rows with clim: {ok.sum()}/{len(data)} ({100 * ok.mean():.1f}%), "
          f"within p1 stability range [0.1, 0.85]: {stable.sum()} ({100 * stable.mean():.1f}%)")
    if ok.any():
        print(f"  p1 median {p1[ok].median():.2f}, light/heavy boundary median {tlh[ok].median():.1f} mm")
    return p1, tlh
