"""
STEP 6 (ENSEMBLE): CALCULATE ENSEMBLE VERIFICATION SCORES
===========================================================
Scores for ensemble forecasts using the 'scores' library:
  - CRPS (Continuous Ranked Probability Score, fair method)
  - fCRPS (alias for fair CRPS, same as CRPS)
  - twCRPS (threshold-weighted CRPS for extremes, fair method)
  - Brier Score (for ensemble)
  - Quantile Score (at ensemble quantiles)
  - tw Quantile Score (threshold-weighted quantile score)
  - Diagonal Score (observation-climatology-based, following VTB/Quaver methodology)
  - Ensemble Mean Bias, MAE, RMSE, Spread

Uses xarray DataArrays as required by the 'scores' library.
"""

import numpy as np
import pandas as pd
import xarray as xr
from scores.probability import crps_for_ensemble
from scores.continuous import (
    tw_quantile_score,
)

import bootstrap


def _get_member_columns(df, prefix):
    """Get sorted list of member column names for a model prefix (e.g. 'fc1_member_')."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    cols.sort(key=lambda c: int(c.split('_')[-1]))
    return cols


def _threshold_vector(threshold, reference):
    """Threshold as one float64 value per row of `reference` (the observations).

    Rounded to the precision of the data: observations and members are stored as float32, and
    float32(0.7) < 0.7, so an observation equal to the threshold would otherwise not count as an
    event. With this rounding such ties are events (>= / <=) in every score.
    """
    reference = np.asarray(reference)
    thr = np.asarray(threshold, dtype=np.float64)
    if reference.dtype == np.float32:
        thr = thr.astype(np.float32).astype(np.float64)
    return np.full(len(reference), float(thr)) if thr.ndim == 0 else thr


def _df_to_xarray(df, member_cols):
    """Convert DataFrame member columns + obs to xarray DataArrays.
    
    Returns:
        fcst: DataArray with dims (sample, ensemble)
        obs: DataArray with dim (sample,)
    """
    fcst_vals = df[member_cols].values  # shape: (n_samples, n_members)
    obs_vals = df['obs_value'].values   # shape: (n_samples,)
    
    fcst = xr.DataArray(fcst_vals, dims=['sample', 'ensemble'])
    obs = xr.DataArray(obs_vals, dims=['sample'])
    return fcst, obs


def _fair_crps_per_case(fcst_np, obs_np):
    """Fair CRPS per case: E|X - y| - E|X - X'| / 2 with the M(M-1) pair count."""
    m = fcst_np.shape[1]
    term1 = np.mean(np.abs(fcst_np - obs_np[:, None]), axis=1)
    s = np.sort(fcst_np, axis=1)
    w = 2 * np.arange(m) - m + 1
    return term1 - (s * w[None, :]).sum(axis=1) / (m * (m - 1))


def _in_chunks(func, *arrays, chunk=100_000):
    """Per-case results of func(*arrays) computed in chunks of rows, to limit the memory."""
    n = len(arrays[0])
    if n <= chunk:
        return func(*arrays)
    return np.concatenate([func(*(a[i:i + chunk] for a in arrays)) for i in range(0, n, chunk)])


def _quantile_crps_per_case(qmat, obs_np, chunk=50_000):
    """CRPS of a distribution given by equally spaced quantiles (one row per case).

    The quantiles (e.g. climatological percentiles q1..q99) are a fixed description
    of a distribution, not a random sample, so the plain ensemble CRPS
    E|X - y| - E|X - X'| / 2 with the M^2 pair count is used (no fair correction).
    Rows with any missing quantile or a missing observation give NaN.
    """
    out = np.full(len(obs_np), np.nan)
    for a in range(0, len(obs_np), chunk):
        q = np.asarray(qmat[a:a + chunk], dtype=float)
        y = np.asarray(obs_np[a:a + chunk], dtype=float)
        ok = np.isfinite(y) & np.isfinite(q).all(axis=1)
        if not ok.any():
            continue
        q, y = q[ok], y[ok]
        m = q.shape[1]
        term1 = np.mean(np.abs(q - y[:, None]), axis=1)
        s = np.sort(q, axis=1)
        w = 2 * np.arange(m) - m + 1
        out[a:a + chunk][ok] = term1 - (s * w[None, :]).sum(axis=1) / (m * m)
    return out


def add_climatology_reference(config, df, event_type):
    """Attach the climatological references for BSS and CRPSS as per-row columns.

    Follows the Quaver skill-score definition SS = 1 - mean(score_fc) / mean(score_clim),
    where the reference is a climatological forecast scored on the same cases:
      _bss_pclim : climatological probability of the event, 1 - p/100 ('above') or
                   p/100 ('below') for a threshold at percentile p of the climatology
                   (Quaver: 0.01 for p99 events). Set for percentile-based thresholds.
      _crps_clim : CRPS of the station-month climatological distribution (percentiles
                   q1..q99 of the local_obs_climatology files, same station match as
                   the threshold) against the observation. Set for local_obs_climatology.
    Quaver's default reference is the ERA5 daily climate (class=ea, stream=dacl), which
    has only instantaneous 6-hourly 2t/2d/10si/msl/tcc and no tp, daily max/min or
    daily-mean fields, so the station observation climatology is used instead.
    Without these columns BSS/CRPSS fall back to the verification-sample climatology.
    Modifies df in place and returns it.
    """
    thr = config.get('threshold', {})
    method = thr.get('method', 'fixed')
    if method in ('local_obs_climatology', 'dataset_climatology', 'station_climatology'):
        pct = thr.get(method, {}).get('percentile')
        if pct is not None:
            df['_bss_pclim'] = _bss_clim_freq(pct, event_type)
    if method == 'local_obs_climatology' and len(df):
        import threshold as _thr
        qmat = _thr.local_clim_quantiles(config, df)
        df['_crps_clim'] = _quantile_crps_per_case(qmat, df['obs_value'].to_numpy(dtype=float))
    return df


def _skill_ratio_terms(score_name, df, member_cols1, member_cols2, thr_np, event_type):
    """Per-case (score_fc1, score_fc2, score_ref) for BSS / CRPSS, or None.

    Both skill scores are 1 - mean(score) / mean(ref) over the same cases, so the
    model difference SS2 - SS1 = (mean(s1) - mean(s2)) / mean(ref).
    """
    obs = df['obs_value'].to_numpy(dtype=float)
    fc1 = df[member_cols1].to_numpy()
    fc2 = df[member_cols2].to_numpy()
    if score_name == 'BSS':
        if event_type == 'above':
            o = (obs >= thr_np).astype(float)
            p1 = (fc1 >= thr_np[:, None]).mean(axis=1); p2 = (fc2 >= thr_np[:, None]).mean(axis=1)
        else:
            o = (obs <= thr_np).astype(float)
            p1 = (fc1 <= thr_np[:, None]).mean(axis=1); p2 = (fc2 <= thr_np[:, None]).mean(axis=1)
        pc = (float(df['_bss_pclim'].iloc[0]) if '_bss_pclim' in df.columns
              else float(np.mean(o)))
        return (_fair_brier_per_case(p1, o, fc1.shape[1]),
                _fair_brier_per_case(p2, o, fc2.shape[1]), (pc - o) ** 2)
    if score_name == 'CRPSS' and '_crps_clim' in df.columns:
        ref = df['_crps_clim'].to_numpy(dtype=float)
        ok = np.isfinite(ref)
        return (_in_chunks(_fair_crps_per_case, fc1[ok], obs[ok]),
                _in_chunks(_fair_crps_per_case, fc2[ok], obs[ok]), ref[ok])
    return None


def _fair_crps_numpy(fcst_np, obs_np):
    """Fair (bias-corrected) CRPS computed via numpy, for per-sample threshold support.

    Implements: fCRPS = E|X - y| - (1/2) E|X - X'|
    using the sorted-array trick for efficient pairwise computation.

    Args:
        fcst_np: (n_samples, n_members) ensemble forecasts (after chaining transform)
        obs_np:  (n_samples,) observations (after chaining transform)
    Returns:
        float: mean fair CRPS across samples
    """
    n_members = fcst_np.shape[1]
    # Term 1: mean |member - obs| per sample
    term1 = np.mean(np.abs(fcst_np - obs_np[:, None]), axis=1)
    # Term 2: fair pairwise correction via sorted-array trick
    # sum_{i<j} |x_i - x_j| = sum_k (2k - M + 1) * x_{(k)}  (0-indexed k)
    fcst_sorted = np.sort(fcst_np, axis=1)
    weights = 2 * np.arange(n_members) - n_members + 1  # shape (n_members,)
    pairwise_sum = np.sum(fcst_sorted * weights[None, :], axis=1)  # per sample
    term2 = pairwise_sum / (n_members * (n_members - 1))  # = E|X - X'| / 2
    return float(np.mean(term1 - term2))


def _spread_error_terms(fcst_np, obs_np):
    """(mean unbiased member variance, MSE of the ensemble mean, M) over the given cases."""
    fcst_np = np.asarray(fcst_np, dtype=float)
    obs_np = np.asarray(obs_np, dtype=float)
    var = float(np.nanmean(np.nanvar(fcst_np, ddof=1, axis=1)))
    mse = float(np.nanmean((np.nanmean(fcst_np, axis=1) - obs_np) ** 2))
    return var, mse, fcst_np.shape[1]


def _spread_skill_ratio(fcst_np, obs_np):
    """Size-corrected spread-skill ratio: sqrt((M+1)/M) * spread / RMSE(ens mean).

    spread = sqrt(mean unbiased variance). For a statistically consistent M-member
    ensemble E[MSE] = (1 + 1/M) sigma^2 (Leutbecher 2009, eq. 1; Fortin et al. 2014),
    so the factor makes a perfect ensemble score 1 whatever its size.
    < 1 under-dispersive, > 1 over-dispersive.
    """
    var, mse, m = _spread_error_terms(fcst_np, obs_np)
    if not np.isfinite(mse) or mse <= 1e-20:
        return np.nan
    return float(np.sqrt((m + 1.0) / m) * np.sqrt(var) / np.sqrt(mse))


def _ens_mean_rmse_fair(fcst_np, obs_np):
    """RMSE of the ensemble mean corrected to infinite ensemble size: sqrt(MSE - s^2/M).

    The finite-ensemble mean adds sigma^2/M to the expected squared error; subtracting
    the unbiased estimate s^2/M (Leutbecher & Palmer 2008) gives the error expected from
    the underlying distribution mean, so ensembles of different size are comparable.
    """
    var, mse, m = _spread_error_terms(fcst_np, obs_np)
    if not np.isfinite(mse):
        return np.nan
    return float(np.sqrt(max(mse - var / m, 0.0)))


def _fair_brier_per_case(p_hat, o_ev, n_members):
    """Fair Brier score per case (Ferro 2014): (p̂ - o)² - p̂(1 - p̂) / (M - 1).

    Removes the finite-ensemble sampling penalty, so the expected score is that of
    the underlying probability (an infinite ensemble). Equivalent to the probability
    that two distinct members both disagree with the observation; never negative.
    Matches scores.brier_score_for_ensemble(fair_correction=True).
    """
    bs = (p_hat - o_ev) ** 2
    if n_members > 1:
        bs = bs - p_hat * (1.0 - p_hat) / (n_members - 1)
    return bs


def _sample_climatology_crps(obs_np):
    """Mean CRPS of the sample-climatology forecast against the same observations.

    The climatological forecast is the empirical distribution of the pooled observations
    {y_j}. Its mean CRPS over those observations has the closed form 0.5 * GMD, where GMD
    is the Gini mean difference (mean |y_i - y_j| over all ordered pairs). Computed in
    O(n log n) with the sorted-array identity, so it is cheap even for ~1e5 obs.
    This is the standard climatological reference for CRPSS (CRPSS = 1 - CRPS_fc/CRPS_clim).
    """
    y = np.asarray(obs_np, dtype=float)
    y = np.sort(y[~np.isnan(y)])
    n = y.size
    if n < 2:
        return np.nan
    k = np.arange(n)
    gmd_full = 2.0 * np.sum((2 * k - n + 1) * y) / (n * n)  # mean |y_i - y_j| over all pairs
    return 0.5 * gmd_full


def _brier_reliability(p_hat, o_ev, n_bins=10):
    """Reliability component of the Brier score (Murphy 1973 decomposition).

    REL = (1/N) Σ_k n_k (p_k - ō_k)^2 over probability bins, where p_k is the mean forecast
    probability in bin k and ō_k the observed event frequency in that bin. Lower is better
    (0 = perfectly reliable). Range [0, 1]. A pure calibration measure — complements the
    threshold-weighted accuracy scores, which do not isolate reliability.
    """
    p = np.asarray(p_hat, dtype=float)
    o = np.asarray(o_ev, dtype=float)
    m = ~(np.isnan(p) | np.isnan(o))
    p, o = p[m], o[m]
    N = p.size
    if N == 0:
        return np.nan
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rel = 0.0
    for k in range(n_bins):
        sel = idx == k
        nk = int(sel.sum())
        if nk > 0:
            rel += nk * (p[sel].mean() - o[sel].mean()) ** 2
    return rel / N


def calculate_twcrps_components(fcst_np, obs_np, thr, event_type):
    """Decompose the fair threshold-weighted CRPS into hit / miss / false-alarm
    contributions plus an accuracy/spread split.

    The three category contributions sum exactly to twCRPS (the same way the
    deterministic twMAE splits into hits/misses/FA):
      - misses : underforecast of observed extremes (obs beyond T; ensemble
                 probability mass falls short of the observation).
      - hits   : residual cost at observed extremes from ensemble mass on the
                 far side of the observation (event captured, magnitude imperfect).
      - FA     : false alarms (obs not extreme; ensemble puts tail probability
                 beyond the threshold).

    The accuracy/spread split follows the kernel form of the fair CRPS:
      twCRPS  = accuracy - spread
      accuracy = mean_i (1/M) Σ_m |v(x_m) - v(y)|          (ensemble-mean placement)
      spread   = mean_i (1/(2M(M-1))) ΣΣ |v(x_m) - v(x_m')|  (fair dispersion term)
    with the chaining function v(u) = max(u, T) for the upper tail (min for lower).

    Derivation of the category split uses the integral form
      twCRPS_i = ∫_T^∞ [F_i(z) - 1{y_i ≤ z}]² dz
    split at the observation y_i, with the fair correction -1/(M-1) ∫ F(1-F) dz
    distributed over the same z-domain pieces so the sum stays exact.

    Accepts a per-row (numpy array) or scalar threshold. The lower tail is handled
    by reflecting the problem (x → -x) and reusing the upper-tail logic.
    """
    keys = ('twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
            'twCRPS_accuracy', 'twCRPS_spread')
    nan_result = {k: np.nan for k in keys}

    fcst_np = np.asarray(fcst_np, dtype=float)
    obs_np = np.asarray(obs_np, dtype=float)
    if fcst_np.ndim != 2 or fcst_np.shape[0] == 0 or fcst_np.shape[1] < 2:
        return nan_result

    T = np.asarray(thr, dtype=float)
    if T.ndim == 0:
        T = np.full(fcst_np.shape[0], float(T))

    valid = (~np.isnan(obs_np)) & (~np.isnan(T)) & (~np.isnan(fcst_np).any(axis=1))
    if not valid.any():
        return nan_result
    fc = fcst_np[valid]
    y = obs_np[valid]
    Tv = T[valid]

    # Reflect the lower tail so the upper-tail formulas apply unchanged.
    if event_type == 'below':
        fc = -fc
        y = -y
        Tv = -Tv

    n, M = fc.shape
    S = np.sort(fc, axis=1)  # ascending members, (n, M)

    # Segment j (j=0..M) carries F = j/M on (S_{j-1}, S_j), with S_{-1}=-inf and
    # the final segment capped at max(last member, y) so an obs beyond all members
    # still contributes its full undershoot to the miss term.
    lo = np.concatenate([np.full((n, 1), -np.inf), S], axis=1)   # (n, M+1)
    hi = np.concatenate([S, np.empty((n, 1))], axis=1)           # (n, M+1)
    hi[:, -1] = np.maximum(S[:, -1], y)
    p = (np.arange(M + 1) / M)[None, :]                          # (1, M+1)

    Tc = Tv[:, None]
    yc = y[:, None]
    a = np.maximum(lo, Tc)                       # clip integration domain to z >= T
    b = np.maximum(hi, Tc)
    below_len = np.clip(np.minimum(b, yc) - a, 0.0, None)   # z in [T, y)  -> F²
    above_len = np.clip(b - np.maximum(a, yc), 0.0, None)   # z in [y, ∞)  -> (1-F)²

    # Biased empirical-CDF integrand minus the fair correction (both split by domain).
    p2 = p ** 2
    omp2 = (1.0 - p) ** 2
    pfree = p * (1.0 - p)
    miss_piece = (p2 * below_len).sum(1) - (pfree * below_len).sum(1) / (M - 1)
    far_piece = (omp2 * above_len).sum(1) - (pfree * above_len).sum(1) / (M - 1)

    extreme = y >= Tv
    misses = miss_piece                          # already ~0 when obs is not extreme
    hits = np.where(extreme, far_piece, 0.0)
    fa = np.where(~extreme, far_piece, 0.0)

    # Accuracy / spread split from the kernel form of the fair CRPS.
    v_fc = np.maximum(fc, Tc)
    v_y = np.maximum(y, Tv)
    accuracy = np.abs(v_fc - v_y[:, None]).mean(axis=1)
    vs = np.sort(v_fc, axis=1)
    w = 2 * np.arange(M) - M + 1
    spread = (vs * w[None, :]).sum(axis=1) / (M * (M - 1))

    return {
        'twCRPS_hits': float(np.mean(hits)),
        'twCRPS_misses': float(np.mean(misses)),
        'twCRPS_FA': float(np.mean(fa)),
        'twCRPS_accuracy': float(np.mean(accuracy)),
        'twCRPS_spread': float(np.mean(spread)),
    }


def _bss_clim_freq(percentile, event_type):
    """Climatological event frequency from threshold percentile definition.

    Since T_i = p{percentile} of the station obs climatology, by definition
    the long-run exceedance rate is percentile/100 for below events and
    (100 - percentile)/100 for above events.
    Quaver's BSS reference has the same form (the climatological probability of
    the event, 0.01 for p99), with the event defined on its own climatology.
    """
    if percentile is None:
        return None
    p = float(percentile) / 100.0
    return p if event_type == 'below' else (1.0 - p)


# Quantile levels α for the threshold-weighted quantile score (Taggart 2022, QJRMS).
# Two different things enter the score and must not be confused:
#   - T (weighting threshold) = station climatological percentile from the obs
#     climatology files (integer columns q0..q100 only; never extrapolated).
#   - α = level of the quantile taken from each day's ENSEMBLE distribution, not a
#     climatological percentile.
# With M members the empirical ensemble quantile is only resolved up to about
# α = M/(M+1) (≈ 0.98 for M = 50). Higher levels (0.99, 0.995, 0.999 — the default
# until 2026-12-07) all fall between the two largest members, so for 50 members they
# are nearly the same statistic (the ensemble maximum): twQS then only measures how
# far the observation exceeds the whole ensemble, over-forecasts get weight 1 - α,
# and the score depends on ensemble size (a perfect 50-member ensemble scores ~3x
# worse at α = 0.999 than its true quantile). The defaults below lie inside the
# resolvable range, so the three levels are distinct statistics.
# twCRPS = 2 ∫ twQS_α dα integrates all α levels, so twQS at fixed α is one slice
# of the twCRPS integrand, not an alternative estimate of the same quantity.
# Override per config with scores.tw_qs_alphas.
_TW_QS_ALPHAS = {
    'above': [0.90, 0.95, 0.98],
    'below': [0.10, 0.05, 0.02],
}


def _alpha_label(alpha):
    """Format alpha as a column-name suffix, e.g. 0.99 → 'q099', 0.995 → 'q0995'.

    Alphas that are exact multiples of 0.01 keep the legacy 3-digit code (q090,
    q099, q001, ...) so existing configs/results are unaffected. Finer alphas
    (e.g. 0.995, 0.999, 0.005, 0.001) get a 4-digit code that cannot collide
    with any 2-decimal code (different digit count).
    """
    per_mille = int(round(alpha * 1000))
    if per_mille % 10 == 0:
        return f"q{per_mille // 10:03d}"
    return f"q{per_mille:04d}"


def _alpha_from_label(label):
    """Parse alpha from a label string, e.g. 'q099' → 0.99, 'q0995' → 0.995."""
    digits = label[1:]
    return int(digits) / 100.0 if len(digits) == 3 else int(digits) / 1000.0


def calculate_ensemble_scores(df, threshold, event_type, selected_scores, model_prefix,
                               extreme_only_basic=False, tw_qs_alphas=None):
    """Calculate ensemble verification scores for one model.
    
    Args:
        df: DataFrame with member columns (e.g. fc1_member_0, fc1_member_1, ...)
        threshold: float or numpy array (per-row, aligned to df), extreme event threshold.
            When a numpy array is supplied (local_obs_climatology), it is used for binary
            masks; the mean is used for library score functions that require a scalar.
        event_type: 'above' or 'below'
        selected_scores: list of score names to compute
        model_prefix: 'fc1' or 'fc2'
        extreme_only_basic: if True, bias/MAE/RMSE/spread are computed only on
            cases where the observation exceeds (or falls below) the threshold
            (conditional verification). Default False uses all valid samples.
    
    Returns:
        dict of {score_name: value}
    """
    member_cols = _get_member_columns(df, f'{model_prefix}_member_')
    if not member_cols:
        return {}
    
    # Drop rows with any NaN in members or obs
    valid_cols = member_cols + ['obs_value']
    valid_mask = df[valid_cols].notna().all(axis=1)
    df_clean = df.loc[valid_mask]
    
    if len(df_clean) < 10:
        return {'n_samples': len(df_clean)}
    
    fcst, obs = _df_to_xarray(df_clean, member_cols)
    result = {'n_samples': len(df_clean)}

    # One threshold per row: the _obs_threshold column if present, otherwise `threshold`
    if '_obs_threshold' in df_clean.columns:
        thr_arr = _threshold_vector(df_clean['_obs_threshold'].values, obs.values)
    elif isinstance(threshold, np.ndarray):
        thr_arr = _threshold_vector(threshold[valid_mask.values] if len(threshold) == len(df) else threshold,
                                    obs.values)
    else:
        thr_arr = _threshold_vector(threshold, obs.values)

    def _event(values):
        """Event (values beyond the threshold, ties included) for observations or members."""
        t = thr_arr[:, None] if values.ndim == 2 else thr_arr
        return (values >= t) if event_type == 'above' else (values <= t)

    def _exceeds(obs_vals):
        return _event(obs_vals)
    
    # For basic stats, optionally restrict to extreme cases (obs exceeds threshold)
    if extreme_only_basic:
        extreme_mask = _exceeds(df_clean['obs_value'].values)
        df_extreme = df_clean.loc[df_clean.index[extreme_mask]]
        if len(df_extreme) >= 5:
            fcst_ext, obs_ext = _df_to_xarray(df_extreme, member_cols)
        else:
            fcst_ext, obs_ext = None, None
    else:
        fcst_ext, obs_ext = fcst, obs
    
    # Ensemble mean for basic stats
    if fcst_ext is not None:
        ens_mean_ext = fcst_ext.mean(dim='ensemble')
    
    # Basic continuous scores on ensemble mean (conditioned on extremes if requested)
    if 'ens_mean_bias' in selected_scores:
        result['ens_mean_bias'] = float((ens_mean_ext - obs_ext).mean()) if fcst_ext is not None else np.nan
    
    if 'ens_mean_mae' in selected_scores:
        result['ens_mean_mae'] = float(np.abs(ens_mean_ext - obs_ext).mean()) if fcst_ext is not None else np.nan
    
    if 'ens_mean_rmse' in selected_scores:
        result['ens_mean_rmse'] = float(np.sqrt(((ens_mean_ext - obs_ext) ** 2).mean())) if fcst_ext is not None else np.nan
    
    # Ensemble spread, standard definition (Leutbecher & Palmer 2008; Fortin et al. 2014):
    # sqrt of the case-averaged UNBIASED member variance (ddof=1). Averaging variances
    # (not standard deviations) makes it directly comparable with ens_mean_rmse.
    if 'ens_spread' in selected_scores:
        result['ens_spread'] = (float(np.sqrt(fcst_ext.var(dim='ensemble', ddof=1).mean()))
                                if fcst_ext is not None else np.nan)

    # Same cases as ens_spread / ens_mean_rmse (all cases unless extreme_only_basic).
    if 'spread_skill_ratio' in selected_scores:
        result['spread_skill_ratio'] = (_spread_skill_ratio(fcst_ext.values, obs_ext.values)
                                        if fcst_ext is not None else np.nan)
    if 'ens_mean_rmse_fair' in selected_scores:
        result['ens_mean_rmse_fair'] = (_ens_mean_rmse_fair(fcst_ext.values, obs_ext.values)
                                        if fcst_ext is not None else np.nan)

    # Extreme spread-skill ratio: size-corrected spread / RMSE on cases where the
    # OBSERVATION crosses the threshold. Conditioning on the observation selects
    # cases with large ensemble-mean errors, so R < 1 even for a perfectly reliable
    # ensemble (synthetic test, 50 members, obs >= p99: R ≈ 0.59; conditioning on
    # the ensemble mean instead gives R ≈ 1.0). Use it only to compare models on the
    # same cases (higher = closer to adequate spread); R < 1 alone does not prove
    # under-dispersion.
    if 'extreme_spread_skill_ratio' in selected_scores:
        tw_mask = _exceeds(df_clean['obs_value'].values)
        df_tw = df_clean.loc[df_clean.index[tw_mask]]
        if len(df_tw) >= 5:
            tw_fcst_np = df_tw[member_cols].values  # (n_extreme, n_members)
            tw_obs_np = df_tw['obs_value'].values
            # Size-corrected spread-skill ratio sqrt((M+1)/M)*spread/RMSE on extreme cases.
            result['extreme_spread_skill_ratio'] = _spread_skill_ratio(tw_fcst_np, tw_obs_np)
        else:
            result['extreme_spread_skill_ratio'] = np.nan

    # Count-based hit / miss / false-alarm fractions — NO magnitude weighting,
    # purely "how many cases fall in each category" (complements the
    # magnitude-weighted twCRPS_hits/misses/FA decomposition above). The
    # ensemble MEAN is used as the single representative forecast value
    # (same basis as ens_mean_bias/mae/rmse) to get a binary "extreme
    # predicted?" decision, compared against the binary observed outcome.
    # Reported as % of the total sample (hit%+miss%+FA%+correct-negative% = 100%).
    if ('count_hits_pct' in selected_scores or 'count_misses_pct' in selected_scores
            or 'count_FA_pct' in selected_scores):
        obs_np_cnt = df_clean['obs_value'].values
        fc_mean_np = fcst.mean(dim='ensemble').values
        obs_event = _exceeds(obs_np_cnt)
        fc_event = _event(fc_mean_np)
        result['count_hits_pct'] = float(np.mean(obs_event & fc_event)) * 100
        result['count_misses_pct'] = float(np.mean(obs_event & ~fc_event)) * 100
        result['count_FA_pct'] = float(np.mean(~obs_event & fc_event)) * 100

    # CRPS (fair method — equivalent to Quaver's fcrps)
    if 'CRPS' in selected_scores or 'fCRPS' in selected_scores:
        try:
            crps_val = crps_for_ensemble(
                fcst, obs,
                ensemble_member_dim='ensemble',
                method='fair',
            )
            if 'CRPS' in selected_scores:
                result['CRPS'] = float(crps_val)
            if 'fCRPS' in selected_scores:
                result['fCRPS'] = float(crps_val)
        except Exception as e:
            print(f"    CRPS error: {e}")
            if 'CRPS' in selected_scores:
                result['CRPS'] = np.nan
            if 'fCRPS' in selected_scores:
                result['fCRPS'] = np.nan
    
    # Threshold-weighted CRPS for extremes.
    # Uses the chaining function v(x) = max(x, T) for the upper tail
    # (min for lower), which is mathematically equivalent to indicator weighting:
    # w(x) = 1 for x >= T, w(x) = 0 otherwise. This is a proper score.
    # The chaining function is applied row by row, followed by the fair CRPS.
    if 'twCRPS' in selected_scores:
        try:
            chain = np.maximum if event_type == 'above' else np.minimum
            twcrps_val = np.mean(_in_chunks(
                lambda f, o, t: _fair_crps_per_case(chain(f, t[:, None]), chain(o, t)),
                fcst.values, obs.values, thr_arr))
            result['twCRPS'] = float(twcrps_val)
        except Exception as e:
            print(f"    twCRPS error: {e}")
            result['twCRPS'] = np.nan

        # Decompose twCRPS into hit / miss / FA contributions + accuracy/spread
        # split (diagnostic heatmaps, mirroring the deterministic twMAE breakdown).
        try:
            result.update(calculate_twcrps_components(fcst.values, obs.values, thr_arr, event_type))
        except Exception as e:
            print(f"    twCRPS components error: {e}")
            result.update({k: np.nan for k in (
                'twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
                'twCRPS_accuracy', 'twCRPS_spread')})
    
    # Fair Brier score of the event "beyond the threshold, ties included", the same event as
    # in n_exceedances, in the BSS reference and in the bootstrap.
    if 'Brier' in selected_scores or 'BSS' in selected_scores:
        brier_val = float(np.mean(_fair_brier_per_case(
            _event(fcst.values).mean(axis=1), _event(obs.values).astype(float), fcst.shape[1])))
        if 'Brier' in selected_scores:
            result['Brier'] = brier_val
    
    # Brier Skill Score: BSS = 1 - BS / BS_ref (Quaver definition).
    # BS_ref = mean((p_clim - o)^2): the Brier score of the climatological probability
    # of the event (column _bss_pclim, 0.01 for p99 events; see add_climatology_reference).
    # Without that column (e.g. fixed thresholds) p_clim is the sample event frequency,
    # giving BS_ref = p_c(1 - p_c).
    if 'BSS' in selected_scores:
        try:
            o_bss = _exceeds(obs.values).astype(float)
            p_c = (float(df_clean['_bss_pclim'].iloc[0]) if '_bss_pclim' in df_clean.columns
                   else float(np.mean(o_bss)))
            bs_ref = float(np.mean((p_c - o_bss) ** 2))
            if bs_ref > 1e-10:
                result['BSS'] = float(1.0 - brier_val / bs_ref)
            else:
                result['BSS'] = np.nan  # event never or always occurs
        except Exception as e:
            print(f"    BSS error: {e}")
            result['BSS'] = np.nan
    
    # CRPS Skill Score (Quaver definition): CRPSS = 1 - mean CRPS_fc / mean CRPS_clim.
    # Reference: CRPS of the station-month climatological distribution (column
    # _crps_clim, see add_climatology_reference), averaged over the same cases.
    # Without that column the reference is the empirical distribution of the pooled
    # cell obs (mean CRPS = 0.5 * Gini mean difference), which ignores between-station
    # differences and so gives a higher CRPSS. Fair CRPS for the forecast.
    if 'CRPSS' in selected_scores:
        try:
            if '_crps_clim' in df_clean.columns:
                ref = df_clean['_crps_clim'].to_numpy(dtype=float)
                ok = np.isfinite(ref)
                crps_fc = float(np.mean(_fair_crps_per_case(fcst.values[ok], obs.values[ok])))
                crps_clim = float(np.mean(ref[ok])) if ok.any() else np.nan
            else:
                crps_fc = float(crps_for_ensemble(fcst, obs, ensemble_member_dim='ensemble', method='fair'))
                crps_clim = _sample_climatology_crps(obs.values)
            result['CRPSS'] = float(1.0 - crps_fc / crps_clim) if (crps_clim and crps_clim > 1e-12) else np.nan
        except Exception as e:
            print(f"    CRPSS error: {e}")
            result['CRPSS'] = np.nan

    # Reliability component of the Brier score for the extreme event (calibration only;
    # lower = better, 0 = perfectly reliable). Uses the ensemble exceedance probability
    # of crossing T and the binary observed outcome, per-station threshold when available.
    if 'reliability' in selected_scores:
        try:
            fc_r = fcst.values
            ob_r = obs.values
            p_hat = _event(fc_r).mean(axis=1); o_ev = _event(ob_r).astype(float)
            result['reliability'] = float(_brier_reliability(p_hat, o_ev))
        except Exception as e:
            print(f"    reliability error: {e}")
            result['reliability'] = np.nan

    # Threshold-weighted Quantile Score at multiple extreme tail quantile levels.
    # Reference: Taggart (2022, QJRMS) — "Evaluation of point forecasts for extreme events
    #   using consistent scoring functions".
    #
    # Formula: twQS_α(q̂_α, y; T) = ρ_α(v_T(y) − v_T(q̂_α))
    # where:
    #   ρ_α(u) = u·(α − 1_{u<0})          (pinball / quantile loss)
    #   v_T(x) = max(x−T, 0) for 'above'   (upper-tail chaining function)
    #   v_T(x) = max(T−x, 0) for 'below'   (lower-tail chaining function)
    #
    # α levels: [0.90, 0.95, 0.98] for 'above', [0.10, 0.05, 0.02] for 'below'
    # (levels of the ensemble distribution, not climatological percentiles; see _TW_QS_ALPHAS).
    # The threshold T (per-station or global) is the configured extreme threshold.
    # Scores are named tw_quantile_score_q{label} (e.g. tw_quantile_score_q095).
    # The mean across levels is stored as 'tw_quantile_score' (also bootstrapped).
    if 'tw_quantile_score' in selected_scores:
        # Build weight interval once (same for all α levels)
        thr_da = xr.DataArray(thr_arr, dims=['sample'])
        interval_where_one = (thr_da, np.inf) if event_type == 'above' else (-np.inf, thr_da)

        twqs_vals = []
        for alpha in (tw_qs_alphas or _TW_QS_ALPHAS)[event_type]:
            try:
                q_fcst_a = fcst.quantile(alpha, dim='ensemble')
                twqs_a = float(tw_quantile_score(
                    q_fcst_a, obs, alpha,
                    interval_where_one=interval_where_one,
                ))
            except Exception as e:
                print(f"    tw_quantile_score α={alpha:.2f} error: {e}")
                twqs_a = np.nan
            lbl = _alpha_label(alpha)
            result[f'tw_quantile_score_{lbl}'] = twqs_a
            twqs_vals.append(twqs_a)
        # Mean across all levels → used as summary and for bootstrap significance test
        valid_vals = [v for v in twqs_vals if not np.isnan(v)]
        result['tw_quantile_score'] = float(np.mean(valid_vals)) if valid_vals else np.nan

    # Diagonal Score (observation-climatology-based)
    # Following VTB xmetrics.diagonal() methodology:
    #   1. Derive observation climatology percentiles from the obs pool
    #   2. For each tau, check if obs exceeds its climatological percentile
    #   3. Compute ensemble probability of exceeding that same percentile
    #   4. Score: obs_ev * (p <= 1-tau) * tau + (1-obs_ev) * (p > 1-tau) * (1-tau)
    if 'diagonal_score' in selected_scores:
        try:
            result['diagonal_score'] = float(_compute_diagonal_score_clim(fcst, obs))
        except Exception as e:
            print(f"    diagonal_score error: {e}")
            result['diagonal_score'] = np.nan

    return result


def _compute_diagonal_score_clim(fcst, obs, ncat=20):
    """Diagonal score using observation climatology percentiles.
    
    Follows VTB xmetrics.diagonal() methodology.
    Uses pooled observation values as the climatology source.
    
    Args:
        fcst: xr.DataArray (sample, ensemble)
        obs: xr.DataArray (sample,)
        ncat: number of categories (VTB default=20 → 19 tau levels: 5%,10%,...,95%)
    
    Returns:
        float: mean diagonal score
    """
    obs_np = obs.values
    fcst_np = fcst.values  # (n_samples, n_members)
    n_samples, n_members = fcst_np.shape
    
    # Valid mask
    valid = ~np.isnan(obs_np) & ~np.any(np.isnan(fcst_np), axis=1)
    if valid.sum() < 10:
        return np.nan
    obs_v = obs_np[valid]
    fcst_v = fcst_np[valid]
    
    # Observation climatology percentiles (tau = 1/ncat, 2/ncat, ..., (ncat-1)/ncat)
    taus = np.arange(1, ncat, dtype=float) / ncat  # e.g. [0.05, 0.10, ..., 0.95] for ncat=20
    obs_clim_pctls = np.percentile(obs_v, taus * 100)  # shape: (ncat-1,)
    
    # For each tau level, compute the score contribution
    ds_total = 0.0
    n_valid_taus = 0
    
    for k, tau in enumerate(taus):
        threshold_k = obs_clim_pctls[k]
        
        # Check if threshold is non-distinct (all same value → skip)
        if np.all(obs_v == threshold_k):
            continue
        
        # obs_ev: did the observation exceed the climatological percentile?
        obs_ev = (obs_v > threshold_k).astype(float)  # (n_valid,)
        
        # p: ensemble probability of exceeding the same percentile
        # Using obs climatology as both obs and forecast climatology reference
        # (same as VTB when forecast_climatology=None → uses observation_climatology)
        p = (fcst_v > threshold_k).sum(axis=1).astype(float) / n_members  # (n_valid,)
        
        # Score formula from VTB:
        # dst = obs_ev * (p <= (1-tau)) * tau + (1-obs_ev) * (p > (1-tau)) * (1-tau)
        dst = obs_ev * (p <= (1.0 - tau)) * tau + (1.0 - obs_ev) * (p > (1.0 - tau)) * (1.0 - tau)
        
        ds_total += dst.sum()
        n_valid_taus += 1
    
    if n_valid_taus == 0:
        return np.nan
    
    # Average: sum over taus, then divide by n_valid_taus and n_valid_samples
    return ds_total / (n_valid_taus * valid.sum())


def _compute_single_score(score_name, fcst, obs, threshold, event_type, tw_qs_alphas=None):
    """One score of one ensemble (DataArrays sample x ensemble and sample), as reported."""
    df = pd.DataFrame(fcst.values, columns=[f'x_member_{i}' for i in range(fcst.shape[1])])
    df['obs_value'] = obs.values
    requested = score_name
    if score_name.startswith('tw_quantile_score_q'):
        requested, tw_qs_alphas = 'tw_quantile_score', {event_type: [_alpha_from_label(score_name.split('_')[-1])]}
    return calculate_ensemble_scores(df, threshold, event_type, [requested], 'x',
                                     tw_qs_alphas=tw_qs_alphas).get(score_name, np.nan)


_PER_CASE_SCORES = ('CRPS', 'fCRPS', 'twCRPS', 'Brier', 'ens_mean_bias', 'ens_mean_mae')


def _per_case_score_diff(score_name, fc1_np, fc2_np, obs_np, thr_np, event_type, tw_qs_alphas=None):
    """Compute per-case score difference d_i = score2_i - score1_i.

    For scores that are a mean over cases (CRPS, twCRPS, Brier, quantile_score,
    ens_mean_bias, ens_mean_mae), this avoids threshold resampling in bootstrap
    and is both faster and more statistically correct.
    Returns a 1-D array of shape (n,). Returns None if not supported.

    fc1_np and fc2_np may have DIFFERENT numbers of members (columns) — e.g.
    comparing a 51-member ensemble (control + 50 perturbed) against a
    50-member one (perturbed only, no archived control). Each model's own
    ensemble size must be derived from ITS OWN array inside each per-case
    helper below (not a shared `m` from one model), otherwise the two
    model's per-case computations silently use the wrong ensemble size for
    whichever one doesn't match.
    """
    if score_name in ('CRPS', 'fCRPS'):
        # Fair CRPS per case: E|X-y| - (1/2)*E|X-X'|
        def _crps_per_case(fc, obs):
            m = fc.shape[1]
            term1 = np.abs(fc - obs[:, None]).mean(axis=1)
            s = np.sort(fc, axis=1)
            w = 2 * np.arange(m) - m + 1
            term2 = (s * w[None, :]).sum(axis=1) / (m * (m - 1))
            return term1 - term2
        return _crps_per_case(fc2_np, obs_np) - _crps_per_case(fc1_np, obs_np)

    elif score_name == 'twCRPS':
        # Fair tail-weighted CRPS per case using chaining function
        def _twcrps_per_case(fc, obs, thr):
            m = fc.shape[1]
            if event_type == 'above':
                fc_v = np.maximum(fc, thr[:, None])
                obs_v = np.maximum(obs, thr)
            else:
                fc_v = np.minimum(fc, thr[:, None])
                obs_v = np.minimum(obs, thr)
            term1 = np.abs(fc_v - obs_v[:, None]).mean(axis=1)
            s = np.sort(fc_v, axis=1)
            w = 2 * np.arange(m) - m + 1
            term2 = (s * w[None, :]).sum(axis=1) / (m * (m - 1))
            return term1 - term2
        return _twcrps_per_case(fc2_np, obs_np, thr_np) - _twcrps_per_case(fc1_np, obs_np, thr_np)

    elif score_name == 'Brier':
        def _brier_per_case(fc, obs, thr):
            if event_type == 'above':
                p_hat = (fc >= thr[:, None]).mean(axis=1)
                o_ev = (obs >= thr).astype(float)
            else:
                p_hat = (fc <= thr[:, None]).mean(axis=1)
                o_ev = (obs <= thr).astype(float)
            return _fair_brier_per_case(p_hat, o_ev, fc.shape[1])
        return _brier_per_case(fc2_np, obs_np, thr_np) - _brier_per_case(fc1_np, obs_np, thr_np)

    elif score_name == 'tw_quantile_score' or score_name.startswith('tw_quantile_score_q'):
        # Threshold-weighted pinball loss per case (Taggart 2022):
        #   twQS_α_i = ρ_α(v_T(y_i) − v_T(q̂_{α,i}))
        # where v_T is the tail chaining function and ρ_α is the pinball loss.
        # 'tw_quantile_score' (mean) averages the per-case scores over all configured
        # α levels, matching the reported mean, so its significance tests the same
        # quantity that is plotted (previously only the most extreme α was tested).
        if score_name == 'tw_quantile_score':
            per_level = [_per_case_score_diff(f'tw_quantile_score_{_alpha_label(a)}',
                                              fc1_np, fc2_np, obs_np, thr_np, event_type)
                         for a in (tw_qs_alphas or _TW_QS_ALPHAS)[event_type]]
            return np.mean(per_level, axis=0)
        alpha = _alpha_from_label(score_name.split('_')[-1])

        def _twqs_per_case(fc, obs, thr):
            q_hat = np.quantile(fc, alpha, axis=1)
            if event_type == 'above':
                obs_v = np.maximum(obs - thr, 0.0)
                q_v   = np.maximum(q_hat - thr, 0.0)
                # For 'above': v_T(x)=max(x-T,0) → larger = warmer = more extreme.
                # err > 0 means obs more extreme than q̂ (miss) → penalise with alpha (≈1).
                eff_alpha = alpha
            else:
                obs_v = np.maximum(thr - obs, 0.0)
                q_v   = np.maximum(thr - q_hat, 0.0)
                # For 'below': v_T(x)=max(T-x,0) → larger = colder = more extreme.
                # err > 0 means obs more extreme than q̂ (miss) → must still penalise heavily.
                # The chaining inverts polarity vs the standard QS, so we need eff_alpha = 1-alpha
                # (e.g. alpha=0.01 for q001 → eff_alpha=0.99 to give large miss penalty).
                eff_alpha = 1.0 - alpha
            err = obs_v - q_v
            return np.where(err >= 0, eff_alpha * err, (eff_alpha - 1.0) * err)

        return _twqs_per_case(fc2_np, obs_np, thr_np) - _twqs_per_case(fc1_np, obs_np, thr_np)

    elif score_name == 'ens_mean_bias':
        diff = (fc2_np.mean(axis=1) - obs_np) - (fc1_np.mean(axis=1) - obs_np)
        return diff  # = fc2_mean - fc1_mean

    elif score_name == 'ens_mean_mae':
        return np.abs(fc2_np.mean(axis=1) - obs_np) - np.abs(fc1_np.mean(axis=1) - obs_np)

    # Not a mean over cases: see _moment_replicates and bootstrap_paired_significance
    return None


def _date_blocks(dates, min_dates=5):
    """Return a list of row-index arrays, one per unique date, for block bootstrapping.

    Returns None when `dates` is None or there are fewer than `min_dates` distinct dates
    (in which case the caller falls back to iid row resampling). Resampling whole dates
    keeps all stations for a given date together, preserving same-date spatial correlation.
    """
    if dates is None:
        return None
    uniq, inv = np.unique(dates, return_inverse=True)
    if len(uniq) < min_dates:
        return None
    return [np.where(inv == k)[0] for k in range(len(uniq))]


# Scores computed from the mean error, the mean squared error of the ensemble mean and the mean
# ensemble variance. Those of the first group follow scores.extreme_only_basic_scores.
_BASIC_SCORES = ('ens_mean_bias', 'ens_mean_mae', 'ens_mean_rmse', 'ens_mean_rmse_fair', 'ens_spread',
                 'spread_skill_ratio')
_MOMENT_SCORES = _BASIC_SCORES + ('extreme_spread_skill_ratio',)


def _moment_replicates(score_name, fc, obs, use, dates, n_bootstrap, seed):
    """Bootstrap replicates of one of _MOMENT_SCORES for one model, on the cases `use`."""
    m = fc.shape[1]
    err = fc.mean(axis=1, dtype=np.float64) - obs
    var = _in_chunks(lambda f: f.var(axis=1, ddof=1, dtype=np.float64), fc)
    terms = np.column_stack([np.ones(len(obs)), err, np.abs(err), err ** 2, var]) * use[:, None]
    n, bias, mae, mse, var = bootstrap.replicate_sums(terms, dates, n_bootstrap, seed).T
    with np.errstate(divide='ignore', invalid='ignore'):
        bias, mae, mse, var = bias / n, mae / n, mse / n, var / n
        return {'ens_mean_bias': bias, 'ens_mean_mae': mae, 'ens_mean_rmse': np.sqrt(mse),
                'ens_mean_rmse_fair': np.sqrt(np.maximum(mse - var / m, 0.0)),
                'ens_spread': np.sqrt(var),
                }.get(score_name, np.sqrt((m + 1.0) / m) * np.sqrt(var) / np.sqrt(mse))


def bootstrap_paired_significance(df, threshold, event_type, score_name,
                                  n_bootstrap=bootstrap.DEFAULT_SAMPLES,
                                  confidence=bootstrap.DEFAULT_CONFIDENCE, max_samples=200000,
                                  tw_qs_alphas=None, seed=bootstrap.DEFAULT_SEED,
                                  extreme_only_basic=False):
    """Paired date-block bootstrap of the difference model 2 - model 1 (see bootstrap.py).

    The quantity tested is the reported difference, on the same cases: rows with an observation
    and every member of both models. Scores that are means over cases (or functions of such
    means) use all rows; only the scores without such a form (reliability, diagonal_score, and
    CRPSS without a station climatology) are recomputed on resampled rows, from a random sample
    of at most `max_samples` rows.

    For ens_mean_bias the significance refers to the change in |bias|, and for the spread-skill
    ratios to the change in the distance to 1, which are the quantities shown in the scorecards;
    the interval is always that of the difference.

    Returns (is_significant, diff_ci_low, diff_ci_high).
    """
    fc1_member_cols = _get_member_columns(df, 'fc1_member_')
    fc2_member_cols = _get_member_columns(df, 'fc2_member_')
    valid_cols = fc1_member_cols + fc2_member_cols + ['obs_value']
    valid_mask = df[valid_cols].notna().all(axis=1)
    df_clean = df.loc[valid_mask].reset_index(drop=True)
    n = len(df_clean)
    if n < 20:
        return False, np.nan, np.nan

    fc1_np = df_clean[fc1_member_cols].to_numpy()
    fc2_np = df_clean[fc2_member_cols].to_numpy()
    obs_np = df_clean['obs_value'].to_numpy()
    dates = df_clean['date'].values if 'date' in df_clean.columns else None
    if '_obs_threshold' in df_clean.columns:
        thr_np = _threshold_vector(df_clean['_obs_threshold'].values, obs_np)
    elif isinstance(threshold, np.ndarray):
        thr_np = _threshold_vector(threshold[valid_mask.values], obs_np)
    else:
        thr_np = _threshold_vector(threshold, obs_np)

    # --- Functions of the mean error, squared error and variance ---
    if score_name in _MOMENT_SCORES:
        use = np.ones(n)
        if score_name == 'extreme_spread_skill_ratio' or extreme_only_basic:
            use = ((obs_np >= thr_np) if event_type == 'above' else (obs_np <= thr_np)).astype(float)
        r1 = _moment_replicates(score_name, fc1_np, obs_np, use, dates, n_bootstrap, seed)
        r2 = _moment_replicates(score_name, fc2_np, obs_np, use, dates, n_bootstrap, seed)
        significant, low, high = bootstrap.confidence_interval(r2 - r1, confidence)
        if score_name == 'ens_mean_bias':
            significant = bootstrap.confidence_interval(np.abs(r2) - np.abs(r1), confidence)[0]
        elif score_name.endswith('spread_skill_ratio'):
            significant = bootstrap.confidence_interval(np.abs(r2 - 1) - np.abs(r1 - 1), confidence)[0]
        return significant, low, high

    # --- Skill scores (BSS, CRPSS): ratio of means over the same cases ---
    terms = _skill_ratio_terms(score_name, df_clean, fc1_member_cols, fc2_member_cols,
                               thr_np, event_type)
    if terms is not None:
        s1, s2, ref = terms
        if len(ref) < 20 or not np.mean(ref) > 0:
            return False, np.nan, np.nan
        if score_name == 'CRPSS' and dates is not None:
            dates = dates[np.isfinite(df_clean['_crps_clim'].to_numpy(dtype=float))]
        d, r = bootstrap.replicate_sums(np.column_stack([s1 - s2, ref]), dates, n_bootstrap, seed).T
        return bootstrap.confidence_interval(np.where(r > 0, d / np.where(r > 0, r, 1), np.nan), confidence)

    # --- Means over cases ---
    d_i = _in_chunks(lambda *a: _per_case_score_diff(score_name, *a, event_type, tw_qs_alphas),
                     fc1_np, fc2_np, obs_np, thr_np) if score_name in _PER_CASE_SCORES \
        or score_name.startswith('tw_quantile_score') else None
    if d_i is not None:
        d, count = bootstrap.replicate_sums(np.column_stack([d_i, np.ones(n)]), dates, n_bootstrap, seed).T
        return bootstrap.confidence_interval(d / count, confidence)

    # --- Other scores: recompute on resampled rows ---
    rng = np.random.default_rng(seed)
    if n > max_samples:
        keep = np.sort(rng.choice(n, max_samples, replace=False))
        fc1_np, fc2_np, obs_np, thr_np = fc1_np[keep], fc2_np[keep], obs_np[keep], thr_np[keep]
        dates = dates[keep] if dates is not None else None
        n = max_samples
    blocks = _date_blocks(dates)
    boot_diffs = np.full(n_bootstrap, np.nan)
    for b in range(n_bootstrap):
        if blocks is not None:
            idx = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
        else:
            idx = rng.integers(0, n, n)
        obs_b = xr.DataArray(obs_np[idx], dims=['sample'])
        v1, v2 = (_compute_single_score(score_name, xr.DataArray(fc[idx], dims=['sample', 'ensemble']),
                                        obs_b, thr_np[idx], event_type, tw_qs_alphas) for fc in (fc1_np, fc2_np))
        boot_diffs[b] = v2 - v1
    return bootstrap.confidence_interval(boot_diffs, confidence)


def _common_sample(day_data):
    """Rows with an observation and all members of both models, so that both are scored on the
    same cases. A member that is missing in every row is not used (smaller ensemble)."""
    members = {m: _get_member_columns(day_data, f'{m}_member_') for m in ('fc1', 'fc2')}
    empty = [c for cols in members.values() for c in cols if day_data[c].isna().all()]
    if empty:
        print(f"    WARNING: members without any value are not used: {', '.join(empty)}")
        day_data = day_data.drop(columns=empty)
        members = {m: [c for c in cols if c not in empty] for m, cols in members.items()}
    ok = {m: day_data[cols].notna().all(axis=1) for m, cols in members.items()}
    keep = ok['fc1'] & ok['fc2'] & day_data['obs_value'].notna()
    if not keep.all():
        print(f"    {int((~keep).sum()):,} of {len(keep):,} rows with a missing value left out "
              f"(incomplete model 1: {int((~ok['fc1']).sum()):,}, model 2: {int((~ok['fc2']).sum()):,})")
        day_data = day_data.loc[keep]
    return day_data


def _process_single_day(day, day_data, threshold, event_type, all_scores, selected_scores,
                        bootstrap_settings, extreme_only_basic=False, tw_qs_alphas=None):
    """Scores and significance of a single forecast day (one row of scores_by_leadtime)."""
    day_data = _common_sample(day_data)
    if isinstance(threshold, pd.Series):       # one threshold per row, NaN where there is none
        day_threshold = threshold.loc[day_data.index]
        day_data = day_data.loc[day_threshold.notna()].copy()
        day_threshold = day_threshold.loc[day_data.index].values
    else:
        day_data = day_data.copy()
        day_threshold = threshold
    if len(day_data) == 0:
        return None
    obs_vals = day_data['obs_value'].values
    day_threshold = _threshold_vector(day_threshold, obs_vals)
    day_data['_obs_threshold'] = day_threshold

    steps_in_day = sorted(day_data['step'].unique())
    step_range = f"{int(min(steps_in_day))}-{int(max(steps_in_day))}h"
    n_exceedances = int(np.sum(obs_vals >= day_threshold if event_type == 'above'
                               else obs_vals <= day_threshold))
    threshold_scalar = float(np.mean(day_threshold))

    day_fc1 = calculate_ensemble_scores(day_data, day_threshold, event_type, all_scores, 'fc1',
                                        extreme_only_basic=extreme_only_basic,
                                        tw_qs_alphas=tw_qs_alphas)
    day_fc2 = calculate_ensemble_scores(day_data, day_threshold, event_type, all_scores, 'fc2',
                                        extreme_only_basic=extreme_only_basic,
                                        tw_qs_alphas=tw_qs_alphas)

    day_scores = {
        'forecast_day': day,
        'step_range': step_range,
        'lead_time': int(np.mean(steps_in_day)),
        'threshold': threshold_scalar,
        'n_exceedances': n_exceedances,
    }

    for score_name in all_scores:
        v1 = day_fc1.get(score_name, np.nan)
        v2 = day_fc2.get(score_name, np.nan)
        day_scores[f'{score_name}_fc1'] = v1
        day_scores[f'{score_name}_fc2'] = v2
        day_scores[f'{score_name}_diff'] = v2 - v1 if not (np.isnan(v1) or np.isnan(v2)) else np.nan

    # Collect per-level tw_quantile_score keys produced by calculate_ensemble_scores
    # (e.g. tw_quantile_score_q095). score_single_day_file already lists them
    # via _resolve_selected_scores; this covers callers passing only 'tw_quantile_score'.
    if 'tw_quantile_score' in all_scores:
        for _key in sorted(k for k in day_fc1 if k.startswith('tw_quantile_score_q')):
            v1 = day_fc1.get(_key, np.nan)
            v2 = day_fc2.get(_key, np.nan)
            day_scores[f'{_key}_fc1'] = v1
            day_scores[f'{_key}_fc2'] = v2
            day_scores[f'{_key}_diff'] = (
                v2 - v1 if not (np.isnan(v1) or np.isnan(v2)) else np.nan
            )

    # twCRPS decomposition columns (hit/miss/FA + accuracy/spread). These keys are
    # produced by calculate_ensemble_scores alongside twCRPS but are not in all_scores.
    if 'twCRPS' in all_scores:
        for _key in ('twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
                     'twCRPS_accuracy', 'twCRPS_spread'):
            v1 = day_fc1.get(_key, np.nan)
            v2 = day_fc2.get(_key, np.nan)
            day_scores[f'{_key}_fc1'] = v1
            day_scores[f'{_key}_fc2'] = v2
            day_scores[f'{_key}_diff'] = (
                v2 - v1 if not (np.isnan(v1) or np.isnan(v2)) else np.nan
            )

    boot_enabled, n_boot, confidence, seed = bootstrap_settings
    if boot_enabled:
        for score_name in selected_scores:
            is_sig, diff_ci_low, diff_ci_high = bootstrap_paired_significance(
                day_data, day_threshold, event_type, score_name, n_boot, confidence,
                tw_qs_alphas=tw_qs_alphas, seed=seed, extreme_only_basic=extreme_only_basic)
            day_scores[f'{score_name}_is_significant'] = is_sig
            day_scores[f'{score_name}_diff_ci_low'] = diff_ci_low
            day_scores[f'{score_name}_diff_ci_high'] = diff_ci_high

    day_scores['n_samples'] = day_fc1.get('n_samples', 0)
    return day_scores


def _resolve_selected_scores(cfg, event_type):
    """Ensemble score list from config['scores'], with twQS levels taken from the α set.

    Per-level names listed in a config (tw_quantile_score_q0995, ...) are ignored:
    the levels always follow scores.tw_qs_alphas (or _TW_QS_ALPHAS), so the reported
    values, the bootstrap significance and the plotted rows use the same α. Older
    configs that list the previous default levels therefore get the current ones.
    """
    listed = list(cfg.get('ensemble', ['CRPS', 'twCRPS', 'Brier']))
    selected = [s for s in listed if not s.startswith('tw_quantile_score_q')]
    if any(s.startswith('tw_quantile_score') for s in listed) and 'tw_quantile_score' not in selected:
        selected.append('tw_quantile_score')
    if 'tw_quantile_score' in selected:
        alphas = (cfg.get('tw_qs_alphas') or _TW_QS_ALPHAS)[event_type]
        i = selected.index('tw_quantile_score') + 1
        selected[i:i] = [f'tw_quantile_score_{_alpha_label(a)}' for a in alphas]
    return selected


def score_single_day_file(config, day, day_data, threshold, event_type, model_names):
    """Score a single forecast-day DataFrame (from one per-day parquet file).

    Called by the streaming run.py path that loads one day file at a time.
    Returns the same day_scores dict that _process_single_day returns, or None.
    """
    cfg = config.get('scores', {})
    selected_scores = _resolve_selected_scores(cfg, event_type)
    extra_scores = ['ens_mean_bias', 'ens_mean_mae', 'ens_mean_rmse', 'ens_mean_rmse_fair',
                    'ens_spread', 'spread_skill_ratio',
                    'extreme_spread_skill_ratio',
                    'count_hits_pct', 'count_misses_pct', 'count_FA_pct']
    all_scores = selected_scores + extra_scores

    extreme_only_basic = cfg.get('extreme_only_basic_scores', False)
    tw_qs_alphas = cfg.get('tw_qs_alphas')

    if 'BSS' in all_scores or 'CRPSS' in all_scores:
        add_climatology_reference(config, day_data, event_type)

    return _process_single_day(day, day_data, threshold, event_type, all_scores, selected_scores,
                               bootstrap.settings(config), extreme_only_basic, tw_qs_alphas)


def aggregate_day_results(day_results, model_names):
    """Build (overall_scores, results) from a list of per-day score dicts.

    The overall value of a score is the mean of its values per forecast day.
    """
    if not day_results:
        return {
            'model1_name': model_names['fc1_name'],
            'model2_name': model_names['fc2_name'],
            'n_samples': 0,
        }, {'by_leadtime': pd.DataFrame()}

    day_results_sorted = sorted(day_results, key=lambda x: x['forecast_day'])
    results = {'by_leadtime': pd.DataFrame(day_results_sorted)}
    df_days = results['by_leadtime']

    # Detect score names from columns ending with '_fc1'
    score_names = [c[:-4] for c in df_days.columns
                   if c.endswith('_fc1') and not c.startswith('n_')]

    overall_scores = {
        'model1_name': model_names['fc1_name'],
        'model2_name': model_names['fc2_name'],
    }
    for score_name in score_names:
        col_fc1 = f'{score_name}_fc1'
        col_fc2 = f'{score_name}_fc2'
        if col_fc1 in df_days.columns:
            overall_scores[col_fc1] = df_days[col_fc1].mean()
            overall_scores[col_fc2] = df_days[col_fc2].mean()
            overall_scores[f'{score_name}_diff'] = (
                overall_scores[col_fc2] - overall_scores[col_fc1]
            )
        else:
            overall_scores[col_fc1] = np.nan
            overall_scores[col_fc2] = np.nan
            overall_scores[f'{score_name}_diff'] = np.nan

    overall_scores['n_samples'] = (
        int(df_days['n_samples'].sum()) if 'n_samples' in df_days.columns else 0
    )

    return overall_scores, results
