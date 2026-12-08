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

import os
import numpy as np
import pandas as pd
import xarray as xr
from concurrent.futures import ProcessPoolExecutor, as_completed
from scores.probability import (
    crps_for_ensemble,
    tw_crps_for_ensemble,
    tail_tw_crps_for_ensemble,
    brier_score_for_ensemble,
)
from scores.continuous import (
    tw_quantile_score,
)


def _get_member_columns(df, prefix):
    """Get sorted list of member column names for a model prefix (e.g. 'fc1_member_')."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    cols.sort(key=lambda c: int(c.split('_')[-1]))
    return cols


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
    fc1 = df[member_cols1].to_numpy(dtype=float)
    fc2 = df[member_cols2].to_numpy(dtype=float)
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
        return (_fair_crps_per_case(fc1[ok], obs[ok]), _fair_crps_per_case(fc2[ok], obs[ok]),
                ref[ok])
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
    Matches scores.brier_score_for_ensemble(fair_correction=True), which the
    fixed-threshold path uses.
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

    # Resolve threshold: per-row array (from _obs_threshold column) or scalar
    if '_obs_threshold' in df_clean.columns:
        thr_arr = df_clean['_obs_threshold'].values  # per-row numpy array
        float_threshold = float(np.nanmean(thr_arr))
    elif isinstance(threshold, np.ndarray):
        thr_arr = threshold[valid_mask.values] if len(threshold) == len(df) else threshold
        float_threshold = float(np.nanmean(thr_arr))
    else:
        thr_arr = None
        float_threshold = float(threshold)

    def _exceeds(obs_vals):
        """Vectorised obs >= threshold comparison, supporting per-row thresholds."""
        if thr_arr is not None:
            return (obs_vals >= thr_arr) if event_type == 'above' else (obs_vals <= thr_arr)
        return (obs_vals >= float_threshold) if event_type == 'above' else (obs_vals <= float_threshold)
    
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
        if event_type == 'above':
            fc_event = (fc_mean_np >= thr_arr) if thr_arr is not None else (fc_mean_np >= float_threshold)
        else:
            fc_event = (fc_mean_np <= thr_arr) if thr_arr is not None else (fc_mean_np <= float_threshold)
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
    # When per-station thresholds are available, the chaining function is applied
    # row-by-row and fair CRPS is computed via _fair_crps_numpy.
    if 'twCRPS' in selected_scores:
        try:
            tail = 'upper' if event_type == 'above' else 'lower'
            if thr_arr is not None:
                # Per-station thresholds: apply chaining function per row
                fcst_np_tw = fcst.values  # (n_samples, n_members)
                obs_np_tw = obs.values    # (n_samples,)
                if event_type == 'above':
                    fcst_v = np.maximum(fcst_np_tw, thr_arr[:, None])
                    obs_v = np.maximum(obs_np_tw, thr_arr)
                else:
                    fcst_v = np.minimum(fcst_np_tw, thr_arr[:, None])
                    obs_v = np.minimum(obs_np_tw, thr_arr)
                twcrps_val = _fair_crps_numpy(fcst_v, obs_v)
            else:
                twcrps_val = float(tail_tw_crps_for_ensemble(
                    fcst, obs,
                    ensemble_member_dim='ensemble',
                    threshold=float_threshold,
                    tail=tail,
                    method='fair',
                ))
            result['twCRPS'] = float(twcrps_val)
        except Exception as e:
            print(f"    twCRPS error: {e}")
            result['twCRPS'] = np.nan

        # Decompose twCRPS into hit / miss / FA contributions + accuracy/spread
        # split (diagnostic heatmaps, mirroring the deterministic twMAE breakdown).
        try:
            thr_vec = thr_arr if thr_arr is not None else np.full(len(obs.values), float_threshold)
            result.update(calculate_twcrps_components(fcst.values, obs.values, thr_vec, event_type))
        except Exception as e:
            print(f"    twCRPS components error: {e}")
            result.update({k: np.nan for k in (
                'twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
                'twCRPS_accuracy', 'twCRPS_spread')})
    
    # Brier score for ensemble
    # When per-station thresholds are available, exceedance probabilities and
    # binary observations are computed row-by-row using thr_arr.
    if 'Brier' in selected_scores:
        try:
            if thr_arr is not None:
                fcst_np_b = fcst.values  # (n_samples, n_members)
                obs_np_b = obs.values
                if event_type == 'above':
                    p_hat = (fcst_np_b >= thr_arr[:, None]).mean(axis=1)
                    o_ev = (obs_np_b >= thr_arr).astype(float)
                else:
                    p_hat = (fcst_np_b <= thr_arr[:, None]).mean(axis=1)
                    o_ev = (obs_np_b <= thr_arr).astype(float)
                brier_val = float(np.mean(_fair_brier_per_case(p_hat, o_ev, fcst_np_b.shape[1])))
            else:
                # event_thresholds=[float_threshold] adds a singleton "threshold"
                # dim to the result even for a single scalar value — squeeze it
                # before converting to a Python float (fixes fixed-threshold ensembles).
                brier_val = float(np.asarray(brier_score_for_ensemble(
                    fcst, obs,
                    ensemble_member_dim='ensemble',
                    event_thresholds=[float_threshold],
                ).values).squeeze())
            result['Brier'] = brier_val
        except Exception as e:
            print(f"    Brier score error: {e}")
            result['Brier'] = np.nan
    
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
                bs_val = result.get('Brier')
                if bs_val is None:
                    # Compute Brier if not already done, respecting per-station thresholds
                    if thr_arr is not None:
                        fcst_np_bss = fcst.values
                        obs_np_bss2 = obs.values
                        if event_type == 'above':
                            p_hat = (fcst_np_bss >= thr_arr[:, None]).mean(axis=1)
                            o_ev = (obs_np_bss2 >= thr_arr).astype(float)
                        else:
                            p_hat = (fcst_np_bss <= thr_arr[:, None]).mean(axis=1)
                            o_ev = (obs_np_bss2 <= thr_arr).astype(float)
                        bs_val = float(np.mean(_fair_brier_per_case(p_hat, o_ev, fcst_np_bss.shape[1])))
                    else:
                        bv = brier_score_for_ensemble(
                            fcst, obs,
                            ensemble_member_dim='ensemble',
                            event_thresholds=[float_threshold],
                        )
                        bs_val = float(np.asarray(bv.values).squeeze())
                result['BSS'] = float(1.0 - bs_val / bs_ref)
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
            if thr_arr is not None:
                if event_type == 'above':
                    p_hat = (fc_r >= thr_arr[:, None]).mean(axis=1); o_ev = (ob_r >= thr_arr).astype(float)
                else:
                    p_hat = (fc_r <= thr_arr[:, None]).mean(axis=1); o_ev = (ob_r <= thr_arr).astype(float)
            else:
                if event_type == 'above':
                    p_hat = (fc_r >= float_threshold).mean(axis=1); o_ev = (ob_r >= float_threshold).astype(float)
                else:
                    p_hat = (fc_r <= float_threshold).mean(axis=1); o_ev = (ob_r <= float_threshold).astype(float)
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
        if thr_arr is not None:
            thr_da = xr.DataArray(thr_arr, dims=['sample'])
            if event_type == 'above':
                interval_where_one = (thr_da, np.inf)
            else:
                interval_where_one = (-np.inf, thr_da)
        else:
            if event_type == 'above':
                interval_where_one = (float_threshold, np.inf)
            else:
                interval_where_one = (-np.inf, float_threshold)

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
    """Compute a single ensemble score. Returns float or np.nan."""
    # Resolve scalar threshold for library functions
    float_thr = float(np.nanmean(threshold)) if isinstance(threshold, np.ndarray) else float(threshold)
    def _exceeds(obs_vals):
        if isinstance(threshold, np.ndarray):
            return (obs_vals >= threshold) if event_type == 'above' else (obs_vals <= threshold)
        return (obs_vals >= float_thr) if event_type == 'above' else (obs_vals <= float_thr)
    try:
        if score_name == 'CRPS':
            return float(crps_for_ensemble(fcst, obs, ensemble_member_dim='ensemble', method='fair'))
        elif score_name == 'twCRPS':
            tail = 'upper' if event_type == 'above' else 'lower'
            if isinstance(threshold, np.ndarray):
                fcst_np = fcst.values
                obs_np = obs.values
                if event_type == 'above':
                    fcst_v = np.maximum(fcst_np, threshold[:, None])
                    obs_v = np.maximum(obs_np, threshold)
                else:
                    fcst_v = np.minimum(fcst_np, threshold[:, None])
                    obs_v = np.minimum(obs_np, threshold)
                return _fair_crps_numpy(fcst_v, obs_v)
            return float(tail_tw_crps_for_ensemble(
                fcst, obs, ensemble_member_dim='ensemble',
                threshold=float_thr, tail=tail, method='fair'))
        elif score_name == 'Brier':
            if isinstance(threshold, np.ndarray):
                fcst_np = fcst.values
                obs_np = obs.values
                if event_type == 'above':
                    p_hat = (fcst_np >= threshold[:, None]).mean(axis=1)
                    o_ev = (obs_np >= threshold).astype(float)
                else:
                    p_hat = (fcst_np <= threshold[:, None]).mean(axis=1)
                    o_ev = (obs_np <= threshold).astype(float)
                return float(np.mean(_fair_brier_per_case(p_hat, o_ev, fcst_np.shape[1])))
            return float(np.asarray(brier_score_for_ensemble(
                fcst, obs, ensemble_member_dim='ensemble',
                event_thresholds=[float_thr]).values).squeeze())
        elif score_name == 'BSS':
            obs_np = obs.values
            p_c = float(np.mean(_exceeds(obs_np)))
            bs_ref = p_c * (1.0 - p_c)
            if bs_ref < 1e-10:
                return np.nan
            bs_val = _compute_single_score('Brier', fcst, obs, threshold, event_type)
            if np.isnan(bs_val):
                return np.nan
            return float(1.0 - bs_val / bs_ref)
        elif score_name == 'tw_quantile_score' or score_name.startswith('tw_quantile_score_q'):
            # The mean 'tw_quantile_score' is the mean over all configured α levels,
            # exactly as reported by calculate_ensemble_scores. Per-level names
            # (tw_quantile_score_q0995 etc.) score their own α.
            if score_name == 'tw_quantile_score':
                alphas = (tw_qs_alphas or _TW_QS_ALPHAS)[event_type]
                vals = [_compute_single_score(f'tw_quantile_score_{_alpha_label(a)}', fcst, obs,
                                              threshold, event_type) for a in alphas]
                return float(np.nanmean(vals))
            alpha = _alpha_from_label(score_name.split('_')[-1])
            q_fcst = fcst.quantile(alpha, dim='ensemble')
            if isinstance(threshold, np.ndarray):
                thr_da = xr.DataArray(threshold, dims=['sample'])
                if event_type == 'above':
                    interval_where_one = (thr_da, np.inf)
                else:
                    interval_where_one = (-np.inf, thr_da)
            else:
                if event_type == 'above':
                    interval_where_one = (float_thr, np.inf)
                else:
                    interval_where_one = (-np.inf, float_thr)
            return float(tw_quantile_score(q_fcst, obs, alpha, interval_where_one=interval_where_one))
        elif score_name == 'fCRPS':
            return float(crps_for_ensemble(fcst, obs, ensemble_member_dim='ensemble', method='fair'))
        elif score_name == 'CRPSS':
            crps_fc = float(crps_for_ensemble(fcst, obs, ensemble_member_dim='ensemble', method='fair'))
            crps_clim = _sample_climatology_crps(obs.values)
            return float(1.0 - crps_fc / crps_clim) if (crps_clim and crps_clim > 1e-12) else np.nan
        elif score_name == 'reliability':
            fc_r = fcst.values; ob_r = obs.values
            if isinstance(threshold, np.ndarray):
                if event_type == 'above':
                    p_hat = (fc_r >= threshold[:, None]).mean(axis=1); o_ev = (ob_r >= threshold).astype(float)
                else:
                    p_hat = (fc_r <= threshold[:, None]).mean(axis=1); o_ev = (ob_r <= threshold).astype(float)
            else:
                if event_type == 'above':
                    p_hat = (fc_r >= float_thr).mean(axis=1); o_ev = (ob_r >= float_thr).astype(float)
                else:
                    p_hat = (fc_r <= float_thr).mean(axis=1); o_ev = (ob_r <= float_thr).astype(float)
            return float(_brier_reliability(p_hat, o_ev))
        elif score_name == 'diagonal_score':
            return float(_compute_diagonal_score_clim(fcst, obs))
        elif score_name == 'extreme_spread_skill_ratio':
            obs_np = obs.values
            fcst_np = fcst.values
            mask = _exceeds(obs_np)
            obs_ext = obs_np[mask]
            fcst_ext = fcst_np[mask]
            if len(obs_ext) < 5:
                return np.nan
            return _spread_skill_ratio(fcst_ext, obs_ext)
        elif score_name == 'spread_skill_ratio':
            return _spread_skill_ratio(fcst.values, obs.values)
        elif score_name == 'ens_mean_rmse_fair':
            return _ens_mean_rmse_fair(fcst.values, obs.values)
    except Exception:
        return np.nan
    return np.nan


def _per_case_score_diff(score_name, fc1_np, fc2_np, obs_np, thr_np, event_type, tw_qs_alphas=None):
    """Compute per-case score difference d_i = score2_i - score1_i.

    For proper scoring rules that decompose case-by-case (CRPS, twCRPS, Brier,
    quantile_score, ens_mean_*), this avoids threshold resampling in bootstrap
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

    elif score_name == 'ens_mean_rmse':
        return (fc2_np.mean(axis=1) - obs_np) ** 2 - (fc1_np.mean(axis=1) - obs_np) ** 2

    # Scores that don't decompose per-case (BSS, extreme_spread_skill_ratio, ens_spread)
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


def bootstrap_paired_significance(df, threshold, event_type, score_name,
                                  n_bootstrap=1000, confidence=0.95, max_samples=200000,
                                  tw_qs_alphas=None):
    """Test if the difference between fc1 and fc2 is significant using paired bootstrap.

    Bootstraps the per-case score DIFFERENCES d_i = score2_i - score1_i and computes
    the CI of the mean difference. This is the standard paired one-sample bootstrap test:
    both models are evaluated on the exact same cases, per case, avoiding any threshold
    resampling issues and making the CI directly comparable to the observed mean diff.

    Falls back to full-score resampling for scores that don't decompose per case
    (BSS, extreme_spread_skill_ratio, ens_spread).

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

    if n > max_samples:
        idx = np.random.choice(n, max_samples, replace=False)
        df_clean = df_clean.iloc[idx].reset_index(drop=True)
        n = max_samples

    fc1_np = df_clean[fc1_member_cols].values
    fc2_np = df_clean[fc2_member_cols].values
    obs_np = df_clean['obs_value'].values
    # Date-block bootstrap: resample whole forecast dates (all stations for a date kept
    # together) to preserve same-date spatial correlation; iid row resampling would
    # over-flag significance. Falls back to iid rows when 'date' is absent or <5 dates.
    dates_all = df_clean['date'].values if 'date' in df_clean.columns else None

    # Per-row thresholds: use stored column (set by _process_single_day for local_obs_climatology)
    if '_obs_threshold' in df_clean.columns:
        thr_np = df_clean['_obs_threshold'].values
    elif isinstance(threshold, np.ndarray):
        thr_np = threshold
    else:
        thr_np = np.full(n, float(threshold))

    alpha = 1 - confidence

    # --- Skill scores (BSS, CRPSS): bootstrap the ratio of per-case means ---
    terms = _skill_ratio_terms(score_name, df_clean, fc1_member_cols, fc2_member_cols,
                               thr_np, event_type)
    if terms is not None:
        s1, s2, ref = terms
        if len(ref) < 20 or not np.mean(ref) > 0:
            return False, np.nan, np.nan
        dts = None
        if dates_all is not None:
            dts = (dates_all[np.isfinite(df_clean['_crps_clim'].to_numpy(dtype=float))]
                   if score_name == 'CRPSS' else dates_all)
        blocks = _date_blocks(dts)
        nb = len(blocks) if blocks is not None else 0
        boot = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = (np.concatenate([blocks[k] for k in np.random.randint(0, nb, nb)])
                   if blocks is not None else np.random.randint(0, len(ref), len(ref)))
            boot[b] = (s1[idx].mean() - s2[idx].mean()) / ref[idx].mean()
        ci_low = float(np.percentile(boot, 100 * alpha / 2))
        ci_high = float(np.percentile(boot, 100 * (1 - alpha / 2)))
        return not (ci_low <= 0.0 <= ci_high), ci_low, ci_high

    # --- Per-case difference path (preferred) ---
    d_i = _per_case_score_diff(score_name, fc1_np, fc2_np, obs_np, thr_np, event_type, tw_qs_alphas)
    if d_i is not None:
        valid = np.isfinite(d_i)
        d_i = d_i[valid]
        if len(d_i) < 20:
            return False, np.nan, np.nan
        blocks = _date_blocks(dates_all[valid] if dates_all is not None else None)
        nb = len(blocks) if blocks is not None else 0
        m = len(d_i)
        # Bootstrap the mean of d_i (block over dates when available)
        boot_means = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            if blocks is not None:
                idx = np.concatenate([blocks[k] for k in np.random.randint(0, nb, nb)])
            else:
                idx = np.random.randint(0, m, m)
            boot_means[b] = d_i[idx].mean()
        ci_low = float(np.percentile(boot_means, 100 * alpha / 2))
        ci_high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        is_significant = not (ci_low <= 0.0 <= ci_high)
        return is_significant, ci_low, ci_high

    # --- Fallback: resample full data and recompute score (BSS, spread, etc.) ---
    scalar_threshold = float(np.nanmean(thr_np))
    blocks = _date_blocks(dates_all)
    nb = len(blocks) if blocks is not None else 0
    boot_diffs = []
    for _ in range(n_bootstrap):
        if blocks is not None:
            idx = np.concatenate([blocks[k] for k in np.random.randint(0, nb, nb)])
        else:
            idx = np.random.choice(n, n, replace=True)
        obs_b = xr.DataArray(obs_np[idx], dims=['sample'])
        fcst1_b = xr.DataArray(fc1_np[idx], dims=['sample', 'ensemble'])
        fcst2_b = xr.DataArray(fc2_np[idx], dims=['sample', 'ensemble'])
        boot_thr = thr_np[idx]

        val1 = _compute_single_score(score_name, fcst1_b, obs_b, boot_thr, event_type, tw_qs_alphas)
        val2 = _compute_single_score(score_name, fcst2_b, obs_b, boot_thr, event_type, tw_qs_alphas)

        if not (np.isnan(val1) or np.isnan(val2)):
            boot_diffs.append(val2 - val1)

    if len(boot_diffs) < n_bootstrap * 0.3:
        return False, np.nan, np.nan

    ci_low = float(np.percentile(boot_diffs, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))
    is_significant = not (ci_low <= 0.0 <= ci_high)
    return is_significant, ci_low, ci_high


def _process_single_day(day, day_data, threshold, event_type, all_scores, selected_scores,
                        threshold_method, threshold_percentile,
                        bootstrap_enabled, n_boot, confidence, extreme_only_basic=False,
                        tw_qs_alphas=None):
    """Process scores and bootstrap for a single forecast day (used by parallel executor)."""
    import pandas as pd
    steps_in_day = sorted(day_data['step'].unique())
    step_range = f"{int(min(steps_in_day))}-{int(max(steps_in_day))}h"

    day_threshold = threshold
    if threshold_method == 'dataset_climatology':
        day_threshold = np.percentile(day_data['obs_value'].dropna(), threshold_percentile)
    elif isinstance(threshold, pd.Series):
        # Per-station threshold from local_obs_climatology — subset to rows with valid values
        day_thr_series = threshold.loc[day_data.index]
        valid_thr = day_thr_series.notna()
        if not valid_thr.any():
            return None
        day_data = day_data.loc[valid_thr].copy()
        day_threshold = day_thr_series.loc[valid_thr].values  # numpy array
        # Store per-row thresholds as a column so calculate_ensemble_scores can use them
        day_data['_obs_threshold'] = day_threshold

    # Count exceedances using per-row thresholds (or scalar)
    obs_vals = day_data['obs_value'].values
    if isinstance(day_threshold, np.ndarray):
        n_exceedances = int(np.sum(obs_vals >= day_threshold) if event_type == 'above'
                           else np.sum(obs_vals <= day_threshold))
        threshold_scalar = float(np.nanmean(day_threshold))
    else:
        n_exceedances = int(np.sum(obs_vals >= day_threshold) if event_type == 'above'
                           else np.sum(obs_vals <= day_threshold))
        threshold_scalar = float(day_threshold)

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
    # (e.g. tw_quantile_score_q095). run_step6/score_single_day_file already list them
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

    if bootstrap_enabled:
        for score_name in selected_scores:
            is_sig, diff_ci_low, diff_ci_high = bootstrap_paired_significance(
                day_data, day_threshold, event_type, score_name, n_boot, confidence,
                tw_qs_alphas=tw_qs_alphas)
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

    bootstrap_cfg = config.get('bootstrap', {})
    bootstrap_enabled = bootstrap_cfg.get('enabled', False)
    n_boot = bootstrap_cfg.get('n_samples', 100)
    confidence = bootstrap_cfg.get('confidence_level', 0.95)

    extreme_only_basic = cfg.get('extreme_only_basic_scores', False)
    tw_qs_alphas = cfg.get('tw_qs_alphas')

    _thr_cfg = config.get('threshold', {})
    threshold_method = _thr_cfg.get('method', 'fixed')
    threshold_percentile = (
        _thr_cfg.get('local_obs_climatology', {}).get('percentile') or
        _thr_cfg.get('dataset_climatology', {}).get('percentile') or
        _thr_cfg.get('station_climatology', {}).get('percentile') or
        99
    )

    if 'BSS' in all_scores or 'CRPSS' in all_scores:
        add_climatology_reference(config, day_data, event_type)

    return _process_single_day(
        day, day_data, threshold, event_type,
        all_scores, selected_scores,
        threshold_method, threshold_percentile,
        bootstrap_enabled, n_boot, confidence, extreme_only_basic,
        tw_qs_alphas=tw_qs_alphas,
    )


def aggregate_day_results(day_results, model_names):
    """Build (overall_scores, results) from a list of per-day score dicts.

    This is the counterpart of run_step6_ensemble for the streaming path:
    run_step6_ensemble builds day_results internally; here we receive them
    already computed (one per day file) and just aggregate.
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


def run_step6_ensemble(config, data, threshold, event_type, model_names):
    """
    Execute Step 6 for ensemble verification.
    Returns (overall_scores, results) in the same format as det_scores.run_step6.
    """
    print("\n" + "="*80)
    print("STEP 6: CALCULATE ENSEMBLE VERIFICATION SCORES")
    print("="*80)
    
    cfg = config.get('scores', {})
    selected_scores = _resolve_selected_scores(cfg, event_type)
    
    # Also compute basic ensemble mean statistics
    extra_scores = ['ens_mean_bias', 'ens_mean_mae', 'ens_mean_rmse', 'ens_mean_rmse_fair',
                    'ens_spread', 'spread_skill_ratio', 'extreme_spread_skill_ratio',
                    'count_hits_pct', 'count_misses_pct', 'count_FA_pct']
    all_scores = selected_scores + extra_scores
    
    print(f"\nComparing two ensemble forecast models:")
    print(f"  Model 1: {model_names['fc1_name']}")
    print(f"  Model 2: {model_names['fc2_name']}")
    import pandas as pd
    if isinstance(threshold, pd.Series):
        thr_display = f"per-station (mean {float(threshold.mean()):.4f})"
    else:
        thr_display = f"{float(threshold):.4f}"
    print(f"  Threshold: {thr_display} ({event_type})")
    print(f"\nEnsemble scores to calculate:")
    for s in all_scores:
        print(f"  - {s}")
    
    # Bootstrap config
    bootstrap_cfg = config.get('bootstrap', {})
    bootstrap_enabled = bootstrap_cfg.get('enabled', False)
    n_boot = bootstrap_cfg.get('n_samples', 100)
    confidence = bootstrap_cfg.get('confidence_level', 0.95)
    
    # Conditional verification option: restrict bias/MAE/RMSE/spread to extreme cases
    extreme_only_basic = cfg.get('extreme_only_basic_scores', False)
    tw_qs_alphas = cfg.get('tw_qs_alphas')
    if extreme_only_basic:
        print(f"  (bias/MAE/RMSE/spread computed on extreme cases only: obs {event_type} threshold)")
    
    # Skip overall scores — only per-day (heatmap box) scores are needed
    print("\n  Skipping overall scores (only per-day scores needed for heatmap)")
    scores_fc1 = {}
    scores_fc2 = {}
    
    # Scores by forecast day (parallelized across days)
    print("\n" + "-"*40)
    print("Scores by Forecast Day (parallel):")
    print("-"*40)
    
    if 'forecast_day' not in data.columns:
        data = data.copy()
        data['forecast_day'] = ((data['step'] - 1) / 24).astype(int) + 1
    
    threshold_method = config['threshold']['method']
    # Resolve threshold percentile from whichever method is configured.
    # Used for BSS reference: p_c = percentile/100 by climatological definition.
    _thr_cfg = config['threshold']
    threshold_percentile = (
        _thr_cfg.get('local_obs_climatology', {}).get('percentile') or
        _thr_cfg.get('dataset_climatology', {}).get('percentile') or
        _thr_cfg.get('station_climatology', {}).get('percentile') or
        99
    )
    
    if 'BSS' in all_scores or 'CRPSS' in all_scores:
        add_climatology_reference(config, data, event_type)  # adds two columns in place

    days = sorted(data['forecast_day'].unique())
    # Cap at 4 workers: each worker receives a copy of ~600 MB day_data, so
    # spawning more than 4 at once can spike memory by several GB.
    n_workers = min(4, len(days), max(1, os.cpu_count() or 1))
    print(f"\n  Processing {len(days)} forecast days using {n_workers} parallel workers...")
    
    results_by_day = []
    try:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {}
            for day in days:
                day_data = data[data['forecast_day'] == day].copy()
                future = executor.submit(
                    _process_single_day,
                    day, day_data, threshold, event_type,
                    all_scores, selected_scores,
                    threshold_method, threshold_percentile,
                    bootstrap_enabled, n_boot, confidence, extreme_only_basic,
                    tw_qs_alphas
                )
                futures[future] = day
            
            for future in as_completed(futures):
                day = futures[future]
                try:
                    day_scores = future.result()
                    if day_scores is None:
                        print(f"  Day {day}: skipped (no valid thresholds)")
                        continue
                    results_by_day.append(day_scores)
                    print(f"  Day {day} ({day_scores['step_range']}): n={day_scores['n_samples']:,} ✓")
                except Exception as e:
                    print(f"  Day {day}: ERROR - {e}")
    except Exception as e:
        # Fallback to sequential processing
        print(f"  Parallel processing failed ({e}), falling back to sequential...")
        results_by_day = []
        for day in days:
            day_data = data[data['forecast_day'] == day].copy()
            day_scores = _process_single_day(
                day, day_data, threshold, event_type,
                all_scores, selected_scores,
                threshold_method, threshold_percentile,
                bootstrap_enabled, n_boot, confidence, extreme_only_basic,
                tw_qs_alphas
            )
            if day_scores is None:
                print(f"  Day {day}: skipped (no valid thresholds)")
                continue
            results_by_day.append(day_scores)
            print(f"  Day {day} ({day_scores['step_range']}): n={day_scores['n_samples']:,}")
    
    results_by_day.sort(key=lambda x: x['forecast_day'])
    results = {'by_leadtime': pd.DataFrame(results_by_day)}
    
    # Build overall_scores from per-day averages (no separate overall computation)
    overall_scores = {
        'model1_name': model_names['fc1_name'],
        'model2_name': model_names['fc2_name'],
    }
    df_days = results['by_leadtime']
    for score_name in all_scores:
        col_fc1 = f'{score_name}_fc1'
        col_fc2 = f'{score_name}_fc2'
        if col_fc1 in df_days.columns:
            overall_scores[col_fc1] = df_days[col_fc1].mean()
            overall_scores[col_fc2] = df_days[col_fc2].mean()
            overall_scores[f'{score_name}_diff'] = overall_scores[col_fc2] - overall_scores[col_fc1]
        else:
            overall_scores[col_fc1] = np.nan
            overall_scores[col_fc2] = np.nan
            overall_scores[f'{score_name}_diff'] = np.nan
    
    # twCRPS decomposition columns (present as per-day columns but not in all_scores).
    for score_name in ('twCRPS_hits', 'twCRPS_misses', 'twCRPS_FA',
                       'twCRPS_accuracy', 'twCRPS_spread'):
        col_fc1 = f'{score_name}_fc1'
        col_fc2 = f'{score_name}_fc2'
        if col_fc1 in df_days.columns:
            overall_scores[col_fc1] = df_days[col_fc1].mean()
            overall_scores[col_fc2] = df_days[col_fc2].mean()
            overall_scores[f'{score_name}_diff'] = overall_scores[col_fc2] - overall_scores[col_fc1]

    overall_scores['n_samples'] = int(df_days['n_samples'].sum()) if 'n_samples' in df_days.columns else 0
    
    print("\n✓ Step 6 (ensemble) complete")
    return overall_scores, results