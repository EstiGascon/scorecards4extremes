"""
STEP 6: CALCULATE VERIFICATION SCORES
======================================
Scores for deterministic forecasts:
  - ETS, PSS, POD, FAR, SEDI, EDI
  - twMAE, twRMSE
  - bias, MAE, RMSE, correlation
  - SEEPS (precipitation)

Both models are scored on the same rows. Significance: see bootstrap.py.
Ensemble forecasts: see ens_scores.py.
"""

import numpy as np
import pandas as pd

import bootstrap
from utils import station_key


def calculate_contingency_table(fc_binary, obs_binary):
    """Calculate contingency table"""
    hits = np.sum((fc_binary == 1) & (obs_binary == 1))
    misses = np.sum((fc_binary == 0) & (obs_binary == 1))
    false_alarms = np.sum((fc_binary == 1) & (obs_binary == 0))
    correct_negatives = np.sum((fc_binary == 0) & (obs_binary == 0))
    return hits, misses, false_alarms, correct_negatives


def _nan_mask(forecast, observation):
    """Return boolean mask of valid (non-NaN) pairs."""
    return ~(np.isnan(forecast) | np.isnan(observation))


def _same_precision(forecast, observation, threshold):
    """Cast forecast, observation and threshold to float32 before event tests.

    Observations/forecasts are stored as float32 in the extraction parquet, while
    climatology thresholds are read as float64. Comparing them in mixed precision
    makes exact ties (e.g. obs = T = -4.1, common at 0.1 degC / 0.1 mm resolution)
    depend on rounding: float32(-4.1) = -4.0999999 > -4.1, so the tie was not
    counted as an event. In a common precision a tie is always an event (>= / <=).
    """
    as32 = lambda a: (np.asarray(a, dtype=np.float32) if np.ndim(a)
                      else np.float32(a))
    return as32(forecast), as32(observation), as32(threshold)


def calculate_ets(forecast, observation, threshold, event_type):
    """Equitable Threat Score"""
    forecast, observation, threshold = _same_precision(forecast, observation, threshold)
    valid = _nan_mask(forecast, observation)
    fc_v, obs_v = forecast[valid], observation[valid]
    thr_v = threshold[valid] if isinstance(threshold, np.ndarray) else threshold
    if len(fc_v) == 0:
        return np.nan
    if event_type == 'below':
        fc_binary = (fc_v <= thr_v).astype(int)
        obs_binary = (obs_v <= thr_v).astype(int)
    else:
        fc_binary = (fc_v >= thr_v).astype(int)
        obs_binary = (obs_v >= thr_v).astype(int)
    
    hits, misses, false_alarms, cn = calculate_contingency_table(fc_binary, obs_binary)
    total = len(fc_binary)
    hits_random = (hits + misses) * (hits + false_alarms) / total
    denominator = hits + misses + false_alarms - hits_random
    return (hits - hits_random) / denominator if denominator > 0 else np.nan


def calculate_pss(forecast, observation, threshold, event_type):
    """Peirce Skill Score"""
    forecast, observation, threshold = _same_precision(forecast, observation, threshold)
    valid = _nan_mask(forecast, observation)
    fc_v, obs_v = forecast[valid], observation[valid]
    thr_v = threshold[valid] if isinstance(threshold, np.ndarray) else threshold
    if len(fc_v) == 0:
        return np.nan
    if event_type == 'below':
        fc_binary = (fc_v <= thr_v).astype(int)
        obs_binary = (obs_v <= thr_v).astype(int)
    else:
        fc_binary = (fc_v >= thr_v).astype(int)
        obs_binary = (obs_v >= thr_v).astype(int)
    
    hits, misses, false_alarms, cn = calculate_contingency_table(fc_binary, obs_binary)
    # Not defined without observed events (or without non-events), like POD and SEDI.
    if hits + misses == 0 or false_alarms + cn == 0:
        return np.nan
    return hits / (hits + misses) - false_alarms / (false_alarms + cn)


def _hit_rate_false_alarm_rate(forecast, observation, threshold, event_type):
    """Return (H, F) = (hit rate = POD, false-alarm rate = POFD) from the 2x2 table.

    H and F are the two quantities the extremal-dependence indices (EDI/SEDI) are
    built from. Returns (nan, nan) if there are no valid pairs or an empty margin.
    """
    forecast, observation, threshold = _same_precision(forecast, observation, threshold)
    valid = _nan_mask(forecast, observation)
    fc_v, obs_v = forecast[valid], observation[valid]
    thr_v = threshold[valid] if isinstance(threshold, np.ndarray) else threshold
    if len(fc_v) == 0:
        return np.nan, np.nan
    if event_type == 'below':
        fc_binary = (fc_v <= thr_v).astype(int)
        obs_binary = (obs_v <= thr_v).astype(int)
    else:
        fc_binary = (fc_v >= thr_v).astype(int)
        obs_binary = (obs_v >= thr_v).astype(int)
    hits, misses, false_alarms, cn = calculate_contingency_table(fc_binary, obs_binary)
    H = hits / (hits + misses) if (hits + misses) > 0 else np.nan
    F = false_alarms / (false_alarms + cn) if (false_alarms + cn) > 0 else np.nan
    return H, F


def calculate_sedi(forecast, observation, threshold, event_type):
    """Symmetric Extremal Dependence Index (Ferro & Stephenson, 2011).

        SEDI = [ln F - ln H - ln(1-F) + ln(1-H)] / [ln F + ln H + ln(1-F) + ln(1-H)]

    with H = hit rate (POD) and F = false-alarm rate (POFD). Unlike ETS/PSS, SEDI does
    NOT degenerate to a trivial value as the event base rate -> 0, so it is the
    recommended categorical score for rare/extreme events. Range (-1, 1];
    0 = no skill, 1 = perfect.

    IMPORTANT (bias caveat): EDI/SEDI are only base-rate independent when the forecast
    frequency bias B = (H_count+F_count)/(H_count+M_count) is ~ 1. The forecasts scored
    here are NOT bias-corrected, so a SEDI difference between two models reflects BOTH
    their discrimination and their frequency-bias behaviour. Read it as a joint statement,
    and cross-check with the frequency bias / base-rate columns. See docs/USER_GUIDE.md.
    """
    H, F = _hit_rate_false_alarm_rate(forecast, observation, threshold, event_type)
    if np.isnan(H) or np.isnan(F):
        return np.nan
    # Logs blow up at the margins (H or F equal to 0 or 1) -> undefined, return NaN.
    if H in (0.0, 1.0) or F in (0.0, 1.0):
        return np.nan
    num = np.log(F) - np.log(H) - np.log(1.0 - F) + np.log(1.0 - H)
    den = np.log(F) + np.log(H) + np.log(1.0 - F) + np.log(1.0 - H)
    return num / den if den != 0 else np.nan


def calculate_edi(forecast, observation, threshold, event_type):
    """Extremal Dependence Index (Ferro & Stephenson, 2011).

        EDI = [ln F - ln H] / [ln F + ln H]

    with H = hit rate (POD) and F = false-alarm rate (POFD). Non-degenerate for rare
    events like SEDI, but (unlike SEDI) it is not symmetric under swapping events with
    non-events and is easier to hedge; reported alongside SEDI as a cross-check.
    Range (-1, 1]; 0 = no skill, 1 = perfect. Same frequency-bias caveat as SEDI.
    """
    H, F = _hit_rate_false_alarm_rate(forecast, observation, threshold, event_type)
    if np.isnan(H) or np.isnan(F):
        return np.nan
    if H in (0.0, 1.0) or F in (0.0, 1.0):
        return np.nan
    num = np.log(F) - np.log(H)
    den = np.log(F) + np.log(H)
    return num / den if den != 0 else np.nan


# Per-row quantities whose sums determine every score of score_from_sums().
_ROW_STATS = ('n', 'err', 'abs_err', 'sq_err', 'fc', 'obs', 'fc2', 'obs2', 'fc_obs',
              'hit', 'miss', 'fa', 'cn', 'tw_abs', 'tw_sq')


def row_statistics(forecast, observation, threshold, event_type):
    """Per-row terms (rows x len(_ROW_STATS)) of the scores, for the bootstrap."""
    fc = np.asarray(forecast, dtype=np.float64)
    ob = np.asarray(observation, dtype=np.float64)
    thr = np.asarray(threshold, dtype=np.float64)
    fc32, ob32, thr32 = _same_precision(forecast, observation, threshold)
    if event_type == 'below':
        fc_ev, ob_ev = fc32 <= thr32, ob32 <= thr32
        tw = np.minimum(fc, thr) - np.minimum(ob, thr)
    else:
        fc_ev, ob_ev = fc32 >= thr32, ob32 >= thr32
        tw = np.maximum(fc, thr) - np.maximum(ob, thr)
    err = fc - ob
    centre = ob.mean() if len(ob) else 0.0      # correlation: avoid loss of precision
    f0, o0 = fc - centre, ob - centre
    return np.column_stack([np.ones(len(fc)), err, np.abs(err), err ** 2, f0, o0, f0 ** 2, o0 ** 2, f0 * o0,
                            ob_ev & fc_ev, ob_ev & ~fc_ev, ~ob_ev & fc_ev, ~ob_ev & ~fc_ev,
                            np.abs(tw), tw ** 2]).astype(np.float64)


def score_from_sums(score_name, sums):
    """Score from the sums of row_statistics() (last axis); NaN where not defined, None if unknown."""
    s = {k: sums[..., i] for i, k in enumerate(_ROW_STATS)}
    n, hit, miss, fa, cn = (s[k] for k in ('n', 'hit', 'miss', 'fa', 'cn'))
    with np.errstate(divide='ignore', invalid='ignore'):
        if score_name == 'bias':
            return s['err'] / n
        if score_name == 'mae':
            return s['abs_err'] / n
        if score_name == 'rmse':
            return np.sqrt(s['sq_err'] / n)
        if score_name == 'twMAE':
            return s['tw_abs'] / n
        if score_name == 'twRMSE':
            return np.sqrt(s['tw_sq'] / n)
        if score_name == 'correlation':
            cov = s['fc_obs'] - s['fc'] * s['obs'] / n
            return cov / np.sqrt((s['fc2'] - s['fc'] ** 2 / n) * (s['obs2'] - s['obs'] ** 2 / n))
        if score_name == 'ETS':
            random_hits = (hit + miss) * (hit + fa) / n
            den = hit + miss + fa - random_hits
            return np.where(den > 0, (hit - random_hits) / den, np.nan)
        H = np.where(hit + miss > 0, hit / (hit + miss), np.nan)
        F = np.where(fa + cn > 0, fa / (fa + cn), np.nan)
        if score_name == 'POD':
            return H
        if score_name == 'FAR':
            return np.where(hit + fa > 0, fa / (hit + fa), np.nan)
        if score_name == 'PSS':
            return H - F
        if score_name in ('SEDI', 'EDI'):
            inside = (H > 0) & (H < 1) & (F > 0) & (F < 1)
            H, F = np.where(inside, H, np.nan), np.where(inside, F, np.nan)
            num, den = np.log(F) - np.log(H), np.log(F) + np.log(H)
            if score_name == 'SEDI':
                num, den = num - np.log(1 - F) + np.log(1 - H), den + np.log(1 - F) + np.log(1 - H)
            return np.where(den != 0, num / den, np.nan)
    return None


def calculate_pod(forecast, observation, threshold, event_type):
    """Probability of Detection"""
    forecast, observation, threshold = _same_precision(forecast, observation, threshold)
    valid = _nan_mask(forecast, observation)
    fc_v, obs_v = forecast[valid], observation[valid]
    thr_v = threshold[valid] if isinstance(threshold, np.ndarray) else threshold
    if len(fc_v) == 0:
        return np.nan
    if event_type == 'below':
        fc_binary = (fc_v <= thr_v).astype(int)
        obs_binary = (obs_v <= thr_v).astype(int)
    else:
        fc_binary = (fc_v >= thr_v).astype(int)
        obs_binary = (obs_v >= thr_v).astype(int)
    
    hits, misses, _, _ = calculate_contingency_table(fc_binary, obs_binary)
    return hits / (hits + misses) if (hits + misses) > 0 else np.nan


def calculate_far(forecast, observation, threshold, event_type):
    """False Alarm Ratio"""
    forecast, observation, threshold = _same_precision(forecast, observation, threshold)
    valid = _nan_mask(forecast, observation)
    fc_v, obs_v = forecast[valid], observation[valid]
    thr_v = threshold[valid] if isinstance(threshold, np.ndarray) else threshold
    if len(fc_v) == 0:
        return np.nan
    if event_type == 'below':
        fc_binary = (fc_v <= thr_v).astype(int)
        obs_binary = (obs_v <= thr_v).astype(int)
    else:
        fc_binary = (fc_v >= thr_v).astype(int)
        obs_binary = (obs_v >= thr_v).astype(int)
    
    hits, _, false_alarms, _ = calculate_contingency_table(fc_binary, obs_binary)
    return false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else np.nan


def calculate_twmae(forecast, observation, threshold, event_type):
    """Threshold-weighted MAE using the chaining function v(x) = max(x, T) for upper tail
    (min for lower tail). Applied to all samples, same framework as twCRPS.
    twMAE = mean |v(fc) - v(obs)|
    """
    valid = ~(np.isnan(forecast) | np.isnan(observation))
    if isinstance(threshold, np.ndarray):
        valid &= ~np.isnan(threshold)  # keep only rows with a valid (non-NaN) threshold
    if event_type == 'below':
        fc_v = np.minimum(forecast[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
        obs_v = np.minimum(observation[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
    else:
        fc_v = np.maximum(forecast[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
        obs_v = np.maximum(observation[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
    if len(fc_v) == 0:
        return np.nan
    return float(np.mean(np.abs(fc_v - obs_v)))


def calculate_twmae_components(forecast, observation, threshold, event_type):
    """Decompose twMAE into hit / miss / false-alarm contributions.

    For the upper tail (event_type='above'):
      Hits  (obs≥T, fc≥T) : cost = |fc − obs|,  contribution = n_hits/N   × mean_cost
      Misses(obs≥T, fc<T) : cost = obs − T,       contribution = n_misses/N × mean_cost
      FAs   (obs<T, fc≥T) : cost = fc  − T,       contribution = n_FA/N    × mean_cost
      CNs   (obs<T, fc<T) : cost = 0              → zero contribution

    The three contributions sum exactly to twMAE.
    Works with scalar or per-station NumPy array threshold.
    """
    valid = ~(np.isnan(forecast) | np.isnan(observation))
    if isinstance(threshold, np.ndarray):
        valid &= ~np.isnan(threshold)
        fc_v  = forecast[valid];  obs_v = observation[valid];  T_v = threshold[valid]
    else:
        fc_v  = forecast[valid];  obs_v = observation[valid];  T_v = threshold

    N = len(obs_v)
    nan_result = {'twMAE_hits': np.nan, 'twMAE_misses': np.nan, 'twMAE_FA': np.nan}
    if N == 0:
        return nan_result

    # Event classification in a common precision (see _same_precision); the
    # costs below keep the input precision so the parts still sum to twMAE.
    fc_c, obs_c, T_c = _same_precision(fc_v, obs_v, T_v)
    if event_type == 'below':
        hit_m  = (obs_c <= T_c) & (fc_c <= T_c)
        miss_m = (obs_c <= T_c) & (fc_c >  T_c)
        fa_m   = (obs_c >  T_c) & (fc_c <= T_c)
        T_miss = T_v[miss_m] if isinstance(T_v, np.ndarray) else T_v
        T_fa   = T_v[fa_m]   if isinstance(T_v, np.ndarray) else T_v
        hit_cost  = float(np.mean(np.abs(fc_v[hit_m] - obs_v[hit_m]))) if hit_m.sum() > 0 else 0.0
        miss_cost = float(np.mean(T_miss - obs_v[miss_m]))              if miss_m.sum() > 0 else 0.0
        # FA cost: chaining function gives |min(fc,T) - min(obs,T)| = T - fc  (fc<=T, obs>T)
        fa_cost   = float(np.mean(T_fa - fc_v[fa_m]))                   if fa_m.sum()  > 0 else 0.0
    else:
        hit_m  = (obs_c >= T_c) & (fc_c >= T_c)
        miss_m = (obs_c >= T_c) & (fc_c <  T_c)
        fa_m   = (obs_c <  T_c) & (fc_c >= T_c)
        T_miss = T_v[miss_m] if isinstance(T_v, np.ndarray) else T_v
        T_fa   = T_v[fa_m]   if isinstance(T_v, np.ndarray) else T_v
        hit_cost  = float(np.mean(np.abs(fc_v[hit_m] - obs_v[hit_m]))) if hit_m.sum() > 0 else 0.0
        miss_cost = float(np.mean(obs_v[miss_m] - T_miss))             if miss_m.sum() > 0 else 0.0
        # FA cost: chaining function gives |max(fc,T) - max(obs,T)| = fc - T  (fc>=T, obs<T)
        fa_cost   = float(np.mean(fc_v[fa_m]   - T_fa))                if fa_m.sum()  > 0 else 0.0

    return {
        # Total budget contributions (n_cases/N × per-case cost) — sum to twMAE
        'twMAE_hits':   hit_cost  * hit_m.sum()  / N,
        'twMAE_misses': miss_cost * miss_m.sum() / N,
        'twMAE_FA':     fa_cost   * fa_m.sum()   / N,
        # Per-case conditional metrics — intuitive for heatmap comparison
        # lower = better; show model quality *given* that category occurred
        'twMAE_hit_mae':       hit_cost  if hit_m.sum()  > 0 else np.nan,  # |fc-obs| at hits
        'twMAE_miss_severity': miss_cost if miss_m.sum() > 0 else np.nan,  # how extreme missed events were
        'twMAE_fa_severity':   fa_cost   if fa_m.sum()   > 0 else np.nan,  # how extreme false alarms were
    }


def calculate_twrmse(forecast, observation, threshold, event_type):
    """Threshold-weighted RMSE using the chaining function v(x) = max(x, T) for upper tail
    (min for lower tail). Applied to all samples, same framework as twCRPS.
    twRMSE = sqrt(mean (v(fc) - v(obs))^2)
    """
    valid = ~(np.isnan(forecast) | np.isnan(observation))
    if isinstance(threshold, np.ndarray):
        valid &= ~np.isnan(threshold)  # keep only rows with a valid threshold (matches twMAE)
    if event_type == 'below':
        fc_v = np.minimum(forecast[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
        obs_v = np.minimum(observation[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
    else:
        fc_v = np.maximum(forecast[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
        obs_v = np.maximum(observation[valid], threshold[valid] if isinstance(threshold, np.ndarray) else threshold)
    if len(fc_v) == 0:
        return np.nan
    return float(np.sqrt(np.mean((fc_v - obs_v) ** 2)))


def calculate_seeps(forecast, observation, station_ids, dry_threshold=0.2, min_obs=30):
    """SEEPS — Stable Equitable Error in Probability Space (Rodwell et al. 2010).

    PRECIPITATION ONLY. Uses the validated penalty matrix from ``scores.categorical.seeps``
    (Rodwell Eq. 15), with the three categories dry / light / heavy. For each station the
    climatological dry probability p1 and the light/heavy boundary are estimated from THAT
    station's observations in the current evaluation cell. This is an *in-sample*,
    station-specific climatology (self-contained, no external files); a long external
    reference (e.g. from ``diagnostics/climatology/build_tp24_climatology.py``) would be more
    rigorous and is the recommended upgrade. Stations with p1 outside [0.1, 0.85] (Rodwell
    stability range) or with fewer than ``min_obs`` values are dropped.

    ``dry_threshold`` (default 0.2) is the dry/wet boundary in the obs units (mm for tp24).
    Negatively oriented: lower = better. Returns the mean SEEPS over retained station-date
    pairs, or NaN if no station qualifies.
    """
    import pandas as pd
    import xarray as xr
    from scores.categorical import seeps as _seeps_fn

    fc = np.asarray(forecast, dtype=float)
    ob = np.asarray(observation, dtype=float)
    st = np.asarray(station_ids)
    valid = ~(np.isnan(fc) | np.isnan(ob))
    fc, ob, st = fc[valid], ob[valid], st[valid]
    if len(ob) < min_obs:
        return np.nan

    # Per-station in-sample precip climatology: p1 (dry prob) and light/heavy boundary.
    df = pd.DataFrame({'st': st, 'ob': ob})
    p1_map, tlh_map = {}, {}
    for s, g in df.groupby('st'):
        o = g['ob'].values
        if len(o) < min_obs:
            continue
        p1 = float(np.mean(o <= dry_threshold))
        if not (0.1 <= p1 <= 0.85):          # Rodwell stability range
            continue
        p3 = (1.0 - p1) / 3.0                 # heavy-category probability
        tlh = float(np.quantile(o, 1.0 - p3))  # boundary at the (2+p1)/3 climatological quantile
        if tlh <= dry_threshold:
            continue
        p1_map[s] = p1
        tlh_map[s] = tlh
    if not p1_map:
        return np.nan

    keep = np.array([s in p1_map for s in st])
    if keep.sum() < min_obs:
        return np.nan
    fc_k, ob_k, st_k = fc[keep], ob[keep], st[keep]
    p1_arr = np.array([p1_map[s] for s in st_k])
    tlh_arr = np.array([tlh_map[s] for s in st_k])
    try:
        res = _seeps_fn(
            xr.DataArray(fc_k, dims=['s']),
            xr.DataArray(ob_k, dims=['s']),
            prob_dry=xr.DataArray(p1_arr, dims=['s']),
            light_heavy_threshold=xr.DataArray(tlh_arr, dims=['s']),
            dry_light_threshold=dry_threshold,
        )
        return float(np.asarray(res.values))
    except Exception as e:
        print(f"    SEEPS error: {e}")
        return np.nan


def seeps_pointwise(forecast, observation, prob_dry, light_heavy, dry_threshold=0.2):
    """SEEPS penalty for each forecast/observation pair, given an external
    (climatological) dry probability and light/heavy boundary per pair.
    Uses scores.categorical.seeps (Rodwell et al. 2010, Eq. 15). NaN where any
    input is missing or prob_dry is outside the stability range [0.1, 0.85]."""
    import xarray as xr
    from scores.categorical import seeps as _seeps_fn

    fc = np.asarray(forecast, dtype=float)
    ob = np.asarray(observation, dtype=float)
    p1 = np.asarray(prob_dry, dtype=float)
    tlh = np.asarray(light_heavy, dtype=float)
    out = np.full(len(fc), np.nan)
    ok = ~(np.isnan(fc) | np.isnan(ob) | np.isnan(p1) | np.isnan(tlh))
    if not ok.any():
        return out
    res = _seeps_fn(xr.DataArray(fc[ok], dims=['s']), xr.DataArray(ob[ok], dims=['s']),
                    prob_dry=xr.DataArray(p1[ok], dims=['s']),
                    light_heavy_threshold=xr.DataArray(tlh[ok], dims=['s']),
                    dry_light_threshold=dry_threshold, mask_clim_extremes=True,
                    preserve_dims='all')
    out[ok] = np.asarray(res.values, dtype=float)
    return out


def calculate_all_scores(forecast, observation, threshold, event_type, selected_scores):
    """Calculate all requested scores"""
    scores = {}
    
    # Continuous scores
    if 'bias' in selected_scores:
        scores['bias'] = np.nanmean(forecast - observation)
    if 'mae' in selected_scores:
        scores['mae'] = np.nanmean(np.abs(forecast - observation))
    if 'rmse' in selected_scores:
        scores['rmse'] = np.sqrt(np.nanmean((forecast - observation) ** 2))
    if 'correlation' in selected_scores:
        valid = ~(np.isnan(forecast) | np.isnan(observation))
        if valid.sum() > 2:
            scores['correlation'] = np.corrcoef(forecast[valid], observation[valid])[0, 1]
        else:
            scores['correlation'] = np.nan
    
    # Categorical scores
    if 'ETS' in selected_scores:
        scores['ETS'] = calculate_ets(forecast, observation, threshold, event_type)
    if 'PSS' in selected_scores:
        scores['PSS'] = calculate_pss(forecast, observation, threshold, event_type)
    if 'POD' in selected_scores:
        scores['POD'] = calculate_pod(forecast, observation, threshold, event_type)
    if 'FAR' in selected_scores:
        scores['FAR'] = calculate_far(forecast, observation, threshold, event_type)
    if 'SEDI' in selected_scores:
        scores['SEDI'] = calculate_sedi(forecast, observation, threshold, event_type)
    if 'EDI' in selected_scores:
        scores['EDI'] = calculate_edi(forecast, observation, threshold, event_type)
    
    # Threshold-weighted scores
    if 'twMAE' in selected_scores:
        scores['twMAE'] = calculate_twmae(forecast, observation, threshold, event_type)
        # Auto-compute hit / miss / FA decomposition alongside twMAE
        scores.update(calculate_twmae_components(forecast, observation, threshold, event_type))
    if 'twRMSE' in selected_scores:
        scores['twRMSE'] = calculate_twrmse(forecast, observation, threshold, event_type)
    
    scores['n_samples'] = len(forecast)
    
    return scores


def _significance_columns(replicates, confidence):
    """Output columns <score>_is_significant and <score>_diff_ci_low/high.

    `replicates` is {score: (replicates of model 1, replicates of model 2)}. The interval is that of
    <score>_diff = model 2 - model 1. For the bias the flag refers to the change in |bias|, which is
    the quantity shown in the scorecards (a bias of -0.3 and one of +0.3 are equally good).
    """
    out = {}
    for name, (r1, r2) in replicates.items():
        significant, low, high = bootstrap.confidence_interval(r2 - r1, confidence)
        if name == 'bias':
            significant = bootstrap.confidence_interval(np.abs(r2) - np.abs(r1), confidence)[0]
        out[f'{name}_is_significant'] = significant
        out[f'{name}_diff_ci_low'] = low
        out[f'{name}_diff_ci_high'] = high
    return out


def run_step6(config, data, threshold, event_type, model_names):
    """
    Execute Step 6: Calculate Verification Scores
    Returns overall scores and stratified results for BOTH models
    """
    print("\n" + "="*80)
    print("STEP 6: CALCULATE VERIFICATION SCORES")
    print("="*80)
    
    cfg = config['scores']
    selected_scores = cfg['deterministic']
    if 'SEEPS' in selected_scores and config.get('variable') != 'tp24':
        # SEEPS is a precipitation score (dry/light/heavy categories); meaningless otherwise.
        print(f"  NOTE: SEEPS is precipitation-only — skipped for variable '{config.get('variable')}'")
        selected_scores = [s for s in selected_scores if s != 'SEEPS']
    
    print(f"\nComparing two forecast models:")
    print(f"  Model 1: {model_names['fc1_name']}")
    print(f"  Model 2: {model_names['fc2_name']}")
    
    print(f"\nScores to calculate:")
    for score in selected_scores:
        print(f"  - {score}")
    
    # Note: overall scores will be computed as mean-of-per-leadtime scores
    # (not pooled across all data) to give equal weight to each lead time.
    boot_enabled, n_boot, confidence, seed = bootstrap.settings(config)
    if boot_enabled:
        print(f"\nBootstrap: {n_boot} samples, confidence {confidence}, seed {seed}")
    
    # Stratified scores
    stratify_by = cfg.get('stratify_by', ['lead_time'])
    results = {}
    
    if 'lead_time' in stratify_by:
        print("\n" + "-"*40)
        print("Scores by Forecast Day:")
        print("-"*40)
        
        # Group data by forecast day
        # Use forecast_day from data if available (from filename), otherwise calculate from step
        # Formula: day = ((step-1)//24)+1  →  1-24h=Day1, 25-48h=Day2, 49-72h=Day3, etc.
        if 'forecast_day' not in data.columns:
            # Fallback: calculate from step using consistent formula
            data['forecast_day'] = ((data['step'] - 1) / 24).astype(int) + 1
        
        # SEEPS with an external climatology (scores.seeps.climatology:
        # local_obs_climatology): per-row p1 / light-heavy boundary from the
        # 20-year obs climatology files. Default remains the in-sample version.
        seeps_cfg = cfg.get('seeps', {}) or {}
        seeps_ext = ('SEEPS' in selected_scores
                     and seeps_cfg.get('climatology') == 'local_obs_climatology')
        if seeps_ext:
            import threshold as _thr_mod
            seeps_p1, seeps_tlh = _thr_mod.compute_seeps_climatology(config, data)
            seeps_dry = float(seeps_cfg.get('dry_threshold', 0.2))

        results_by_day = []
        replicates_by_day = []
        for day in sorted(data['forecast_day'].unique()):
            day_data = data[data['forecast_day'] == day]

            # One sample for both models: rows with an observation, both forecasts and a
            # threshold. It is used for the scores, the counts and the bootstrap.
            common = day_data[['obs_value', 'fc1_value', 'fc2_value']].notna().all(axis=1).values
            if (~common).any():
                only1 = int((day_data['fc1_value'].notna() & day_data['fc2_value'].isna()).sum())
                only2 = int((day_data['fc2_value'].notna() & day_data['fc1_value'].isna()).sum())
                print(f"  Day {day}: {int((~common).sum()):,} rows with a missing value left out "
                      f"(model 2 missing: {only1:,}, model 1 missing: {only2:,})")
            if isinstance(threshold, pd.Series):       # per-row threshold aligned to the data index
                day_threshold = threshold.loc[day_data.index].values
                common &= ~np.isnan(day_threshold)
                day_threshold = day_threshold[common]
            else:
                day_threshold = threshold
            if not common.any():
                print(f"  Day {day}: no rows with both forecasts, an observation and a threshold, skipping")
                continue
            fc1_day = day_data['fc1_value'].values[common]
            fc2_day = day_data['fc2_value'].values[common]
            obs_day = day_data['obs_value'].values[common]
            dates_day = day_data['date'].values[common] if 'date' in day_data.columns else None

            # Get the step range for this day
            steps_in_day = sorted(day_data['step'].unique())
            step_range = f"{int(min(steps_in_day))}-{int(max(steps_in_day))}h"
            
            day_scores_fc1 = calculate_all_scores(fc1_day, obs_day, day_threshold, event_type, selected_scores)
            day_scores_fc2 = calculate_all_scores(fc2_day, obs_day, day_threshold, event_type, selected_scores)

            # SEEPS (precip only) needs per-station climatology, so it is computed here from
            # the FULL day_data (with station_id), independent of the extreme-threshold mask.
            seeps_rows = None
            if seeps_ext:
                _s1 = seeps_pointwise(day_data['fc1_value'].values, day_data['obs_value'].values,
                                      seeps_p1.loc[day_data.index].values,
                                      seeps_tlh.loc[day_data.index].values, seeps_dry)
                _s2 = seeps_pointwise(day_data['fc2_value'].values, day_data['obs_value'].values,
                                      seeps_p1.loc[day_data.index].values,
                                      seeps_tlh.loc[day_data.index].values, seeps_dry)
                _ok = ~(np.isnan(_s1) | np.isnan(_s2))   # identical sample for both models
                day_scores_fc1['SEEPS'] = float(np.mean(_s1[_ok])) if _ok.any() else np.nan
                day_scores_fc2['SEEPS'] = float(np.mean(_s2[_ok])) if _ok.any() else np.nan
                seeps_rows = (_s1[_ok], _s2[_ok],
                              day_data['date'].values[_ok] if 'date' in day_data.columns else None)
            elif 'SEEPS' in selected_scores:
                # Stations are identified by their position: station_id can be a row number.
                _st = station_key(day_data).values
                day_scores_fc1['SEEPS'] = calculate_seeps(day_data['fc1_value'].values, day_data['obs_value'].values, _st)
                day_scores_fc2['SEEPS'] = calculate_seeps(day_data['fc2_value'].values, day_data['obs_value'].values, _st)

            # Count exceedances (obs crossing the threshold)
            _, _obs32, _thr32 = _same_precision(obs_day, obs_day, day_threshold)
            if event_type == 'below':
                n_exceedances = int(np.sum(_obs32 <= _thr32))
            else:
                n_exceedances = int(np.sum(_obs32 >= _thr32))

            # Combine scores
            # For per-station thresholds (array), store mean for reporting
            threshold_scalar = float(np.nanmean(day_threshold)) if isinstance(day_threshold, np.ndarray) else day_threshold
            day_scores = {
                'forecast_day': day,
                'step_range': step_range,
                'lead_time': int(np.mean(steps_in_day)),  # Representative lead time for plotting
                'threshold': threshold_scalar,
                'n_exceedances': n_exceedances,
            }
            for score_name in selected_scores:
                day_scores[f'{score_name}_fc1'] = day_scores_fc1.get(score_name, np.nan)
                day_scores[f'{score_name}_fc2'] = day_scores_fc2.get(score_name, np.nan)
                day_scores[f'{score_name}_diff'] = day_scores_fc2.get(score_name, np.nan) - day_scores_fc1.get(score_name, np.nan)

            # Auto-include twMAE decomposition components (computed whenever twMAE is scored)
            for comp in ('twMAE_hits', 'twMAE_misses', 'twMAE_FA'):
                if comp in day_scores_fc1:
                    day_scores[f'{comp}_fc1']  = day_scores_fc1[comp]
                    day_scores[f'{comp}_fc2']  = day_scores_fc2[comp]
                    day_scores[f'{comp}_diff'] = day_scores_fc2[comp] - day_scores_fc1[comp]

            if seeps_rows is not None:
                day_scores['SEEPS_n'] = int(len(seeps_rows[0]))

            # Step 7: paired date-block bootstrap of model 2 - model 1 (see bootstrap.py)
            if boot_enabled:
                sums1 = bootstrap.replicate_sums(row_statistics(fc1_day, obs_day, day_threshold, event_type),
                                                 dates_day, n_boot, seed)
                sums2 = bootstrap.replicate_sums(row_statistics(fc2_day, obs_day, day_threshold, event_type),
                                                 dates_day, n_boot, seed)
                replicates = {}
                for score_name in selected_scores:
                    b1 = score_from_sums(score_name, sums1)
                    if b1 is not None:
                        replicates[score_name] = (b1, score_from_sums(score_name, sums2))
                if seeps_rows is not None and len(seeps_rows[0]):
                    _s1, _s2, _d = seeps_rows
                    _r = bootstrap.replicate_sums(np.column_stack([_s1, _s2, np.ones(len(_s1))]), _d, n_boot, seed)
                    replicates['SEEPS'] = (_r[:, 0] / _r[:, 2], _r[:, 1] / _r[:, 2])
                day_scores.update(_significance_columns(replicates, confidence))
                replicates_by_day.append(replicates)
            day_scores['n_samples'] = day_scores_fc1['n_samples']
            
            results_by_day.append(day_scores)
            
            print(f"  Day {day} ({step_range}): n={day_scores['n_samples']}")
        
        results['by_leadtime'] = pd.DataFrame(results_by_day)
    
    # Combine overall scores as mean of per-leadtime scores
    by_lt_df = results.get('by_leadtime', pd.DataFrame())
    overall_scores = {
        'model1_name': model_names['fc1_name'],
        'model2_name': model_names['fc2_name']
    }
    for score_name in selected_scores:
        k1 = f'{score_name}_fc1'
        k2 = f'{score_name}_fc2'
        kd = f'{score_name}_diff'
        if k1 in by_lt_df.columns:
            overall_scores[k1] = by_lt_df[k1].mean()
        else:
            overall_scores[k1] = np.nan
        if k2 in by_lt_df.columns:
            overall_scores[k2] = by_lt_df[k2].mean()
        else:
            overall_scores[k2] = np.nan
        overall_scores[kd] = overall_scores[k2] - overall_scores[k1]
    
    overall_scores['n_samples'] = int(by_lt_df['n_samples'].sum()) if 'n_samples' in by_lt_df.columns else len(data)

    # Include twMAE decomposition components in overall scores (mean over lead days)
    for comp in ('twMAE_hits', 'twMAE_misses', 'twMAE_FA'):
        k1 = f'{comp}_fc1'; k2 = f'{comp}_fc2'; kd = f'{comp}_diff'
        if k1 in by_lt_df.columns:
            overall_scores[k1] = by_lt_df[k1].mean()
            overall_scores[k2] = by_lt_df[k2].mean()
            overall_scores[kd] = overall_scores[k2] - overall_scores[k1]

    # Significance of the overall difference: the replicates of each forecast day use the same
    # drawn dates, so their mean over the days is a replicate of the overall (mean) score.
    if boot_enabled and by_lt_df.shape[0]:
        overall_reps = {}
        for score_name in selected_scores:
            pairs = [r[score_name] for r in replicates_by_day
                     if score_name in r and np.isfinite(r[score_name][1] - r[score_name][0]).any()]
            if pairs:
                overall_reps[score_name] = tuple(np.mean([p[k] for p in pairs], axis=0) for k in (0, 1))
        overall_scores.update(_significance_columns(overall_reps, confidence))
    
    print("\n" + "-"*40)
    print("Overall Scores (mean of per-leadtime):")
    print("-"*40)
    for score_name in selected_scores:
        v1 = overall_scores.get(f'{score_name}_fc1', np.nan)
        v2 = overall_scores.get(f'{score_name}_fc2', np.nan)
        print(f"  {score_name}: fc1={v1:.4f}, fc2={v2:.4f}")
    
    print("\n✓ Step 6 complete")
    
    return overall_scores, results
