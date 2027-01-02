"""
STEP 7: BOOTSTRAP SIGNIFICANCE (shared by det_scores.py and ens_scores.py)
==========================================================================
Paired block bootstrap of the difference between two models (model 2 - model 1).

  - Blocks are whole forecast dates: all stations of a drawn date stay together, so the
    spatial correlation between stations on the same date is preserved. With fewer than
    `min_dates` distinct dates, single rows are resampled instead.
  - Both models are always evaluated on the same drawn dates.
  - The random generator is seeded (bootstrap.seed), so a rerun gives the same result. Every
    score and forecast day starts from the same seed and therefore uses the same draws, which
    allows the replicates of several forecast days to be averaged for the overall score.

Every score here is a function of sums over rows (mean error, contingency counts, ...), so a
replicate only needs the per-date sums weighted by how often each date was drawn.
"""
import numpy as np

DEFAULT_SEED = 1
DEFAULT_SAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95
MIN_DATES = 5


def settings(config):
    """(enabled, n_samples, confidence_level, seed) of the `bootstrap` block of a config."""
    cfg = (config or {}).get('bootstrap') or {}
    seed = cfg.get('seed')
    return (bool(cfg.get('enabled', False)), int(cfg.get('n_samples', DEFAULT_SAMPLES)),
            float(cfg.get('confidence_level', DEFAULT_CONFIDENCE)),
            DEFAULT_SEED if seed is None else int(seed))


def replicate_sums(values, dates=None, n_samples=DEFAULT_SAMPLES, seed=DEFAULT_SEED, min_dates=MIN_DATES):
    """Column sums of `values` (rows x columns) for each bootstrap replicate.

    Returns an array (n_samples, n_columns). Include a column of ones to obtain counts.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    rng = np.random.default_rng(seed)
    if dates is not None:
        unique_dates, block = np.unique(np.asarray(dates), return_inverse=True)
        n_blocks = len(unique_dates)
        if n_blocks >= min_dates:
            block_sums = np.column_stack([np.bincount(block, weights=values[:, k], minlength=n_blocks)
                                          for k in range(values.shape[1])])
            draws = rng.integers(0, n_blocks, (n_samples, n_blocks))
            times_drawn = np.stack([np.bincount(d, minlength=n_blocks) for d in draws])
            return times_drawn @ block_sums
    out = np.empty((n_samples, values.shape[1]))
    for b in range(n_samples):
        out[b] = values[rng.integers(0, n, n)].sum(axis=0)
    return out


def confidence_interval(replicates, confidence=DEFAULT_CONFIDENCE, min_valid=0.5):
    """(is_significant, low, high) of the bootstrap replicates of a difference.

    Significant means that the percentile interval does not contain 0. Replicates that are not
    defined (e.g. a sample without events) are left out; if fewer than `min_valid` of them
    remain the interval is NaN and the difference is reported as not significant.
    """
    replicates = np.asarray(replicates, dtype=float)
    valid = replicates[np.isfinite(replicates)]
    if len(valid) == 0 or len(valid) < min_valid * len(replicates):
        return False, np.nan, np.nan
    alpha = 1.0 - confidence
    low, high = np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return bool(not (low <= 0.0 <= high)), float(low), float(high)
