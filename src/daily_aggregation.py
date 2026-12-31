"""
STEP 5b: DAILY VALUES
=====================
The extraction stores sub-daily values (e.g. 6-hourly). The scores verify one value per station
and forecast day: the maximum (mx2t, mx10ff), the minimum (mn2t) or the mean (2t, 10ff, CAMS
species) of the values of that day, for the observation, both models and every ensemble member.

24 h precipitation (tp24) is already a daily value. An extraction with 6-hourly steps holds
overlapping 24 h totals (e.g. 48-72 h and 42-66 h); only the total of the forecast day itself is
used (steps 24, 48, 72, ...), which is also the 00-00 UTC day of the observation climatology.

By default a station-day of temperature or wind is only used when all the steps of the day are
available (filter.require_complete_days): the maximum of two of the four 6-hourly values
underestimates the daily maximum and shifts the event frequency with respect to a climatology
built from complete days. The CAMS species keep incomplete days, because some networks only
measure in daylight.
"""
import pandas as pd

from utils import compute_steps, daily_aggregation_method, forecast_day_of_step, physical_variable, step_frequency

GROUP = ['lat', 'lon', 'date', 'forecast_day']


def is_subdaily(config):
    """True when the scores need daily values made from sub-daily steps."""
    return step_frequency(config) < 24 and not config.get('skip_daily_aggregation', False)


def _warn_absent_steps(data, config):
    """Print the steps of the configuration that no station has: the days have fewer values."""
    if not (config.get('steps') or config.get('forecast_days')):
        return
    present = set(data['step'].unique())
    days = {forecast_day_of_step(s) for s in present}
    absent = [s for s in sorted({int(s) for s in compute_steps(config)[0]})
              if s > 0 and s not in present and forecast_day_of_step(s) in days]
    if absent:
        print(f"    WARNING: the data have no values at steps {absent} h; the daily values are made without them")


def aggregate_to_daily(data, threshold, config):
    """One row per station and forecast day.

    `threshold` can be None, a number or a Series aligned to `data` (one value per row), and is
    returned aligned to the aggregated data. Returns (daily data, threshold).
    """
    method = daily_aggregation_method(config.get('variable'))
    data = data.assign(forecast_day=forecast_day_of_step(data['step']).astype(int))
    per_row_threshold = isinstance(threshold, pd.Series)
    if per_row_threshold:
        data['_thr'] = threshold.values

    if config.get('variable') == 'tp24':
        daily = data[data['step'] % 24 == 0].reset_index(drop=True)
        print(f"    Daily totals: {len(data):,} rows → {len(daily):,} (24 h totals of the forecast days)")
        if daily.empty:
            raise ValueError("The extraction has no 24 h totals at steps 24, 48, 72, ...")
        return daily, (daily.pop('_thr') if per_row_threshold else threshold)

    analysis = data['step'] <= 0        # step 0 does not belong to any forecast day
    if analysis.any():
        print(f"    Step 0 left out of the daily values: {int(analysis.sum()):,} rows")
        data = data[~analysis]

    _warn_absent_steps(data, config)
    values = [c for c in data.columns
              if c in ('obs_value', 'fc1_value', 'fc2_value', 'fc1_value_uncorrected', 'fc2_value_uncorrected')
              or c.startswith(('fc1_member_', 'fc2_member_'))]
    how = {c: 'first' for c in data.columns if c not in values + GROUP + ['step']}
    how.update({c: method for c in values})
    # A missing value makes the daily value missing (pandas would skip it).
    incomplete_value = data[values].isna()
    has_missing = incomplete_value.columns[incomplete_value.any()].tolist()
    groups = data.groupby(GROUP, sort=False)
    daily = groups.agg({**how, 'step': 'nunique'})
    for c in has_missing:
        daily.loc[incomplete_value[c].groupby([data[g] for g in GROUP], sort=False).any(), c] = float('nan')
    daily = daily.reset_index()

    require_complete = (config.get('filter') or {}).get('require_complete_days')
    if require_complete is None:
        require_complete = physical_variable(config.get('variable')) in ('2t', '10ff')
    if require_complete:
        steps_of_day = data.groupby('forecast_day')['step'].nunique()
        complete = daily['step'] == daily['forecast_day'].map(steps_of_day)
        if not complete.all():
            print(f"    Incomplete days left out: {int((~complete).sum()):,} of {len(daily):,} station-days "
                  f"({100 * (~complete).mean():.1f}%) without all the steps "
                  f"(filter.require_complete_days: false keeps them)")
            daily = daily[complete].reset_index(drop=True)
            if daily.empty:
                raise ValueError("No station has all the steps of a forecast day; "
                                 "see filter.require_complete_days")

    # Nominal step of the day (centre of its steps), the same for all stations and samples
    freq = step_frequency(config)
    daily['step'] = (daily['forecast_day'] * 24 - (24 - freq) // 2).astype(int)
    if per_row_threshold:
        threshold = daily.pop('_thr')
    print(f"    Daily {method}: {len(data):,} rows → {len(daily):,} station-days")
    return daily, threshold


def daily_values(data, config, threshold=None):
    """Daily data and threshold for the scripts outside the pipeline (diagnostics, case studies).

    The same values that the scorecards verify; nothing is changed when the data are already daily.
    """
    if data.empty or 'step' not in data.columns:
        return data, threshold
    if is_subdaily(config):
        return aggregate_to_daily(data, threshold, config)
    return data.assign(forecast_day=forecast_day_of_step(data['step']).astype(int)), threshold
