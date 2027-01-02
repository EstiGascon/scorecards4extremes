"""
Shared utility functions
"""


# Variables that are physically 2-metre temperature but scored with a daily
# MAX (mx2t) or MIN (mn2t) aggregation of the 6-hourly 2t, instead of the
# daily MEAN used for '2t'. They are NOT retrieved as native mx2t/mn2t fields
# (many models, e.g. AIFS, do not archive those) — they reuse ordinary 2t.
TEMPERATURE_VARIABLES = ('2t', 'mx2t', 'mn2t')

# Physically 10 m wind speed, scored as the daily MAX of the 6-hourly 10ff.
WIND_VARIABLES = ('10ff', 'mx10ff')


def physical_variable(variable):
    """Underlying physical field for a scored variable.

    mx2t/mn2t are derived from ordinary 6-hourly 2t (max/min per day), so for
    retrieval, GRIB/obs file IO, unit conversion, QC and lapse-rate correction
    they behave exactly like '2t'. Likewise mx10ff behaves like '10ff'.
    Identity for every other variable.
    """
    if variable in ('mx2t', 'mn2t'):
        return '2t'
    if variable == 'mx10ff':
        return '10ff'
    return variable


def daily_aggregation_method(variable):
    """How sub-daily values collapse to one value per forecast day."""
    if variable in ('mx2t', 'mx10ff'):
        return 'max'
    if variable == 'mn2t':
        return 'min'
    return 'mean'


def step_frequency(config):
    """Interval (h) between the forecast steps of a config, at most 24.

    lead_time_frequency if set; otherwise the smallest interval of the explicit `steps`
    (24 for a single step); otherwise 6.
    """
    if config.get('lead_time_frequency'):
        return int(config['lead_time_frequency'])
    if config.get('steps') and config.get('forecast_days') is None:
        steps = sorted({int(s) for s in config['steps']})
        gaps = [b - a for a, b in zip(steps, steps[1:])]
        return min(gaps + [24])
    return 6


def forecast_day_of_step(step):
    """Forecast day of a step (h): 1-24 h is day 1, 25-48 h is day 2, ... Works on arrays."""
    return (step - 1) // 24 + 1


def lead_time_days(lead_times):
    """Forecast days selected by filter.lead_times (hours), or None when it is not set.

    Daily values are verified, so a lead time selects its whole forecast day: 72 is day 3
    (steps 49-72 h), whatever the step frequency.
    """
    if not lead_times:
        return None
    if not isinstance(lead_times, (list, tuple)):
        lead_times = [lead_times]
    return sorted({forecast_day_of_step(int(h)) for h in lead_times})


def station_key(data):
    """Integer label of the station of each row, from its position rounded to 0.001 degrees.

    station_id is not used: in older local extractions it is the row number of the station in
    each observation file, which changes from one date to the next.
    """
    return data[['lat', 'lon']].astype('float64').round(3).groupby(['lat', 'lon'], sort=False).ngroup()


def unit_factor(config, model_key):
    """Factor from the unit of a model to the unit of the scores (read_data.<model>.unit_conversion_factor).

    Default: 1000 for precipitation (GRIB files in m, scores in mm) and 1 for the other variables.
    """
    default = 1000.0 if config['variable'] in ('tp24', 'tp') else 1.0
    value = config['read_data'][model_key].get('unit_conversion_factor')
    return default if value is None else float(value)


def member_count(config, model_key):
    """Number of perturbed members of a model: `n_members` of the model, else its MARS `number`
    (1/to/N), else ensemble.n_members, else 50."""
    model = config['read_data'][model_key]
    if model.get('n_members') is not None:
        return int(model['n_members'])
    number = str((model.get(model.get('source')) or {}).get('number') or '')
    if number.lower().startswith('1/to/') and number.count('/') == 2:
        return int(number.split('/')[-1])
    return int((config.get('ensemble') or {}).get('n_members', 50))


def has_control(config, model_key):
    """True when the control forecast of a model is used as member 0."""
    model = config['read_data'][model_key]
    source = (model.get(model.get('source')) or {}).get('control_source') or model.get('control_source') or {}
    return bool((config.get('ensemble') or {}).get('include_control', True)) and source.get('mode') != 'omit'


def compute_steps(config):
    """
    Derive the list of forecast lead-time steps (hours) a config needs.

    Single source of truth shared by extraction (extract_points.run_step3) and
    MARS retrieval (mars_retrieve), so the retrieved steps always match what the
    extractor will look for.

    Returns (steps, step_to_forecast_day):
      - steps: sorted list of unique step hours
      - step_to_forecast_day: {step: forecast_day} (empty when explicit steps are used)
    """
    step_to_forecast_day = {}

    if 'forecast_days' in config and config['forecast_days'] is not None:
        forecast_days = config['forecast_days']
        frequency = step_frequency(config)

        steps = []
        for day in forecast_days:
            # Day 1 = 1-24h, Day 2 = 25-48h, etc. (matches: day = ((lt-1)//24)+1)
            day_start = (day - 1) * 24 + 1  # 1, 25, 49, 73, 97, ...
            day_end = day * 24 + 1          # 25, 49, 73, 97, 121, ... (exclusive)

            # Align start to the frequency grid (e.g. freq=6 -> 6, 12, 18, 24)
            if frequency > 1:
                offset = frequency - (day_start % frequency) if (day_start % frequency) != 0 else 0
                day_start += offset
            day_steps = list(range(day_start, day_end, frequency))

            for step in day_steps:
                if step not in steps:
                    steps.append(step)
                    step_to_forecast_day[step] = day

        # Remove step 0 for precipitation variables (need 24h accumulation)
        if config['variable'] in ['tp24', 'tp'] and 0 in steps:
            steps.remove(0)
            step_to_forecast_day.pop(0, None)

        steps = sorted(steps)
    else:
        # Explicit steps
        steps = list(config['steps'])

    return steps, step_to_forecast_day


def format_threshold_string(config):
    """
    Format threshold value for filename (e.g., '1st', '99th', '30mm')
    Returns empty string if threshold method not configured yet
    """
    if 'threshold' not in config:
        return ""

    threshold_cfg = config['threshold']
    method = threshold_cfg['method']
    variable = config['variable']

    if method == 'fixed':
        # For fixed values, use the value with appropriate unit
        threshold_value = threshold_cfg['fixed']['value']
        if variable == 'tp24':
            return f"{threshold_value:.0f}mm"
        elif variable in ('2t', 'mx2t', 'mn2t'):
            return f"{threshold_value:.1f}C"
        elif variable in WIND_VARIABLES:
            return f"{threshold_value:.1f}ms"
        else:
            return f"{threshold_value:.1f}"

    elif method in ['dataset_climatology', 'station_climatology']:
        # For percentile-based thresholds
        percentile = threshold_cfg[method]['percentile']

        # Format with proper ordinal suffix
        if percentile == 1:
            return "1st"
        elif percentile == 2:
            return "2nd"
        elif percentile == 3:
            return "3rd"
        elif percentile == 99:
            return "99th"
        else:
            return f"{percentile}th"

    return ""
