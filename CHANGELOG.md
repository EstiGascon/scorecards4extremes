# Changelog

Changes that affect the results or the configurations. Results made with earlier versions are not
updated automatically: calculate the scores again (`skip_scoring_if_exists: false`) to apply them.

## January 2027

- **Example with synthetic data** in `examples/`, to try the tool without own files (see `docs/QUICKSTART.md`).
- **Job scripts without fixed paths.** They run in the folder from which they are submitted and use its `.venv`. Submit
  them from the main folder of the repository, and those of `obs_clim_local*/` from their own folder.
- **Paths of the configurations.** The paths of a personal folder are now relative to the main folder (`./extracted_points/…`).
- Internal notes, logs and unused code were taken out of the repository.

## December 2026

### Changes of the results

- **Same sample for both models.** A case is verified only when the observation and both forecasts are
  available, in both modes and for all the scores.
- **Daily values in ensemble mode with fixed thresholds.** The 6-hourly values were verified without calculating the
  daily maximum, minimum or mean. They are now daily values for every threshold method. *Affects ensemble runs
  with `threshold.method: fixed` and 6-hourly steps.*
- **24 h precipitation with `lead_time_frequency: 6`.** Up to four overlapping 24 h totals were averaged. Now the total
  of the forecast day is used. *Affects `tp24` runs with 6-hourly steps.*
- **Incomplete days.** Daily values of temperature and wind made from days without all their steps are not used
  (`filter.require_complete_days: false` keeps them).
- **Precipitation thresholds of 0 mm.** New option `threshold.local_obs_climatology.min_threshold`, off by default, to
  leave out station-months with a low percentile. Where the percentile is 0 mm every dry day counts as an event.
- **Month of the threshold.** It is the month of the verified day; a value valid at 00 UTC on the first day of a month
  belongs to the previous month.
- **Quality control.** Limits of the wind speed (0–70 m/s when the configuration does not give others), and limits applied
  also to the forecasts of temperature and wind.
- **Filters in ensemble mode.** `remove_coastal_stations` and `filter.area` are applied in both modes.
- **Significance.** The interval is that of the difference shown, for all the scores, and the random numbers have a
  fixed seed.
- **Reference of BSS and CRPSS.** Climatological probability of the event and station climatology, instead of the
  verified sample, when the threshold is a percentile of a climatology.
- **Levels of the threshold-weighted quantile score.** 0.90, 0.95 and 0.98 (0.10, 0.05 and 0.02 for events below the
  threshold), instead of 0.99, 0.995 and 0.999.

### Changes of the configuration

- A date with a missing or incomplete forecast is an error at the end of the extraction. List the dates that do not
  exist in `extract_points.allow_missing_dates`.
- A control forecast that is expected and missing is an error. Use `control_source: {mode: omit}` for models
  without control.
- The settings are stored with the extracted data and with the scores. Using them with a configuration that needs
  other settings is an error.
- `extract_points.area` and `filter.area`: names, boxes and combinations of them. Unknown names are an error.
- `filter.area` can be used with any larger extraction area.
- Filters that cannot be applied (no land-sea mask, no `sdfor`) are an error.
- Only forecasts from 00 UTC are accepted.
- `backend: quaver` is the same as `quaver_extract`. `quaver_compute` and the threshold methods
  `station_climatology` and `area_mean_climatology` are not available any more.
- `preprocess.wind_speed_from_components`, `save.save_forecast_obs_pairs`, `plot.create_summary` and
  `threshold.dataset_climatology.use_filtered_data` have no effect and can be removed.

### Scorecards

- All the scorecards show model 2 with respect to model 1, with blue for model 2 better, and the forecast days by
  number.

## October 2026

- Fair Brier score with thresholds per station, as with fixed thresholds.
- `ens_spread` is the square root of the mean unbiased variance, instead of the mean of the standard deviations.
- `extreme_spread_skill_ratio` has the factor for the ensemble size, and `spread_skill_ratio` was added.
