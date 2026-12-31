# Threshold Methods

All methods are configured under `threshold:` in the YAML config.
All methods return either a **scalar** or a **per-row Series** (aligned to `data.index`).
The `event_type` key gives the side of the distribution: `above` (events are values ≥ the threshold) or
`below` (values ≤ the threshold).
The threshold is calculated after the filters and is applied to the daily values.

---

## 1. `fixed`

A single hard-coded value applied uniformly to all stations, lead times and dates.

```yaml
threshold:
  method: "fixed"
  event_type: "above"
  fixed:
    value: 30.0       # e.g. 30 mm for heavy rain, -10 °C for a cold spell
```

- **Returns:** scalar
- **Use when:** you have a physically meaningful universal threshold (e.g. WMO warning criteria)
- **Pitfall:** ignores climatological differences between stations and seasons

---

## 2. `dataset_climatology`

Percentile computed from the **observed values already in the extracted dataset**, pooled
within each season × terrain class. One threshold is computed per forecast day.

```yaml
threshold:
  method: "dataset_climatology"
  event_type: "above"
  dataset_climatology:
    percentile: 99
```

- **Returns:** per-row Series, with one value per forecast day
- **Use when:** you want a threshold defined purely by the score period and domain, with no
  external climatology file needed
- **Pitfall:** threshold changes if the dataset period or station list changes → not stable
  across experiments; does not account for seasonality or station geography

---

## 3. `model_percentile`

Per-station percentile computed from **one model's forecast distribution** over the
evaluation period. Each station gets a threshold derived from the model's own predicted
values at that location. Deterministic mode only.

```yaml
threshold:
  method: "model_percentile"
  event_type: "above"
  model_percentile:
    percentile: 99
    model: "fc1"    # or "fc2"
```

- **Returns:** per-row Series (the threshold of the station, applied to the observations and both models)
- **Use when:** you want to score a model's ability to distinguish its own extreme events
  (self-referential; not recommended for model comparison)
- **Pitfall:** the threshold depends on the bias of the chosen model, so it is not recommended to compare models

---

## 4. `local_obs_climatology`  *(recommended for extremes)*

Per-station, per-month percentile from **locally computed obs climatology files**
(GEO NCOLS format, produced by `obsclim.py`). One climatology file per calendar month.
Stations matched by nearest lat/lon (tolerance `max_match_dist`, default 0.1°).
The month is that of the verified day (initial date + step − 1 h), not that of the initial date.

```yaml
threshold:
  method: "local_obs_climatology"
  event_type: "above"
  local_obs_climatology:
    path: "/path/to/scorecards4extremes/obs_clim_local"
    parameter: "2t"          # variable name used in filename
    percentile: 99
    window_days: 1
    n_years: 20
    first_year: 2005
    last_year: 2024
    min_availability_pct: 65
    max_match_dist: 0.1      # degrees lat/lon
    min_threshold: 0.1       # default 0.1 mm for tp, none for other variables
    allow_missing_months: false  # true: leave out the months without a file instead of stopping
```

**Filename pattern:** `clim_{param}_{window}_{MM}_{N}years_{Y1}_{Y2}_{pct}`
e.g. `clim_2t_1_10_20years_2005_2024_65` for October.

- **Returns:** per-row Series — each row gets `θ_s` = local p99 of its station for the
  valid month
- **How the score is computed:** all the rows of a
  season × orog × lead-time cell are used together. Each row `i` uses `threshold[i] = θ_{s(i)}`. The score
  is the flat mean over all (station × date) pairs in the cell — **not** a mean of
  per-station means. A station with more dates weighs proportionally more.
- **Use when:** comparing models over a seasonal window where stations span different
  climatic regimes (e.g. Mediterranean vs Scandinavia in winter); each station's extreme
  is defined relative to its own local climate
- **Pitfall:** requires pre-computed clim files; stations not matched within 0.1° get
  `NaN` threshold and are excluded; match rate should be checked (see log output)
- **Precipitation in dry months:** where the percentile is 0 mm every dry day would be an event. Rows with a
  threshold below `min_threshold` are not verified; the log gives their number

---

## Summary table

| Method | Threshold type | Varies by station? | Varies by month? | External data needed? |
|---|---|---|---|---|
| `fixed` | scalar | no | no | no |
| `dataset_climatology` | scalar (per day) | no | no | no |
| `model_percentile` | per-row | yes | no | no (uses forecast) |
| `local_obs_climatology` | per-row | yes | yes | local clim files |

> **CAMS atmospheric composition variables** (`aod500`, `pm2p5`, `pm10`, `go3`, `no2`,
> `so2`, `co`, `no`) have no per-station climatology files or STVL access — use
> `fixed`, `dataset_climatology`, or `model_percentile` only. `local_obs_climatology` is not applicable to these variables.
