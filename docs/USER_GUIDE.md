# Scorecards4Extremes — User Guide

**Version:** December 2026. Changes that affect results or configurations are listed in [CHANGELOG.md](../CHANGELOG.md).

---

## Table of Contents

1. [Overview](#1-overview)
2. [Repository Structure](#2-repository-structure)
3. [Configuration File Reference](#3-configuration-file-reference)
4. [Pipeline Steps in Detail](#4-pipeline-steps-in-detail)
5. [Supported Variables](#5-supported-variables)
6. [CAMS Data Selection](#6-cams-data-selection)
7. [Threshold Methods](#7-threshold-methods)
8. [Verification Scores](#8-verification-scores)
9. [Filters and Quality Control](#9-filters-and-quality-control)
10. [Output Files and Directory Structure](#10-output-files-and-directory-structure)
11. [Ensemble Mode](#11-ensemble-mode)
12. [Obs Climatology Builder](#12-obs-climatology-builder)
13. [Diagnostic and Analysis Tools](#13-diagnostic-and-analysis-tools)
14. [Observation Data Format — `.gpt` / Geopoints](#14-observation-data-format--gpt--geopoints)
15. [Batch Submission on ECMWF HPC](#15-batch-submission-on-ecmwf-hpc)

> **Case-study workflow**: see [CASE_STUDIES.md](CASE_STUDIES.md) for `find_case_studies.py` and `plot_case_study.py`.

---

## 1. Overview

**Scorecards4Extremes** is a verification toolkit designed specifically for extreme weather events. It compares two forecast models (model 1, the **reference**, and model 2, the **evaluated** system) against synoptic observations, computing skill scores that focus on the extreme tails of the forecast distribution.

### Key design principles

- **Two-model comparison** — the scorecards show the relative difference of model 2 with respect to model 1, in %. Blue means that model 2 is better, red that model 1 is better.
- **Tail-focused metrics** — threshold-weighted scores (twMAE, twRMSE, twCRPS, twQS) concentrate the evaluation on the extreme events that exceed a user-defined climatological threshold.
- **Per-station thresholds** — the recommended threshold approach (`local_obs_climatology`) assigns a different climatological percentile to each station, accounting for local climatological variability.
- **Season × orography stratification** — results are broken down by season (DJF, MAM, JJA, SON, ASO, …) and by terrain complexity (flat/hilly/complex), making it easy to identify where model differences are most significant.
- **Bootstrap significance** — all score differences are accompanied by 95% bootstrap confidence intervals.

### Supported modes

| Mode | Use case | Key scores |
|------|----------|------------|
| `deterministic` | Single-valued forecast vs obs | SEDI, EDI, ETS, PSS, POD, FAR, twMAE (+ components), twRMSE, bias, MAE, RMSE, SEEPS (tp24) |
| `ensemble` | Probabilistic ensemble forecast | twCRPS, fCRPS, CRPSS, Brier, BSS, reliability, twQS (multi-level), extreme_spread_skill_ratio, ens_spread (all finite-ensemble corrected) |

### Supported variables

| Variable | Description | Unit |
|----------|-------------|------|
| `2t` | 2 m temperature (daily **mean**) | °C (after K→°C conversion + optional lapse-rate correction) |
| `mx2t` | Daily **maximum** 2 m temperature (derived from 6-hourly `2t`) | °C — same as `2t`; warm-extreme (p99) verification |
| `mn2t` | Daily **minimum** 2 m temperature (derived from 6-hourly `2t`) | °C — same as `2t`; cold-extreme (p1) verification |
| `10ff` | 10 m wind speed | m/s (from U/V components) |
| `mx10ff` | Daily **maximum** 10 m wind speed (derived from 6-hourly `10ff`) | m/s — same as `10ff`; strong-wind (p99) verification |
| `tp24` | 24 h total precipitation | mm (after m→mm conversion and optional accumulation) |
| `aod500`, `pm2p5`, `pm10`, `go3`, `no2`, `so2`, `co`, `no` | CAMS atmospheric composition, verified against one of four observation networks (AERONET, AirNow, Airbase/EEA, China AQ) selected with `read_data.cams_netcdf.network` | **unit depends on the network** — see [§6 CAMS Data Selection](#6-cams-data-selection). Different config schema (`source: "cams_netcdf"`), deterministic mode only |

---

## 2. Repository Structure

```
scorecards4extremes/
├── run.py                          ← Main pipeline entry point (thin wrapper over src/run.py)
├── config_example.yaml             ← Clean starter config (no ECMWF dependencies)
├── requirements.txt                ← Python dependencies
├── README.md                       ← Project overview + repository layout
│
├── src/                            ← Core pipeline modules (the scorecards tool)
│   ├── run.py                      ← 9-step workflow runner (main())
│   ├── read_data.py                ← Step 1: Read GRIB/GPT files
│   ├── preprocess.py               ← Step 2: Options (lapse-rate correction, accumulation)
│   ├── extract_points.py           ← Step 3: Forecasts at the stations, from GRIB files (both modes)
│   ├── extraction_cache.py         ← Step 3: Dates already extracted, final files and their settings
│   ├── point_tables.py             ← Step 3: Units, accumulation, wind speed, table of a step
│   ├── filter.py                   ← Step 4: Period, area, season, terrain, coast, quality control
│   ├── areas.py                    ← Named areas and boxes
│   ├── daily_aggregation.py        ← Step 4: Daily maximum, minimum or mean
│   ├── threshold.py                ← Step 5: Threshold of the events
│   ├── det_scores.py               ← Step 6: Deterministic verification scores
│   ├── ens_scores.py               ← Step 6: Ensemble verification scores
│   ├── bootstrap.py                ← Step 7: Confidence intervals of the differences
│   ├── save.py                     ← Step 8: Write results to CSV
│   ├── plot.py                     ← Step 9: Draw heatmap scorecards
│   ├── line_plots.py               ← Step 9: Scores against lead time and season
│   ├── cams_extract.py             ← Step 3 backend: raw CAMS NetCDF extraction
│   ├── harp_extract.py             ← Step 3 backend: harp SQLite station tables (LAMs)
│   ├── quaver_extract.py           ← Step 3 backend: quaver extraction
│   ├── quaver_backend.py           ← Loading of the ECMWF verification toolbox (VTB) and older code
│   ├── mars_retrieve.py            ← MARS/STVL retrieval helper
│   ├── plot_paper.py               ← Scorecards with several variables or regions for publications
│   ├── utils.py                    ← Shared utilities (steps, geometry, IO)
│   └── season_utils.py             ← Season masking helpers
│
├── diagnostics/                    ← Standalone diagnostic and visualisation tools
│   ├── deterministic/diagnose_extremes.py        ← Comprehensive single-condition diagnostic (9 figures)
│   ├── deterministic/diagnose_det_extremes_simple.py ← Quick 3-panel deterministic diagnostic
│   ├── ensemble/diagnose_ens_extremes.py         ← Comprehensive ensemble diagnostic (twCRPS vs quantile score)
│   ├── qq/plot_qq_extremes.py                    ← Q-Q plot with warm + cold zoom panels
│   ├── qq/plot_qq.py                             ← Full-range Q-Q plot
│   ├── stations/plot_station_diagnostics.py      ← Per-station spatial maps (mode auto-detected)
│   └── verification/plot_score_lines.py          ← Score lines vs lead time / season from result CSVs
│
├── analysis/                       ← One-off analysis and figure scripts
│
├── case_studies/                   ← Case-study identification and visualisation
│   ├── find_case_studies.py        ← Rank dates by model-performance gap
│   ├── plot_case_study.py          ← Visualise a specific date (3 figures)
│   ├── case_study_utils.py         ← Shared threshold/classification utilities
│   ├── submit_find_cases.sh        ← SLURM wrapper for find_case_studies.py
│   └── submit_plot_case.sh         ← SLURM wrapper for plot_case_study.py
│
├── obs_clim_local/                 ← Obs climatology builder (2t, 10ff, tp)
│   ├── obsclim.py                  ← Builds per-station percentile files from STVL
│   └── run.sh                      ← SLURM job for climatology build
│
├── obs_clim_local_Italy/           ← Italy-specific tp obs climatology builder
│   ├── obsclim.py
│   └── run.sh
│
├── examples/                       ← Example with synthetic data (data generator and config)
│
├── configs/                        ← Experiment config templates
│   ├── deterministic/              ← Deterministic mode configs
│   ├── ensemble/                   ← Ensemble mode configs
│   └── cams/                       ← CAMS composition configs
│
├── scripts/                        ← SLURM submission + auxiliary helper scripts
│   ├── submit_job.sh               ← Main pipeline SLURM wrapper
│   ├── submit_job_quaver.sh        ← Pipeline wrapper with vtb/quaver env
│   ├── submit_qq.sh                ← Q-Q plot SLURM wrapper
│   ├── submit_diagnose.sh          ← diagnose_extremes.py SLURM wrapper
│   ├── check_mx2t_availability.sh  ← MARS mx2t availability check
│   ├── chunk_extraction.py         ← Split an extraction into date chunks / merge them back
│   ├── watch_and_score.sh          ← Waits for chunks, merges, scores (+ extra configs, post step)
│   ├── check_extracted.py          ← Guard: is a config's merged extraction complete?
│   ├── plot_combined_regions.py    ← One scorecard with NH-orography + tropics columns
│   ├── plot_ocean_twcrps_panels.py ← Multi-experiment panel per variable (--score twCRPS|Brier|…)
│   ├── plot_ocean_ranking_summary.py ← Experiment ranking summary plots (--score …)
│   ├── make_ocean_ens_configs.py   ← Example generator: many experiments × regions × variables
│   └── ...                         ← Other batch/utility helpers
│
└── docs/                           ← This documentation folder
```

---

## 3. Configuration File Reference

Every experiment is defined by a single YAML file. Below is a fully-annotated template.

```yaml
# ── Basic settings ─────────────────────────────────────────────────────────
variable: "2t"              # tp24 | 2t | mx2t | mn2t | 10ff | mx10ff | aod500 | pm2p5 | pm10 | go3 | no2 | so2 | co | no
start_date: "2025-08-01"    # inclusive, YYYY-MM-DD
end_date:   "2026-02-28"    # inclusive, YYYY-MM-DD
mode: "deterministic"       # deterministic | ensemble
forecast_days: [1, 2, 3, 4, 5]    # with lead_time_frequency, in both modes. Day N = steps 24(N-1)+f ... 24N
lead_time_frequency: 6     # f, in hours: 24 for tp24; 6 for daily max, min or mean of temperature and wind
# steps: [24, 48, 72]      # alternative to forecast_days: explicit list of steps (hours)
skip_extraction_if_exists: true   # use the extracted files when they exist (their settings are checked)
skip_scoring_if_exists:    false  # use the saved scores when they exist (their settings are checked)
# extraction_only: true    # stop after step 3

# ── STEP 1: Read data ───────────────────────────────────────────────────────
read_data:
  forecast_model1:
    name: "model_A"           # REFERENCE; label used in file names and plots
    source: "local_grib"      # local_grib | mars | quaver   (mars/quaver: ECMWF only)
    # unit_conversion_factor: 1000.0   # precipitation: factor to mm (default 1000 for tp24, files in m)
    local_grib:
      path: "/path/to/model_A/grib"
    # For source: "mars" instead, provide a `mars:` block (see §4 Step 1 — Direct retrieval)

  forecast_model2:
    name: "model_B"           # EVALUATED system
    source: "local_grib"
    local_grib:
      path: "/path/to/model_B/grib"

  observation_source: "local_gpt"   # local_gpt | stvl | quaver   (stvl/quaver: ECMWF only)
  local_gpt:
    path: "/path/to/obs/gpt_files"
  # For observation_source: "stvl" instead, provide a `stvl:` block (see §4 Step 1)

# ── STEP 2: Pre-process ─────────────────────────────────────────────────────
preprocess:
  lapse_rate_correction: true        # 2t, mx2t and mn2t only (default true)
  lapse_rate: -0.0065                # K/m (environmental lapse rate)

# ── STEP 3: Extract points ─────────────────────────────────────────────────
extract_points:
  output_path: "/path/to/extracted_points/my_experiment"   # can be large; one folder per experiment
  save_format: "pandas"   # only "pandas" (parquet) currently supported
  area: "europe"          # named area (§9), box [N, W, S, E], or null for all the stations
  # allow_missing_dates: ["2025-10-12"]  # dates without forecast that are accepted; true = any date
  # defer_merge: true     # with extraction_only: keep the dates in _tmp, without final files
  # interpolation_method: "nearest"      # backend quaver_extract only: nearest | bilinear | idw

# ── Auxiliary fields (for lapse-rate correction and terrain classification) ─
auxiliary_fields:
  sdfor_path:  "/path/to/sdfor.grib"   # sub-grid standard deviation of orography, for both models
  lsm_path:    "/path/to/lsm.grib"     # land-sea mask, for both models
  model1:
    orog_path: "/path/to/orog_model1.grib"   # surface GEOPOTENTIAL (m² s⁻²), divided by g in the code
  model2:
    orog_path: "/path/to/orog_model2.grib"

# ── STEP 4: Filter data ────────────────────────────────────────────────────
filter:
  area: null             # optional region inside the extraction area, to score one extraction
                         # for several regions (§9)
  lead_times: null       # null = use all; or list of hours e.g. [24, 48, 72]
  season: ["DJF", "JJA"]  # DJF | MAM | JJA | SON, other groups as initials ("ASO") or month numbers
                         # ([[8, 9, 10]]), or null for all the dates together
  orography_type: ["flat", "hilly", "complex"]
  orography_ranges:
    flat:    [0, 40]
    hilly:   [40, 120]
    complex: [120, 3000]
  remove_coastal_stations: true
  coastal_lsm_threshold: 0.9     # stations with lsm <= 0.9 are considered coastal
  # require_complete_days: true  # daily values only from days with all the steps (default true for
                         # temperature and wind, false for the CAMS species)
  # Quality control (defaults shown; precipitation has no upper limit by default)
  min_valid_temperature: -60.0   # °C
  max_valid_temperature:  60.0
  min_valid_wind_speed: 0.0      # m/s
  max_valid_wind_speed: 70.0
  max_valid_precipitation: 800.0 # mm

# ── STEP 5: Threshold ──────────────────────────────────────────────────────
threshold:
  method: "local_obs_climatology"   # See section 7 for all methods
  event_type: "above"               # above | below
  local_obs_climatology:
    path: "/path/to/scorecards4extremes/obs_clim_local"
    parameter: "2t"      # as in the file names: 2t | mx2t | mn2t | 10ff | mx10ff | tp
    percentile: 99
    window_days: 1
    n_years: 20
    first_year: 2005
    last_year: 2024
    min_availability_pct: 65
    # max_match_dist: 0.1          # degrees between the station and that of the climatology
    # min_threshold: 1.0           # rows with a lower percentile are not verified (default: no minimum)
    # allow_missing_months: false  # true = leave out the months without a climatology file

# ── STEP 6: Scores ─────────────────────────────────────────────────────────
# -- Deterministic --
scores:
  deterministic:
    - "ETS"
    - "PSS"
    - "POD"
    - "FAR"
    - "twMAE"
    - "twRMSE"
    - "bias"
    - "mae"
    - "rmse"
    - "correlation"
  stratify_by:
    - "lead_time"

# -- Ensemble (mode: "ensemble"; instead of the block above) --
# scores:
#   ensemble:
#     - "twCRPS"
#     - "fCRPS"
#     - "Brier"
#     - "BSS"
#     - "tw_quantile_score"        # mean over the α levels; one column per level is added
#     - "extreme_spread_skill_ratio"
#   tw_qs_alphas:                  # optional, default levels:
#     above: [0.90, 0.95, 0.98]
#     below: [0.10, 0.05, 0.02]

# ── STEP 7: Bootstrap ─────────────────────────────────────────────────────
bootstrap:
  enabled: true          # default false: no significance
  n_samples: 1000        # default; 200 for tests
  confidence_level: 0.95 # default
  seed: 1                # default; the same seed gives the same result

# ── STEP 8: Save ──────────────────────────────────────────────────────────
save:
  output_directory: "/path/to/results/my_experiment"        # one folder per experiment
  save_scores_csv: true

# ── STEP 9: Plot ──────────────────────────────────────────────────────────
plot:
  enabled: true            # master switch (false = skip all plotting)
  heatmap_style: "smooth"  # "smooth" or "normal"
  dpi: 300                 # output resolution (dots per inch)
  format: "png"            # png | pdf | svg
  # forecast_days: [1, 3, 5]  # optional: restrict heatmaps to these lead days
  line_plots:              # score lines vs lead time / season (see below)
    enabled: true
    # scores: [twCRPS, CRPSS, BSS, tw_quantile_score, event_rate]

# ── Ensemble mode only (§11) ──────────────────────────────────────────────
# ensemble:
#   n_members: 50            # perturbed members; read_data.forecast_modelN.n_members when they differ
#   include_control: true    # use the control forecast as member 0
```

---

## 4. Pipeline Steps in Detail

### Step 1 — Read Data

Checks the folders of the forecasts and observations, or retrieves the data. **Only forecasts that start at
00 UTC are supported.**

Forecast files (`source: "local_grib"`), one per initial date in the folder of each model:

| Variable | File | GRIB parameter |
|---|---|---|
| `2t`, `mx2t`, `mn2t` | `2t_YYYYMMDD.grib` | `2t`, instantaneous |
| `10ff`, `mx10ff` | `10u_YYYYMMDD.grib` and `10v_YYYYMMDD.grib`, or both in `10uv_YYYYMMDD.grib` | `10u`, `10v` |
| `tp24` | `tp_YYYYMMDD.grib` or `tp24_YYYYMMDD.grib` | `tp`, accumulated from the start of the forecast |

Other text is accepted between the parameter and the date and after the date (`2t_mymodel_20250101_00.grib`).
Two files for the same parameter and date are an error. Each file holds all the steps of the date and, in
ensemble mode, all the members: perturbed members of type `pf`, control of type `cf` or `fc`.

For `tp24` the 24 h total is the difference of two steps, so steps 24, 48, 72, … up to the last forecast day
are needed (also the previous step of every requested day). `unit_conversion_factor` converts the file unit to mm: 1000 for m
(default for `tp24`), 1 for mm (kg m⁻²). A factor that gives totals far from the observations is an error.

Observation files (`observation_source: "local_gpt"`), one per **valid time** (§14):

| Variable | File |
|---|---|
| `2t`, `mx2t`, `mn2t` | `2t_obs_YYYYMMDDHH.geo` |
| `10ff`, `mx10ff` | `10ff_obs_YYYYMMDDHH.geo` |
| `tp24` | `tp24_obs_YYYYMMDDHH.geo` (total of the 24 h that end at that time) |

Static fields (`auxiliary_fields`), GRIB files with one field:

| Key | Field | Needed by |
|---|---|---|
| `sdfor_path` | standard deviation of the sub-grid orography (m) | `filter.orography_type` |
| `lsm_path` | land-sea mask (0–1) | `filter.remove_coastal_stations` |
| `model1.orog_path`, `model2.orog_path` | surface **geopotential** of each model (m² s⁻², not height in m) | `preprocess.lapse_rate_correction` |

The same `sdfor` and land-sea mask are used for both models, so that both are verified at the same stations. Without
these keys the files of the ECMWF system are used, which do not exist elsewhere.

The extension `.gpt` of the observation files and, for 00 UTC, the name `<variable>_YYYYMMDD.gpt` are also accepted.

#### Direct retrieval — `source: "mars"` and `observation_source: "stvl"` *(ECMWF only)*

Instead of pointing at pre-retrieved files, a config can ask the tool to fetch the
data it needs itself, so no external retrieval script is required. This runs inline
as the first thing in Step 1 (on a compute node where the `mars` CLI and the
ECMWF-internal `vtb` package are available), then the pipeline proceeds exactly as
for local files. Only the steps the config actually needs are retrieved
(derived from `forecast_days` × `lead_time_frequency`). Existing files are used again when they were
retrieved with the same request, which is stored next to each file (`<file>.request.json`). When steps or
members are missing the file is retrieved again; a file with other MARS keys (grid, type, …) is an error.

**Forecasts (`source: "mars"`)** — replace the `local_grib` block with a `mars` block:

```yaml
forecast_model1:
  name: "j5vo"
  source: "mars"
  unit_conversion_factor: 1.0
  mars:
    class:  rd            # rd (research) | od (IFS oper) | ai (AIFS)
    type:   fc            # deterministic mode; in ensemble mode control and members are retrieved
    stream: oper          # oper | enfo   (auto enfo when mode: ensemble)
    expver: "j5vo"
    levtype: sfc          # default sfc
    time:   "00"          # only 00 UTC is supported
    database: fdb         # optional (research/fdb data)
    grid: "0.25/0.25"     # optional regrid
    number: "1/to/8"      # ensemble mode, optional: perturbed members (default 1/to/<ensemble.n_members>)
    base_path: "/ec/vol/destine/continuous_evaluation/2mtemp/forecast/raw"
```

The data is stored in a folder **derived from the MARS identity keys**:
`{base_path}/{class}_{stream}_{expver}` (e.g. `.../raw/rd_oper_j5vo`,
`.../raw/od_enfo_0001`). Because the folder name is built from the same keys used to
retrieve, the folder always corresponds to the expver retrieved. `param` is
derived from `variable` (`2t`/`mx2t`/`mn2t`→`2t`, `10ff`/`mx10ff`→`10u`+`10v`, `tp24`→`tp`);
files are written with the standard names the extractor reads (`2t_YYYYMMDD.grib`,
etc.). `mx2t`/`mn2t` retrieve ordinary `2t` (they are NOT native archived fields) and
differ only in the daily aggregation applied at scoring time. For
`mode: ensemble` the control and the perturbed (`pf`) members are retrieved
together; a control that does not exist is an error unless `control_source: {mode: omit}` is set (§11). `base_path` must not be under `$HOME` (small quota) — use `/ec/vol/...`,
`$SCRATCH`, or `$HPCPERM`.

> **ENS control after IFS Cycle 50r1 (12 May 2026):** for the *operational* IFS
> (`class: od`), the ensemble control forecast is no longer archived as
> `stream=enfo, type=cf` — from 12 May 2026 it lives in `stream=oper, type=fc`.
> The retriever handles this automatically **per day** (so a date range spanning
> the boundary works): operational `od` control uses `oper/fc` on/after 12 May 2026
> and `enfo/cf` before; AIFS (`class: ai`) and research (`class: rd`) keep `enfo/cf`;
> perturbed members are always `enfo/pf`. The ensemble extractor treats a `type=fc`
> control field as member 0, same as `cf`.

**Observations (`observation_source: "stvl"`)** — replace `local_gpt` with:

```yaml
observation_source: "stvl"
stvl:
  sources: ["synop"]
  base_path: "/ec/vol/destine/continuous_evaluation/2mtemp/obs/raw"
```

Observations are pulled from STVL (`vtb.media.stvl_retrieve`) for every forecast valid
time and written as Metview geopoints with the names above. They are written
into an **identity-derived sub-folder** of `base_path`, named `stvl_{sorted_sources}`
(e.g. `.../obs/raw/stvl_synop`, `.../obs/raw/stvl_hdobs_synop`), so that they are not mixed with other
observation files under `base_path`. The STVL parameter is derived from `variable` (`tp24` uses `tp` with
a 24 h period).

> **One retrieval call per valid time.** STVL obs are fetched with a *separate*
> `stvl_retrieve()` call per valid time (`date=[single_vdt]`) rather than by passing the
> whole date list at once. Batching a date list into one call makes `vtb` build one
> `Fieldset` per date and then run them through `Fieldset.aligned_fieldsets()`, which
> cross-matches stations by `[stationID, lat, lon]` proximity *across dates* and merges
> them — subtly changing the station population versus single-date calls. Retrieving one
> date at a time avoids that cross-date merging and keeps the obs set identical to the
> reference `local_gpt` / MARS+STVL path. (The same one-date-per-call scheme is applied
> in the in-memory `quaver_extract` backend, so all three retrieval paths agree.)

> **No special submission needed.** `vtb` is a compiled extension tied to the ECMWF
> `python3` module and is not importable from the project's `.venv`. The tool handles
> this automatically: the STVL step runs in-process if `vtb` is importable, otherwise it
> is run once in a subprocess under a vtb-capable Python (resolved via `module load
> python3`, or `$S4E_VTB_PYTHON` if set). So a `stvl` config runs unchanged via
> `sbatch scripts/submit_job.sh` — no need to switch the whole pipeline off the `.venv`.
> Forecast (`mars`) retrieval only needs the `mars` CLI and never `vtb`.

> External (non-ECMWF) users cannot use `mars`/`stvl` (no MARS/STVL access) — keep
> `local_grib` / `local_gpt` and pre-retrieve, or use `dataset_climatology`. The tool
> raises a clear error if `mars`/`vtb` are unavailable.

#### Direct extraction — `source: "cams_netcdf"` (CAMS atmospheric composition)

CAMS variables (`aod500`, `pm2p5`, `pm10`, `go3`, `no2`, `so2`, `co`, `no`) are read
straight from raw per-site model/observation NetCDF files — no GRIB, no gridded
interpolation, and no `backend:` key needed (auto-selected, see below). Both
`forecast_model1`/`forecast_model2` use `source: "cams_netcdf"`,
`observation_source` is `"cams_netcdf"` too, and `cams_netcdf.network` names the
observation network the species is verified against:

```yaml
variable: "pm2p5"
read_data:
  forecast_model1:
    name: "icki_airnow"          # defaults expid to this name; override with cams_netcdf.expid
    source: "cams_netcdf"
    cams_netcdf:
      path: "/path/to/icki_airnow"       # dir containing <expid>_<YYYYMMDD>_<run_hour>.nc
  forecast_model2:
    name: "oper_airnow"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/path/to/oper_airnow"
  observation_source: "cams_netcdf"
  cams_netcdf:
    network: "airnow"                    # aeronet | airnow | airbase | china
    obs_path: "/path/to/airnow/processed"  # network ROOT; dated subdirs resolved automatically
```

`network:` is required whenever more than one network carries the species (all the
surface species) and optional for `aod500`, which only AERONET provides. It also
determines the units the scores come out in, so it is not a cosmetic setting —
see [§6 CAMS Data Selection](#6-cams-data-selection) for the network × species
matrix, the ver0d archive paths, and copy-paste configs per network.

Model/observation directory paths, names and (optional) `expid`/`run_hour` overrides
are entirely config-driven — nothing is hardcoded to any specific experiment name.
The pipeline auto-selects the `cams_extract` backend the moment `variable` is a
known CAMS species; no explicit `backend:` key
is required. See [§5 CAMS variables](#5-supported-variables) for the species table
and caveats (deterministic only, no orography/lapse-rate correction, no
`local_obs_climatology` thresholds).

#### Station tables from harp — `source: "harp_sqlite"` (limited-area models)

Limited-area model experiments verified with harp (e.g. the DEODE/DestinE on-demand runs)
are already interpolated to stations and stored in SQLite files. `src/harp_extract.py` joins
two forecast tables and the observation table by station id and valid time, and writes the
standard parquet files, so Steps 4–9 are unchanged. Both models and the observations must use
this source; deterministic mode only.

| Data | File | Table |
|---|---|---|
| Forecast | `{path}/{model}/{YYYY}/{MM}/FCTABLE_{PP}_{YYYYMM}_{HH}.sqlite` | `FC` |
| Observations | `{obs_path}/OBSTABLE_{YYYYMM}.sqlite`, otherwise `OBSTABLE_{YYYY}.sqlite` | `SYNOP` |

```yaml
read_data:
  forecast_model1:                 # reference
    name: "GDT_iekm"
    source: "harp_sqlite"
    harp_sqlite: {path: "/path/to/REF_FCTABLES"}      # optional model: <directory>, default = name
  forecast_model2:                 # evaluated
    name: "HAR_v5"
    source: "harp_sqlite"
    harp_sqlite: {path: "/path/to/MERGED/{yyyymm}/FCTABLE"}   # {yyyymm} = month of the run
  observation_source: "harp_sqlite"
  harp_sqlite:
    obs_path: "/path/to/obstables"
    exclude_wow: true              # default: drop WOW citizen stations (ids 42XXXXXXXX)
    max_station_distance_km: 2     # default: drop pairs whose station positions differ by more
auxiliary_fields:
  model1: {orog_path: "/ec/vol/destine/continuous_evaluation/destine_orog.grib"}
  model2: {station_heights_path: "/path/to/station_heights.csv"}   # columns SID, model_height
```

- **Variables**: `2t`, `mx2t`, `mn2t` (T2m), `10ff`, `mx10ff` (S10m), `tp24` (Pcp).
- **Lapse-rate correction**: the tables contain uncorrected 2t and `model_elevation` = 0. The model
  height is read from `station_heights_path` or `orog_path`; without either the run stops. Station
  heights of the long-run LAMs are made from their own surface geopotential with
  `scripts/make_lam_station_heights.py`. When the grid changes between runs (event forecasts), the CSV
  has a `date` column (YYYYMMDD of the run) and the height is taken per run and station
  (`scripts/make_lam_event_heights.py`). The station height is the one of the forecast station list,
  which has one value per station; the observation tables can hold several heights for one station and
  the code -99, and are used only when the list has none.
- **Selected runs**: `harp_sqlite.run_dates: [20260504, ...]` limits the extraction to these run dates
  (event sets); they must lie within `start_date`..`end_date`.
- **Same sample as another comparison**: `harp_sqlite.match_extraction: <extraction directory>` keeps only
  the station, run and step combinations of an earlier extraction. Used for IFS vs Global DT on the sample
  of the LAM vs Global DT scorecards (`scripts/make_gdt_vs_ifs_lamset.py`).
- **Stations**: where two station ids share a position, one is kept (Steps 5–8 identify a station by
  latitude and longitude). The position must agree within `max_station_distance_km` between the two
  forecast tables and the observations. `extract_points.area` is not supported; use `filter.area`.
- **Precipitation**: totals accumulated from the forecast start (LAM in mm although labelled
  `kg m-2 s-1`, IFS and Global DT in m) are converted to 24 h totals. The observed
  total ending at the valid time is the reported 24 h value when present, otherwise the sum of the 12, 6, 3
  or 1 h reports, only when they cover the 24 h without a gap (few stations report 24 h totals at 00 UTC).
  Trace codes (small negative values) count as 0 mm; values above 400, 300, 200, 150 and 100 mm for
  24, 12, 6, 3 and 1 h are removed as codes or errors.
- **Temperature**: two observation checks, both listed in the log. Isolated spikes are removed: values at
  least 10 °C above, or below, both neighbouring hours. Observations more than 15 °C from both forecasts in
  the same direction are removed as gross errors (a few stations with faulty sensors; below 0.05 % of the
  values in the 2024–2026 sets).
- **Wind**: isolated observation spikes are removed: values of at least 25 m/s that are also at least 3 times
  both neighbouring hours. The log lists them.
- **Hourly daily max/min**: `lead_time_frequency: 1` takes the `mx2t`/`mn2t`/`mx10ff` extreme from all 24 hourly
  values of both models and the observations. Station days with
  missing hours are not used (`filter.require_complete_days`). Do not combine it with the `clim_mx2t_*`/`clim_mn2t_*`/`clim_mx10ff_*` percentiles, which
  are made from 6-hourly observations.
- **Observation ids**: rows with a blank or infinite station id are dropped.
- Config generators: `scripts/make_lam_vs_gdt_longrun.py` (long runs), `scripts/make_lam_heatwave_summer26.py` (event forecasts).
- Slides: `scripts/plot_chain_slides.py` draws heatmaps and station maps (overall and by terrain) of IFS → Global DT → LAMs.

### Step 2 — Pre-process

Reads the options of the variable; the calculations are made in Steps 3 and 4.

- **Lapse-rate correction** (`2t`, `mx2t`, `mn2t`): `correction = lapse_rate × (station height − model height)` is added to the forecast, to each member in ensemble mode. Default true; `lapse_rate_correction: false` switches it off in both modes. It needs the station heights in the observation files and the orography of each model (`auxiliary_fields.model1/model2.orog_path`). Stations without height, with a correction above 50 °C or with a height difference above 10000 m are not used.
- **Units**: temperatures in K are recognised and converted to °C, for forecasts and observations. Precipitation is multiplied by `unit_conversion_factor`.
- **24 h totals** (`tp24`): `tp[step] − tp[step−24]`; negative differences (GRIB packing) are set to 0.
- **Wind speed** (`10ff`, `mx10ff`): `sqrt(u² + v²)`, for each member.

### Step 3 — Extract Points

Takes the forecasts at the observation stations (nearest grid point) and writes one **parquet file per forecast day** in `extract_points.output_path`: `<variable>_<model1>_vs_<model2>[_ens]_day<N>.parquet`.

Columns:

- `date` (initial date), `step`, `valid_time`, `station_id`, `lat`, `lon`
- `obs_value`
- `fc1_value`, `fc2_value` (deterministic), or `fc1_member_0 …`, `fc2_member_0 …` (ensemble; member 0 is the control)
- `sdfor` (terrain roughness) and `lsm` (land-sea mask) at the station
- `obs_height`, `fc1_height`, `fc2_height` (deterministic; the ensemble files hold corrected temperatures)

**Interrupted runs.** Each finished date is kept in `<output_path>/_tmp/` until the final files are written.
A run that was stopped continues with the remaining dates when it is submitted again.

**Missing forecasts.** A date with a missing or incomplete forecast is not used. The run extracts the other
dates and then stops with the list of failed dates and the reason of each one. If the forecasts do not exist,
list the dates in `extract_points.allow_missing_dates` (or set it to `true`) and run again; only the
failed dates are tried. Dates without observations only give a warning.

**Using files that already exist.** The settings of the extraction (models, steps, members, area, …) and its dates are
stored in the files. With `skip_extraction_if_exists: true` the existing files are used if their
settings serve the configuration, and the run stops with the list of differences if they do not. Files with more
steps or a larger area are accepted. Files made before December 2026 have no settings and cannot be checked.

> **Extending the period.** The period is not part of this check. If the files cover only a part of
> `start_date`..`end_date`, the run uses them and prints a WARNING with the dates that have no data. After a test
> with a few dates, use another `output_path` for the full period or set `skip_extraction_if_exists: false`.

**Several regions.** `extract_points.area` can be a list of names or boxes. The regions are then processed one after
another, with the name of the region added to `output_path` and `output_directory`. To avoid several
extractions of the same data, use `filter.area` (§9).

> **CAMS variables** use `cams_extract.py`, which reads the model and observation NetCDF files at the
> sites (see [§6](#6-cams-data-selection)). It writes the same files without heights, `sdfor` and `lsm`.

### Step 4 — Filter Data

Applied to the extracted data, in the same way in both modes:

1. **Period**: initial dates in `[start_date, end_date]`.
2. **Lead time**: only the forecast days of `lead_times` (hours), if given.
3. **Area**, **season**, **terrain** and **coast**: see [Section 9](#9-filters-and-quality-control).
4. **Quality control**: values outside physical limits are removed.
5. **Daily values** (`src/daily_aggregation.py`): one value per station and forecast day, for the observation, both models and every
   member: maximum (`mx2t`, `mx10ff`), minimum (`mn2t`) or mean (`2t`, `10ff`, CAMS species) of the steps of the
   day. For `tp24` the total of the forecast day (steps 24, 48, …) is used.

A day of temperature or wind is used only when all its steps are available (`filter.require_complete_days`). With
two of the four 6-hourly values the daily maximum is underestimated, and the event frequency changes with
respect to a climatology of complete days. The log gives the number of days left out. The CAMS species keep the incomplete days,
because some networks only measure in daylight.

A filter that cannot be applied (for example terrain classes without `sdfor`) is an error.

### Step 5 — Threshold

See [Section 7](#7-threshold-methods).

### Step 6 — Scores

See [Section 8](#8-verification-scores).

### Step 7 — Bootstrap

With `bootstrap.enabled: true`, a paired bootstrap of whole initial dates gives the confidence interval of each score difference (model 2 − model 1). The stations of a date stay together, so the correlation between stations on the same day does not make the intervals too narrow. With fewer than 5 dates single cases are resampled, and the intervals are then too narrow. The random numbers have a fixed `seed`: a repeated run gives the same result.

It is calculated within Step 6. For each score the CSV files have `<score>_diff_ci_low`, `<score>_diff_ci_high` and `<score>_is_significant` (the interval does not contain zero).

### Step 8 — Save

Three files for each season and terrain class in `save.output_directory`, and one with the sample sizes (§10):

```
scores_by_leadtime_<variable>[_<threshold>][_<season>][_<terrain>].csv
overall_scores_<variable>[_<threshold>][_<season>][_<terrain>].csv
settings_<variable>[_<threshold>][_<season>][_<terrain>].json
observation_counts_<variable>.csv
```

> **Use a different `output_directory` for each experiment.** The file names of the scores contain the threshold only for `fixed` and
> `dataset_climatology`, and the names of the figures and of `observation_counts` never do. Two
> configurations with the same models and another threshold, period or area would overwrite each other's files.
> Put the models, the threshold and the period in the folder name.

### Step 9 — Plot

Draws the scorecards from the scores of Step 6. Rows are forecast days, columns are terrain classes and seasons. Each cell has:

- centre: difference of model 2 with respect to model 1 in % (definition in §10). **Blue: model 2 better; red: model 1 better**, for every score. For `ens_spread` and `twCRPS_spread` blue means more spread;
- **black border**: the difference is significant;
- top right: number of observed events; bottom right: score of model 2;
- top left, only in the hit, miss and false-alarm parts of twMAE and twCRPS: share of the total score of model 2.

The colour scale is symmetric, with a range for each score (from ±20% to ±50%) that `plot.color_limits` changes.

#### Configuration options

All options live under the `plot:` block. Only these keys are read — any others are ignored.

| Key | Values | Default | Effect |
|-----|--------|---------|--------|
| `enabled` | `true` / `false` | `true` | Master switch. `false` skips Step 9 entirely. |
| `heatmap_style` | `"smooth"` / `"normal"` | `"normal"` | `smooth` = continuous colours **plus** a figure with four scores; `normal` = colour classes. |
| `dpi` | integer | `300` | Output resolution in dots-per-inch. Lower (e.g. `150`) for quick previews, higher for print. |
| `format` | `"png"` / `"pdf"` / `"svg"` | `"png"` | Output file type. Use `pdf`/`svg` for scalable vector figures. |
| `forecast_days` | list of ints, e.g. `[1, 3, 5]` | all scored days | Forecast days (rows) to draw. |
| `color_limits` | mapping, e.g. `{twMAE: 20}` or `{default: 20}` | built-in per score (e.g. twMAE ±50%) | Symmetric colourbar range (±%) of the % difference heatmaps, per score name; `default` applies to every score not listed. Use a narrower range when differences are small. |
| `line_plots.enabled` | `true` / `false` | `true` | Draw the score line plots (below) into `<output_directory>/line_plots/`. |
| `line_plots.scores` | list of score names, or `"all"` | ensemble: `[twCRPS, CRPSS, BSS, tw_quantile_score, event_rate]`; deterministic: `[ETS, PSS, twMAE, bias, event_rate]` | Scores drawn as line plots (two figures per score). Names not present in the results are skipped with a message. |
| `line_plots.season_plot_days` | list of ints | `[1, 3, 5, 7, 10]` (those available) | Forecast days shown as columns of the score-vs-season figure. |

#### What gets produced

With `heatmap_style: "smooth"` a run writes the following files. `<conditions>` is `all_conditions`, or the season when there is only one season and terrain class:

| File | Content |
|------|---------|
| `heatmap_smooth_<score>_<var>_<m1>_vs_<m2>_<conditions>.<fmt>` | one scorecard for each score |
| `heatmap_smooth_panel_<var>_<m1>_vs_<m2>_<conditions>.<fmt>` | four scores in one figure (ensemble mode) |
| `line_plots/lines_vs_leadtime_<score>_<var>[_<thr>].<fmt>` | both models vs forecast day; rows = terrain classes (or regions), columns = seasons |
| `line_plots/lines_vs_season_<score>_<var>[_<thr>].<fmt>` | both models vs season; rows = terrain classes, columns = `season_plot_days` (only with ≥ 2 seasons) |

In the line plots the model2 marker is filled where the model2 − model1 difference is significant (95 % bootstrap) and open otherwise. `event_rate` is the observed event frequency (n_exceedances / n_samples); for deterministic runs the forecast event frequency of each model, reconstructed from POD, PSS and FAR, is drawn as dashed lines. Line plots are drawn after the heatmaps and a failure in them only prints a warning.

The figure with four scores is drawn when at least two of them are available, i.e. in ensemble mode:

| Panel | Score |
|-------|-------|
| A | `twCRPS` |
| B | `extreme_spread_skill_ratio` |
| C, D | the two most extreme levels of the threshold-weighted quantile score: 0.95 and 0.98 for events above the threshold, 0.05 and 0.02 for events below |

#### Re-plotting without re-scoring

Set `skip_scoring_if_exists: true` and run the same configuration again. The saved scores are read, only Step 9 is executed, and the changes of the `plot` block are applied. If the saved scores were made with other settings (`settings_*.json`), the run stops with the list of differences.

**Example** — regenerate only the plots after changing appearance (e.g. switch to PDF at higher resolution):

```yaml
# in your config.yaml
skip_extraction_if_exists: true   # keep existing parquet files
skip_scoring_if_exists:    true   # keep existing score CSVs → only Step 9 runs

plot:
  enabled: true
  heatmap_style: "smooth"
  format: "pdf"                    # was "png"
  dpi: 300
```

```bash
# then just rerun the pipeline on the same config
python run.py config.yaml
```

---

## 5. Supported Variables

### 2m Temperature (`2t`)

- GRIB parameter: `2t` (shortName)
- Observations: synop 2m temperature (°C after K→°C)
- Pre-processing: conversion to °C; lapse-rate correction (default), recommended in complex terrain
- Typical threshold: p1 (cold extremes) or p99 (warm extremes) from obs climatology
- `lead_time_frequency: 6` gives 6-hourly steps, and the daily means are verified. With 24 only the value at 00 UTC is verified

### Daily Max / Min 2m Temperature (`mx2t` / `mn2t`)

`mx2t` and `mn2t` verify the **daily maximum** and **daily minimum** 2 m
temperature. They are **not** native archived fields (many models, e.g. AIFS,
do not store `mx2t`/`mn2t`) — they are **derived from the ordinary 6-hourly
`2t`**: for every forecast day the max (`mx2t`) or min (`mn2t`) of the sub-daily
2t values is taken, on **both** the forecast and the observations, at scoring
time.

Because they are physically `2t`, everything upstream of the daily
aggregation is identical to `2t` — retrieval (`param=2t`), GRIB/obs file IO,
K→°C conversion, lapse-rate correction and 2t quality control all treat
`mx2t`/`mn2t` exactly as `2t` (via `utils.physical_variable`). Only two things
differ, both driven by the `variable:` field:

- **Daily aggregation** (`utils.daily_aggregation_method`): `mean` for `2t`,
  `max` for `mx2t`, `min` for `mn2t`.
- **Climatology reference**: the `threshold.local_obs_climatology.parameter`
  must be set to `mx2t`/`mn2t` so the per-station percentiles are read from the
  matching `clim_mx2t_*` / `clim_mn2t_*` files (daily-max / daily-min obs
  percentiles), not the daily-mean `clim_2t_*` files.

| `variable` | Aggregation | Clim `parameter` | Typical `event_type` / `percentile` |
|-----------|-------------|------------------|-------------------------------------|
| `2t`   | daily mean | `2t`   | `above`/99 (warm) or `below`/1 (cold) |
| `mx2t` | daily max  | `mx2t` | `above`/99 (warm max extremes) |
| `mn2t` | daily min  | `mn2t` | `below`/1 (cold min extremes) |

> **Requires sub-daily samples.** Because the daily max/min is taken over the
> sub-daily 2t values, deterministic `mx2t`/`mn2t` configs **must** use
> `lead_time_frequency: 6` (so each day has the 06/12/18/24 h samples to
> aggregate); `lead_time_frequency: 24` would give one value per day and make
> the max/min meaningless. Ensemble configs that list `steps` need the four 6-hourly
> steps of each day.

Build the `clim_mx2t_*` / `clim_mn2t_*` climatology files with
`obs_clim_local/run_mx2tmn2t.sh` (daily max/min of 6-hourly STVL 2t, consistent
with the forecast aggregation) before running a `local_obs_climatology`
threshold. MARS availability of the underlying 2t can be checked with
`scripts/check_mx2t_availability.sh`.

### 24h Precipitation (`tp24`)

- GRIB parameter: `tp` (total precipitation, accumulated from T+0)
- Observations: 24h accumulated precipitation from synop/hdobs (mm)
- Pre-processing: m→mm conversion (`unit_conversion_factor: 1000`); 24 h totals from the difference of two steps
- Typical threshold: p99 (heavy precipitation)
- `lead_time_frequency: 24` (daily). With 6 the extraction holds overlapping 24 h totals; only the total of each forecast day is verified

### 10m Wind Speed (`10ff`)

- GRIB parameters: `10u`, `10v` (U and V components)
- Wind speed computed as `sqrt(u² + v²)`
- Observations: 10m instantaneous wind speed (m/s)
- Typical threshold: p98 (strong winds)
- `lead_time_frequency: 6`: the daily means are verified

### Daily Max 10m Wind Speed (`mx10ff`)

`mx10ff` verifies the **daily maximum** of the 6-hourly 10 m wind speed, built the
same way as `mx2t`: it is physically `10ff` (same U/V GRIB, observations, wind QC and
extraction, via `utils.physical_variable`), and for every forecast day the **max** of
the sub-daily values is taken on both forecast and observations at scoring time.

- Requires `lead_time_frequency: 6` (the 06/12/18/24 h samples are what is maximised).
- Set `threshold.local_obs_climatology.parameter: "mx10ff"` so the per-station
  percentiles come from the daily-max climatology (`clim_mx10ff_*`), not the
  daily-mean `clim_10ff_*` files. Build them with `obs_clim_local/run_mx10ff.sh`
  (daily max of 6-hourly STVL 10ff, 2005-2024, 65% availability).
- An existing `10ff` extraction made before December 2026 can be used through links named
  `mx10ff_*_day{d}.parquet` in a separate `output_path`. Later files store the variable in their settings, and a
  different variable is an error: extract `mx10ff` directly.
- Station ids in climatology files may be non-numeric (e.g. `_1961389`); thresholds
  are matched to observations by latitude/longitude, so this is harmless.

### CAMS Atmospheric Composition Variables

Read via the raw-NetCDF `cams_extract` backend (`source: "cams_netcdf"`, see
[Step 1](#4-pipeline-steps-in-detail)) — no GRIB/gridded interpolation involved.

| Variable | Description | Obs networks | Unit | Typical threshold |
|----------|-------------|--------------|------|--------------------|
| `aod500` | Aerosol optical depth at 500 nm | AERONET | dimensionless | fixed (e.g. 0.2–0.5) |
| `pm2p5` | PM2.5 surface concentration | AirNow, Airbase, China | µg/m³ (all networks) | fixed 35 (AirNow, US EPA 24h) / 25 (Airbase, EU 2030) |
| `pm10` | PM10 surface concentration | AirNow, Airbase, China | µg/m³ (all networks) | fixed |
| `go3` | Surface ozone | AirNow, Airbase, China | **ppb** (AirNow) / **µg/m³** (Airbase, China) | fixed 70 ppb (AirNow) / 120 µg/m³ (Airbase) |
| `no2` | Surface NO2 | AirNow, Airbase, China | **ppb** (AirNow) / **µg/m³** (Airbase, China) | fixed |
| `so2` | Surface SO2 | AirNow, Airbase, China | **ppb** (AirNow) / **µg/m³** (Airbase, China) | fixed |
| `co` | Surface CO | AirNow, Airbase, China | **ppm** (AirNow) / **µg/m³** (Airbase, China) | fixed |
| `no` | Surface NO | AirNow only | ppb | fixed |

> The unit — and therefore the meaning of any `fixed` threshold — **depends on which
> network you select**. AirNow reports gases as volume mixing ratios, Airbase and
> China as mass concentrations. [§6 CAMS Data Selection](#6-cams-data-selection) is
> the authoritative matrix of network × species × obs variable × unit.

Notes and caveats:

- **Unit conversion is automatic** inside `cams_extract.py` — kg/m³→µg/m³ for PM
  species; kg/kg→ppb/ppm for AirNow gases via the molar-mass ratio; kg/kg→µg/m³ for
  Airbase/China gases via the air density built from the model file's own `lnsp` and
  `t_ml137`. No `unit_conversion_factor` is needed (or used) in the config.
- **Deterministic mode only** — there is no ensemble Step-3 path for CAMS species.
- **No orography/coastal filtering or lapse-rate correction**: the per-site
  NetCDF has no `sdfor`/`lsm`/height columns, so `filter.orography_type` and
  `remove_coastal_stations` are self-skipped and `lapse_rate_correction` has no
  effect for these variables.
- **Threshold methods**: only `fixed`, `dataset_climatology` and
  `model_percentile` apply — `local_obs_climatology` needs climatology files per station
  that do not exist for CAMS species (see [§7 Threshold Methods](#7-threshold-methods)).
- **Area filtering** works via `filter.area`, with the named areas or a box (see
  [§9](#region-filterarea)). `area: null` uses all the stations of the network.
- **Adding a species or network**: a species needs an entry in
  `cams_extract.SPECIES` (model variable name, molar mass for gases) **and** an
  entry in the relevant network's `NETWORKS[...]["species"]` map (obs variable name
  + unit conversion) — the latter is what makes the pair available. A whole new
  observation network is one `NETWORKS` entry. No other code changes needed.

---

## 6. CAMS Data Selection

CAMS atmospheric composition is verified against **point observation networks**, not
against synoptic station files, so selecting the data means answering three questions
instead of two. This section is the reference for all three; see
[§5 CAMS variables](#5-supported-variables) for the species list and general caveats.

### What you select

| # | Config key | What it picks |
|---|------------|---------------|
| 1 | `variable` | the **species** — `aod500`, `pm2p5`, `pm10`, `go3`, `no2`, `so2`, `co`, `no` |
| 2 | `read_data.cams_netcdf.network` | the **observation network** — `aeronet`, `airnow`, `airbase`, `china` |
| 3 | `cams_netcdf.path` / `.obs_path` | **where** the model and obs NetCDF live |

No `backend:` key is needed — the `cams_extract` backend is auto-selected as soon as
`variable` is a registered CAMS species (`src/run.py`).

> **The network is not a cosmetic choice.** Model site extractions are produced
> *per network*, and the same species is reported in **different units** by different
> networks. Get this wrong and the run either matches no stations or silently scores
> the wrong quantity — see [Thresholds](#choosing-a-threshold-in-the-right-unit).

### Network × species availability

Each cell gives the **observation variable name** and the **unit the scores come out
in**. An em dash means that network does not carry that species.

| Species | `aeronet` | `airnow` | `airbase` | `china` |
|---------|-----------|----------|-----------|---------|
| `aod500` | `AOT-500nm` — dimensionless | — | — | — |
| `pm2p5` | — | `PM2.5` µg/m³ | `PM2.5` µg/m³ | `PM2.5` µg/m³ |
| `pm10` | — | `PM10` µg/m³ | `PM10` µg/m³ | `PM10` µg/m³ |
| `go3` | — | `OZONE` **ppb** | `O3` **µg/m³** | `O3` **µg/m³** |
| `no2` | — | `NO2` **ppb** | `NO2` **µg/m³** | `NO2` **µg/m³** |
| `so2` | — | `SO2` **ppb** | `SO2` **µg/m³** | `SO2` **µg/m³** |
| `co` | — | `CO` **ppm** | `CO` **µg/m³** | `CO` **µg/m³** |
| `no` | — | `NO` ppb | — | — |

Roughly: **AirNow reports gases as volume mixing ratios (ppb/ppm); Airbase and China
report them as mass concentrations (µg/m³).** PM is µg/m³ everywhere. Ozone also
changes *name*: `OZONE` on AirNow, `O3` on the other two.

- `network:` is **required** for every surface species, since three networks carry
  each one. Omitting it is an error, not a default.
- `network:` is **optional for `aod500`** — only `aeronet` carries it, so it is
  inferred.

The authority for this table is the `NETWORKS` registry in
[`src/cams_extract.py`](../src/cams_extract.py); adding a species to a network is one
entry in that network's `species` map.

### How units are reconciled

Model fields are archived in SI-ish units and converted to the obs unit during
extraction. You do **not** set `unit_conversion_factor` for CAMS species — it is not
used on this path.

| `conv` | Model native | Becomes | Applied to |
|--------|--------------|---------|------------|
| `none` | dimensionless | unchanged | `aod500` |
| `conc` | kg m⁻³ | µg/m³ (`× 1e9`) | `pm2p5`, `pm10` — all networks |
| `vmr` | kg kg⁻¹ | ppb / ppm (`× M_air/M_species × 1e9` or `1e6`) | AirNow gases |
| `density` | kg kg⁻¹ | µg/m³ (`× ρ × 1e9`) | Airbase / China gases |

The `density` route needs air density, built from the model file's own fields:

```
ρ = exp(lnsp) · (M_air/1000) / (R · t_ml137)      [kg/m³]
```

which mirrors ver0d's `$mmr2ugm3` factor. The `*_airbase` and `*_china_aq` model
directories carry both `lnsp` and `t_ml137` for this purpose; the `*_airnow`
directories carry only `lnsp`, because AirNow verifies in ppb and needs no
temperature. Pointing a `density` species at an `*_airnow` directory therefore fails
immediately with a message naming the missing variable, rather than guessing.

### Where the data lives (ECMWF ver0d archive)

All paths are relative to `/ec/vol/cams/ver0d/data/`.

| Network | Model directory | Obs root (`obs_path`) | Dated subdir | Obs filename |
|---------|-----------------|-----------------------|--------------|--------------|
| `aeronet` | `mode_aod/model_data/<expid>` | `mode_aod/aeronet_1.5_nrt` | `YYYYMM/DD` | `Aeronet_AOT_L1.5_Table_YYYYMMDD.nc` |
| `airnow` | `mode_gaw/model_data/<expid>_airnow` | `mode_gaw/airnow/processed` | `YYYYMM` | `airnow_YYYYMMDD.nc` |
| `airbase` | `mode_gaw/model_data/<expid>_airbase` | `mode_gaw/airbase_ineris_d20/processed` | `YYYY` | `airbase_ineris_YYYYMMDD.nc` |
| `china` | `mode_gaw/model_data/<expid>_china_aq` | `mode_gaw/china_aq_globvalsvr/processed` | `YYYY` | `china_gsv_YYYYMMDD.nc` |

Note the dated-subdirectory granularity differs per network (month+day, month, year).
You point `obs_path` at the **root** — the dated subdirectory is derived per day, so a
date range crossing a month or year boundary needs no special handling. A **flat**
directory of obs files is also accepted as a fallback, which is why the
`cams_sample_data/` trees work against the same network entry.

Model files are always `<expid>_<YYYYMMDD>_<HH>.nc`.

### Missing observation data

The obs archive has gaps, and extraction tolerates all of them per day rather than
aborting the run:

- **Daily obs file absent** (e.g. the Airbase 2025 archive has 354 of 365 days) —
  that day simply contributes no observations to any window that overlaps it.
- **File present but the species variable missing** — occasionally a daily file is
  written without one species (e.g. `airbase_ineris_20250502.nc` carries O3, NO2,
  PM10, CO and SO2 but no `PM2.5`). This is treated exactly like an absent file:
  extraction prints `[WARN] <file> has no '<obs_var>' variable — treating <date> as
  a day without obs` once (the day is cached) and continues.
- **Whole obs window empty** — when none of the days in a forecast's obs window has
  data (e.g. dates past the end of the archive), the date has no rows and is listed at the end:
  `WARNING: no observations for N dates: …`.

None of these are errors: scores are computed from whatever (site, step) pairs remain.
A run in which no date has observations is an error, with an example of the paths tried: it points at a
configuration problem (wrong `obs_path` or network).

A missing **model** file is an error for that date, for either model (see
[Step 3](#step-3--extract-points) and `extract_points.allow_missing_dates`).

### Copy-paste configurations

Each block is the `read_data` + `extract_points` + `threshold` portion; take the rest
(scores, bootstrap, save, plot) from any config in `configs/cams/`.

**AERONET — AOD at 500 nm** (`network:` may be omitted here):

```yaml
variable: "aod500"
read_data:
  forecast_model1:
    name: "icki"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_aod/model_data/icki"
  forecast_model2:
    name: "oper"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_aod/model_data/oper"
  observation_source: "cams_netcdf"
  cams_netcdf:
    network: "aeronet"
    obs_path: "/ec/vol/cams/ver0d/data/mode_aod/aeronet_1.5_nrt"
extract_points:
  output_path: "/perm/<user>/scorecards4extremes/extracted_points/cams_aod500_aeronet_icki_vs_oper"
threshold:
  method: "fixed"
  event_type: "above"
  fixed:
    value: 0.5              # dimensionless
```

**AirNow — surface ozone in ppb** (North America):

```yaml
variable: "go3"
read_data:
  forecast_model1:
    name: "icki_airnow"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/icki_airnow"
  forecast_model2:
    name: "oper_airnow"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/oper_airnow"
  observation_source: "cams_netcdf"
  cams_netcdf:
    network: "airnow"
    obs_path: "/ec/vol/cams/ver0d/data/mode_gaw/airnow/processed"
extract_points:
  output_path: "/perm/<user>/scorecards4extremes/extracted_points/cams_go3_airnow_icki_vs_oper"
filter:
  area: "north_america"
threshold:
  method: "fixed"
  event_type: "above"
  fixed:
    value: 70.0             # ppb  — NOT interchangeable with the airbase value
```

**Airbase / EEA — surface ozone in µg/m³** (Europe):

```yaml
variable: "go3"
read_data:
  forecast_model1:
    name: "icki_airbase"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/icki_airbase"
  forecast_model2:
    name: "oper_airbase"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/oper_airbase"
  observation_source: "cams_netcdf"
  cams_netcdf:
    network: "airbase"
    obs_path: "/ec/vol/cams/ver0d/data/mode_gaw/airbase_ineris_d20/processed"
extract_points:
  output_path: "/perm/<user>/scorecards4extremes/extracted_points/cams_go3_airbase_icki_vs_oper"
filter:
  area: "europe"
threshold:
  method: "fixed"
  event_type: "above"
  fixed:
    value: 120.0            # µg/m³
```

**China AQ — surface ozone in µg/m³**:

```yaml
variable: "go3"
read_data:
  forecast_model1:
    name: "0080_china_aq"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/0080_china_aq"
  forecast_model2:
    name: "oper_china_aq"
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/oper_china_aq"
  observation_source: "cams_netcdf"
  cams_netcdf:
    network: "china"
    obs_path: "/ec/vol/cams/ver0d/data/mode_gaw/china_aq_globvalsvr/processed"
extract_points:
  output_path: "/perm/<user>/scorecards4extremes/extracted_points/cams_go3_china_0080_vs_oper"
filter:
  area: null                # the network already limits the region
threshold:
  method: "fixed"
  event_type: "above"
  fixed:
    value: 160.0            # µg/m³
```

Swap `variable:` for any other species the network carries (see the matrix) and
adjust the threshold to that species' unit.

### Where the parquet goes, and re-running

Step 3 writes the extracted point data to `extract_points.output_path`:

- **while running** — one file per base date in `<output_path>/_tmp/`, so a job killed
  by wall time resumes instead of starting over;
- **at the end** — merged into `<output_path>/<variable>_<fc1_name>_vs_<fc2_name>_day<N>.parquet`,
  one per forecast day, and `_tmp/` is deleted. If nothing was extracted, `_tmp/` is
  deliberately kept for inspection.

`save_format: "pandas"` does **not** select the format — CAMS extraction always writes
parquet. The setting is only passed to Step 4 so it knows how to read the files back;
changing it will break loading rather than change the output.

> **Reminder 1 — check `output_path` is somewhere you can write.** In this repo
> `extracted_points/` is a **symlink into another user's `/perm` space**, so it is
> read-only for everyone else — do not write extraction output there. Point
> `output_path` at your own space instead, e.g.
> `/perm/<user>/scorecards4extremes/extracted_points/...` (paths are used literally:
> `$USER` and `~` are **not** expanded). By contrast `results/` — the Step 8
> `save.output_directory` — is a normal directory in the repo, so it needs no change.
> A non-writable `output_path` fails fast with `PermissionError` from the initial
> `mkdir`, before any data is read, so there is no risk of a half-written dataset —
> but no run produces output until it is fixed. The pre-aligned configs
> (`config_*_fixed*.yaml`, without `raw`) still point at the shared directory on
> purpose: they only *read* parquet from it.

> **Reminder 2 — extending the period of a test.** With `skip_extraction_if_exists: true` the files of a
> test over a few days are used again for a longer period, with only a WARNING about the dates without data.
> Use another `output_path` or set the flag to `false` for the full period. See also
> [Step 3](#step-3--extract-points).

### Experiment IDs and model directory names

`expid` defaults to the model's `name:`, and it must be the **full directory
basename**, because files are `<expid>_<YYYYMMDD>_<HH>.nc`. Override it explicitly
only when `name:` needs to differ (`name:` is what appears in output filenames and
plot labels):

```yaml
  forecast_model1:
    name: "control"                                  # label used in filenames
    source: "cams_netcdf"
    cams_netcdf:
      path: "/ec/vol/cams/ver0d/data/mode_gaw/model_data/icki_airbase"
      expid: "icki_airbase"                          # actual file prefix
```

> **Do not construct the suffix yourself.** In ver0d it is a settings-file basename,
> not `expid + "_" + network`. For the china network, `oper_china_aq` exists but
> `oper_china` does not, while `icki_china` exists and `icki_china_aq` does not.
> List the directory and use what is there.

Extraction prints a `[WARN]` if an expid does not end with the suffix expected for the
selected network. It is only a warning, because of the naming irregularity above — but
if the networks are really mixed, the run then stops with **"No data was extracted"**,
since the model station list belongs to a different network than the observations.

### Choosing a threshold in the right unit

This is the easiest way to get a plausible-looking but meaningless scorecard. A
`fixed` threshold of `70` means **70 ppb** on AirNow but **70 µg/m³** (≈ 35 ppb) on
Airbase — a completely different event. Nothing in the pipeline can detect the
mistake; it simply scores the wrong exceedances.

Values used by the shipped configs, as **illustrative** starting points rather than
authoritative regulatory limits:

| Species | Network | Threshold | Rationale |
|---------|---------|-----------|-----------|
| `aod500` | `aeronet` | 0.2 – 0.5 | dimensionless; pick per aerosol regime |
| `pm2p5` | `airnow` | 35 µg/m³ | US EPA "Unhealthy for Sensitive Groups", 24 h |
| `pm2p5` | `airbase` | 25 µg/m³ | EU 2030 24 h limit value |
| `go3` | `airnow` | 70 ppb | US EPA 8 h O₃ standard |
| `go3` | `airbase` | 120 µg/m³ | EU 8 h target value |
| `go3` | `china` | 160 µg/m³ | CN Grade II 8 h limit |

`dataset_climatology` and `model_percentile` are unit-agnostic and therefore safe
across networks — prefer them when comparing the *same* species across *different*
networks. `local_obs_climatology` is not available for CAMS
species (see [§7 Threshold Methods](#7-threshold-methods)).

### Area filtering

`filter.area` accepts the named areas and boxes of [§9](#region-filterarea), among them `europe`,
`north_america` (10–85 N, 158–50 W) and `asia` (10–75 N, 50–150 E). An unknown name is an error. Each network is
regional (AirNow ≈ North America, Airbase ≈ Europe, china_aq ≈ China; AERONET is global), so the area is
usually not needed.

### Ready-made configs

| Config | Data |
|--------|------|
| `configs/cams/config_aod500_ver0d_aeronet_fixed0.5.yaml` | real archive, AERONET |
| `configs/cams/config_go3_ver0d_airbase_fixed120.yaml` | real archive, Airbase |
| `configs/cams/config_go3_ver0d_china_fixed160.yaml` | real archive, China |
| `configs/cams/config_pm2p5_ver0d_airbase_fixed25.yaml` | real archive, Airbase |
| `configs/cams/config_pm2p5_icki_vs_oper_raw_eccams_fixed35.yaml` | real archive, AirNow |
| `configs/cams/config_*_raw_*.yaml` | `cams_sample_data/` sample tree |

### Optional overrides

Under `read_data.cams_netcdf` (obs side) — needed only for a layout the registry does
not already describe:

| Key | Default | Purpose |
|-----|---------|---------|
| `obs_subdir` | per network | strftime pattern of the dated subdir; `null` for flat |
| `obs_filename` | per network | strftime pattern of the daily obs file |
| `engine` | `null` (auto) | xarray engine. Auto works archive-wide: AERONET files are netCDF-3 classic, the rest HDF5 |
| `obs_pad_days` | `1` for `aeronet`, else `0` | extra days read either side of the obs window |

Under each `forecast_model*.cams_netcdf` (model side):

| Key | Default | Purpose |
|-----|---------|---------|
| `expid` | the model's `name:` | file prefix |
| `run_hour` | `"00"` | forecast cycle |

Only 00Z is available for the gaw networks (`airnow`, `airbase`, `china`); `mode_aod`
also holds 12Z runs, and analysis (`*_an`) expids are 6-hourly.

`obs_pad_days` exists because AERONET files sometimes contain records timestamped in a
neighbouring day, so ver0d widens its AOD search by ±1 day and this backend does the
same. Padding cannot pull in out-of-window observations — every obs is binned by its
own timestamp and kept only if it falls within ±1.5 h of a real model step — so a
wider read only recovers misfiled records. In practice it affects the shortest lead
time (step 3, nearest midnight) and leaves later forecast days untouched.

### Troubleshooting

| Message | Cause | Fix |
|---------|-------|-----|
| `variable 'pm2p5' is available from several networks [...] — set read_data.cams_netcdf.network` | `network:` omitted for a species carried by more than one network | add `network:` |
| `unknown observation network 'X' (known: [...])` | typo in `network:` | use one of the listed names |
| `network 'airbase' does not carry variable 'no'` | that pair does not exist | pick a network that carries it (message lists them) |
| `needs conv='density', which requires ['lnsp', 't_ml137'] [...] but ['t_ml137'] are absent` | a µg/m³ gas pointed at an `*_airnow` model dir | point at the `*_airbase` / `*_china_aq` extraction |
| `No data was extracted … Observation files are expected as e.g. …` | wrong `obs_path`, or root vs dated subdir confusion | compare the printed paths with the archive table above |
| `[WARN] ... expid 'X' does not end with '_airbase'` | expid may belong to another network | verify the directory; harmless if the ver0d name is irregular |
| `[WARN] <file> has no '<obs_var>' variable — treating <date> as a day without obs` | archive gap: that daily file was written without the species (see *Missing observation data* above) | none needed — the day is skipped, the run continues |
| `WARNING: no observations for N dates` | no obs data in the whole window of those forecasts (missing files, or dates past the archive end) | none needed if occasional |
| `… dates could not be extracted` | model files are missing | see `extract_points.allow_missing_dates` in [Step 3](#step-3--extract-points) |
| `No data was extracted` although the observation files exist | model and obs are from different networks, so station IDs never intersect | make the model dir and `network:` agree |
| Scores look wrong but the run "worked" | threshold in the wrong unit | check the unit column in the matrix above |

The Step-3 header echoes the resolved network, obs variable, conversion mode, and the
exact obs paths being tried — check it first when a run comes back empty.

---

## 7. Threshold Methods

The method is given in `threshold.method`, and the side of the distribution in `threshold.event_type`:
`above` (events are values **≥** the threshold) or `below` (values **≤** the threshold). See also
[THRESHOLD_METHODS.md](THRESHOLD_METHODS.md).

### `fixed`

A single global value applied uniformly to all stations and dates.

```yaml
threshold:
  method: "fixed"
  event_type: "below"
  fixed:
    value: -10.0           # in the unit of the scores (°C, m/s, mm)
```

Best for: WMO warning thresholds, physical process studies.
Caveat: ignores geographic and seasonal climatological variability.

### `dataset_climatology`

The Nth percentile of the observations that are verified (in-sample): one value for each forecast day, season and terrain class, over all the stations and dates after the filters.

```yaml
threshold:
  method: "dataset_climatology"
  event_type: "above"
  dataset_climatology:
    percentile: 99
```

Best for: quick exploratory runs where no external climatology is available.
Caveat: threshold changes if the dataset period or station list changes; not reproducible across experiments.

### `local_obs_climatology` *(recommended; requires pre-built climatology files)*

Per-station percentile from an **independent historical obs climatology**, pre-computed by `obs_clim_local/obsclim.py`.

> **ECMWF users**: the builder (`obs_clim_local/obsclim.py`) retrieves observations from the ECMWF STVL database. Pre-built files for Europe covering 2005–2024 are included in the repository at `obs_clim_local/`.
>
> **External users**: the obs climatology builder requires STVL (ECMWF-internal). If you do not have STVL access you cannot generate new climatology files. For your first runs, use `dataset_climatology` instead (see above) — it requires no external files. The events are then the extremes of the whole region, not those of each station.

Stations are matched by nearest lat/lon (≤ 0.1° tolerance).

```yaml
threshold:
  method: "local_obs_climatology"
  event_type: "below"
  local_obs_climatology:
    path: "/path/to/scorecards4extremes/obs_clim_local"
    parameter: "2t"      # 2t | mx2t | mn2t | 10ff | mx10ff | tp
    percentile: 1        # 1 for cold extremes, 99 for warm/wet
    window_days: 1
    n_years: 20
    first_year: 2005
    last_year: 2024
    min_availability_pct: 65
```

This method uses **monthly** climatology files (one per calendar month) allowing the threshold to vary seasonally. The threshold does not depend on the verification period.

- The files contain integer percentiles only (`q0`…`q100`); `percentile` must be one of them. A
  missing column is reported as a warning and those rows get no threshold — nothing is
  interpolated or extrapolated.
- The month is that of the verified day: a 24 h total or a day that ends at 00 UTC on 1 February belongs to
  January. The threshold is assigned to the daily values.
- A month without a climatology file is an error, unless `allow_missing_months: true` leaves its cases out.
- **`min_threshold`** (default: none): cases whose percentile is lower are not verified. At stations that are dry on
  more days than the percentile (for example p99 in a month with rain on less than 1% of the days), the percentile is
  0 mm and, without a minimum, every dry day counts as an event. [SCIENCE.md](SCIENCE.md) describes the effect on the
  scores. With a minimum, the log gives the number of cases left out.
- Stations without a climatology within `max_match_dist` (default 0.1°) are not verified.
- Thresholds are rounded to 32-bit precision, that of the stored observations and forecasts, so
  values equal to T (e.g. −4.1 °C) count as events.

### `model_percentile`

Percentile of the forecasts of one model at each station (deterministic mode only).

```yaml
threshold:
  method: "model_percentile"
  event_type: "above"
  model_percentile:
    percentile: 99
    model: "fc1"           # fc1 (default) or fc2
```

The same threshold is applied to the observations and to both models. It depends on the bias of the
chosen model, so it is not recommended to compare models.

The methods `station_climatology` and `area_mean_climatology` are no longer available; use
`local_obs_climatology`.

---

## 8. Verification Scores

### Deterministic scores

| Score | Config key | Description |
|-------|-----------|-------------|
| Equitable Threat Score | `ETS` | Skill relative to random chance; 0 = no skill, 1 = perfect. **Degenerates toward 0 for rare events — prefer SEDI for the tail.** |
| Peirce Skill Score | `PSS` | POD − POFD; range −1 to 1. Also degenerates for rare events. |
| Symmetric Extremal Dependence Index | `SEDI` | **Recommended categorical score for extremes.** Non-degenerate as the event gets rarer (Ferro & Stephenson 2011); 0 = no skill, 1 = perfect. See bias caveat below. |
| Extremal Dependence Index | `EDI` | Non-degenerate like SEDI but not symmetric and easier to hedge; reported as a cross-check. Same bias caveat. |
| Probability of Detection | `POD` | Fraction of observed events that were forecast |
| False Alarm Ratio | `FAR` | Fraction of forecast events that were false alarms |
| Threshold-weighted MAE | `twMAE` | Chaining-function score (Taggart 2022): `mean\|max(fc,T) − max(obs,T)\|` for the upper tail (`min` for the lower). The deterministic analogue of twCRPS; penalises hits, misses **and** false alarms. **Not** the indicator-weighted `1{max≥T}·\|fc−obs\|` — see SCIENCE.md / `docs/TWMAE_HEDGING.md`. |
| Threshold-weighted RMSE | `twRMSE` | Same chaining construction as twMAE with the squared error; targets the mean rather than the median. |
| Bias | `bias` | Mean forecast − observation (all cases) |
| Mean Absolute Error | `mae` | MAE over all cases |
| Root Mean Square Error | `rmse` | RMSE over all cases |
| Pearson Correlation | `correlation` | Pearson correlation coefficient between forecast and observation |
| SEEPS | `SEEPS` | **tp24 only** (skipped with a note for other variables). Stable Equitable Error in Probability Space (Rodwell et al. 2010), ECMWF's headline precipitation score; dry/light/heavy categories, lower = better, ≈1 for a no-skill forecast. Computed over **all** cases (not threshold-masked). By default the climatology of each station comes from the verified observations; `scores.seeps: {climatology: local_obs_climatology}` uses the precipitation climatology files (options as in `threshold.local_obs_climatology`). Stations with dry probability outside [0.1, 0.85] are dropped. |

> **SEDI/EDI frequency-bias caveat.** EDI and SEDI are base-rate independent *only* when the
> forecast frequency bias ≈ 1. The forecasts in this tool are **not bias-corrected**, so a
> SEDI/EDI difference between two models reflects both their discrimination and their frequency
> bias — read it as a joint statement and cross-check the base-rate columns. SEDI/EDI are
> undefined (reported as blank/`NaN`) in the degenerate case where a cell has no misses or no
> false alarms; this does not occur for the large cells of a normal scorecard run. Example config
> block:
>
> ```yaml
> scores:
>   deterministic: ["SEDI", "EDI", "ETS", "PSS", "twMAE", "twRMSE", "bias"]
> ```

Requesting `twMAE` automatically adds six extra columns per condition, decomposing the score into
its hit / miss / false-alarm contributions (these three sum exactly to `twMAE`):

| Column | Meaning |
|--------|---------|
| `twMAE_hits` | Share of total twMAE from hits = (n_hits / N) × mean\|fc − obs\| on hits |
| `twMAE_misses` | Share of total twMAE from misses = (n_misses / N) × mean(obs − T) on misses |
| `twMAE_FA` | Share of total twMAE from false alarms = (n_FA / N) × mean(fc − T) on false alarms |
| `twMAE_hit_mae` | Per-case accuracy on hits only: mean\|fc − obs\|, **not** weighted by how often hits occur |
| `twMAE_miss_severity` | Per-case severity of missed events: mean(obs − T) among misses |
| `twMAE_fa_severity` | Per-case severity of false alarms: mean(fc − T) among false alarms |

The `_hits`/`_misses`/`_FA` fields are "budget shares" (affected by both event frequency and
per-case error); the `_hit_mae`/`_miss_severity`/`_fa_severity` fields isolate per-case accuracy
from frequency and are usually more informative for comparing two models' error character.

### Ensemble scores

| Score | Config key | Description |
|-------|-----------|-------------|
| Fair CRPS | `fCRPS` | Bias-corrected CRPS; lower = better |
| Threshold-weighted CRPS | `twCRPS` | CRPS with chaining function focused on extremes |
| Brier Score | `Brier` | **Fair** probability score for the binary extreme event: (p̂ − o)² − p̂(1 − p̂)/(M − 1), so ensembles of different size are comparable |
| Brier Skill Score | `BSS` | `1 − mean BS_fc / mean (p_clim − o)²` (Quaver definition): the reference forecast is the climatological probability of the event, p_clim = 1 − p/100 for a threshold at percentile p (0.01 for p99). 1 = perfect, 0 = no better than climatology. See *Skill-score references* below |
| CRPS Skill Score | `CRPSS` | `1 − mean CRPS_fc / mean CRPS_clim` (Quaver definition): the reference is the station's climatological distribution for the valid month (percentiles q1–q99 of the observation-climatology file), scored on the same cases. 1 = perfect, 0 = no better than climatology. See *Skill-score references* below |
| Brier reliability | `reliability` | Reliability term of the Brier-score decomposition (Murphy 1973) for P(crossing T), 10 probability bins; 0 = perfectly reliable, lower = better. A pure calibration measure |
| TW Quantile Score (mean) | `tw_quantile_score` | Mean twQS over the configured α levels; the bootstrap significance tests this same mean |
| TW Quantile Score — level | `tw_quantile_score_q095` etc. | twQS at one α level, added automatically when `tw_quantile_score` is requested (see below) |
| Extreme Spread/Skill Ratio | `extreme_spread_skill_ratio` | Size-corrected √((M+1)/M) · √(mean unbiased variance) / RMSE of the ensemble mean (1 = perfect for any M), **always** restricted to cases where obs crosses the threshold (unconditional on the `extreme_only_basic_scores` flag below). Selecting on the observed outcome picks cases with large ensemble-mean errors, so a perfectly reliable ensemble scores below 1 (≈ 0.59 for 50 members and a p99 threshold in a synthetic test). Compare models with each other, not with 1 |
| Ensemble Mean Bias | `ens_mean_bias` | Mean(ensemble mean − obs) |
| Ensemble Mean MAE | `ens_mean_mae` | MAE of the ensemble mean vs obs |
| Ensemble Mean RMSE | `ens_mean_rmse` | RMSE of the ensemble mean vs obs — the standard "skill" side of the spread–skill relationship (not size-corrected) |
| Ensemble Mean RMSE, size-corrected | `ens_mean_rmse_fair` | √(MSE − s²/M): the ensemble-mean error expected for an infinite ensemble (Leutbecher & Palmer 2008); use it to compare ensembles of different size |
| Spread/Skill Ratio | `spread_skill_ratio` | √((M+1)/M) · `ens_spread` / `ens_mean_rmse` on the same cases (all cases): 1 = perfect for any M, < 1 under-, > 1 over-dispersive |
| Ensemble Spread | `ens_spread` | √(mean over cases of the unbiased member variance, ÷(M−1)) — the standard spread–skill definition, directly comparable with `ens_mean_rmse` |

**Skill-score references (BSS, CRPSS).** Both follow Quaver: `SS = 1 − mean(score_fc) /
mean(score_ref)`, where the reference is a climatological forecast scored on the same cases.

- Quaver's default climatology is the ERA5 daily climate (MARS `class=ea`, `stream=dacl`). It
  contains only instantaneous 6-hourly 2t, 2d, 10u/10v, 10si, msl and tcc (percentiles 1, 2, 5,
  10 … 95, 98, 99), with no tp, no daily max/min and no daily means. It cannot describe the
  daily values scored here (tp24, mx2t, mn2t, mx10ff, daily-mean 2t/10ff).
- The reference therefore comes from the same station observation climatology as the
  thresholds (`local_obs_climatology` files, same nearest-station match, valid-month file):
  - **CRPSS:** CRPS of the distribution given by the percentiles q1–q99 (plain CRPS, as the
    percentiles describe a distribution rather than sample it). Cases whose station has no
    climatology match are left out of both numerator and denominator.
  - **BSS:** the climatological event probability 1 − p/100 (`above`) or p/100 (`below`),
    i.e. `BS_ref = mean((0.01 − o)²)` for p99 events — the same form as Quaver, where the event
    is defined on the reference climatology.
- BSS is threshold-dependent, so its reference has to belong to the climatology that defines
  the event. CRPSS is not (CRPS covers the whole distribution); it uses the same files for
  consistency and because ERA5 lacks these variables.
- Fallbacks: with `fixed` thresholds the BSS reference is the sample event frequency
  (`p_c(1 − p_c)`); with methods other than `local_obs_climatology` the CRPSS reference is the
  pooled observations of the cell, which ignores between-station differences and gives higher
  CRPSS.
- Significance for BSS and CRPSS bootstraps the ratio of per-case means (date blocks), so the
  tested difference equals the reported one.

**Fair and unbiased ensemble scores (finite-ensemble corrections).** With small ensembles (e.g. 8
members) the plain estimators are biased, so the tool uses:

- `fCRPS`, `twCRPS`: **fair** CRPS (Ferro 2014) — the pairwise term uses M(M−1); the bootstrap and the
  hit/miss/FA and accuracy/spread decompositions use the same fair form.
- `Brier` (and therefore `BSS`): **fair** Brier score (p̂ − o)² − p̂(1 − p̂)/(M − 1) for both fixed and
  per-station thresholds.
- `ens_spread`: √(mean over cases of the **unbiased** member variance, ÷(M−1)) — the standard
  spread–skill definition (Leutbecher 2009, ECMWF; Fortin et al. 2014), directly comparable with
  `ens_mean_rmse`. For a perfectly calibrated M-member ensemble, RMSE ≈ √((M+1)/M) · spread.
- `ens_mean_rmse` (the skill/accuracy side) is the plain RMSE of the ensemble mean, as in ECMWF
  spread–error plots; its expected square is (1 + 1/M)σ², so it is inflated for small ensembles.
  `ens_mean_rmse_fair` = √(MSE − s²/M) removes that, for comparisons across ensemble sizes.
- `spread_skill_ratio` (all cases) and `extreme_spread_skill_ratio` (cases where the observation
  reaches T): **size-corrected** √((M+1)/M) · spread / RMSE, so a statistically consistent ensemble
  scores 1 for any M on `spread_skill_ratio` (all backends). `extreme_spread_skill_ratio` stays
  below 1 even for a consistent ensemble because the cases are selected on the observation.
- `twCRPS_spread`: the fair dispersion term of twCRPS (members chained at T), not a standard deviation.

`reliability` remains the reliability term of the plain Brier decomposition (a calibration diagnostic).

`ens_mean_bias`/`ens_mean_mae`/`ens_mean_rmse`/`ens_spread` are **always computed automatically**
for ensemble mode — they don't need to be (and can't be) listed under `scores.ensemble`.

By default these four scores (and only these four — `extreme_spread_skill_ratio` is always
tail-conditioned regardless) are computed over **all** samples, not just the extreme tail. To
restrict them to cases where the observation crosses the threshold (conditional verification),
set:

```yaml
scores:
  ensemble: [...]
  extreme_only_basic_scores: true   # default false = computed over all samples
```

#### Count-based hit / miss / false-alarm fractions (no magnitude)

`count_hits_pct`, `count_misses_pct`, `count_FA_pct` are **always computed automatically** for
ensemble mode (like `ens_mean_bias` etc. — no config change needed). They answer "how many cases
fall in each category?", with **zero magnitude weighting** — the exact complement of the
magnitude-weighted `twCRPS_hits`/`twCRPS_misses`/`twCRPS_FA` decomposition above. The ensemble
**mean** is used as the single representative forecast value (same basis as `ens_mean_bias`) to
get a binary "extreme predicted?" decision, compared against the binary observed outcome:

| Column | Meaning |
|--------|---------|
| `count_hits_pct` | % of all cases where obs crossed T **and** the ensemble mean also crossed T |
| `count_misses_pct` | % of all cases where obs crossed T but the ensemble mean did **not** |
| `count_FA_pct` | % of all cases where the ensemble mean crossed T but obs did **not** |

These three (plus the unreported correct-negative %) sum to 100% of the sample. Comparing them
against `twCRPS_hits`/`twCRPS_misses`/`twCRPS_FA` on the same condition tells you whether a
magnitude-weighted difference is driven by *how often* each category occurs or by *how large*
the error is when it occurs — e.g. for tp24 heavy precip, miss *counts* are usually a small
fraction of the sample, yet `twCRPS_misses` still dominates the twCRPS budget because each missed
extreme carries a very large chained-CRPS cost.

#### twCRPS decomposition

Requesting `twCRPS` automatically adds five extra columns per condition, decomposing the score
in two complementary ways (the probabilistic analogue of the deterministic `twMAE` breakdown).
Because the forecast is a distribution rather than a single value, the split uses the ensemble
CDF `F` and the integral form `twCRPS = ∫_T^∞ [F(z) − 1{y ≤ z}]² dz`.

**Hit / miss / false-alarm contributions** (these three sum exactly to `twCRPS`):

| Column | Meaning |
|--------|---------|
| `twCRPS_misses` | Underforecast of observed extremes: ensemble probability mass sitting **below** a real extreme (obs ≥ T), i.e. the ensemble is too weak. Contribution `∫_T^y F(z)² dz`. |
| `twCRPS_hits` | Residual cost at observed extremes from ensemble mass **above** the observation (event captured, upper distribution imperfect). Contribution `∫_y^∞ (1−F(z))² dz` for obs ≥ T. |
| `twCRPS_FA` | False alarms: ensemble tail probability beyond the threshold when **no** extreme occurred (obs < T). Contribution `∫_T^∞ (1−F(z))² dz`. |

**Accuracy / spread split** (kernel form of the fair CRPS, `twCRPS = accuracy − spread`):

| Column | Meaning |
|--------|---------|
| `twCRPS_accuracy` | Ensemble-mean placement term `mean_m \|v(x_m) − v(y)\|` with chaining `v(u)=max(u,T)`; lower = better. |
| `twCRPS_spread` | Fair dispersion term `(1/(2M(M−1))) ΣΣ \|v(x_m) − v(x_m')\|`. A larger spread term **lowers** twCRPS, so on heatmaps it is coloured like `ens_spread` (higher → better for the typically under-dispersive NWP case). |

The hit/miss/FA columns isolate *where* a model's tail error comes from (under-prediction of real
extremes vs false alarms); the accuracy/spread columns show *whether* a twCRPS difference is
driven by ensemble-mean placement or by dispersion. All five are computed for both per-station
(`local_obs_climatology`) and scalar thresholds and are plotted automatically as heatmaps.

On the `twCRPS_hits`/`twCRPS_misses`/`twCRPS_FA` heatmaps, each cell shows an extra small teal
annotation in the top-left corner: that component's **% share of the total twCRPS** for that
cell (the three shares sum to 100%). This makes the dominant failure mode visible on a single
heatmap — for heavy-tailed variables like `tp24`, `twCRPS_misses` typically carries ~90%+ of the
budget (under-dispersive ensembles rarely overshoot genuine extremes), so `twCRPS` differences
between models mostly track `twCRPS_misses`, while `twCRPS_hits`/`twCRPS_FA` differences are much
smaller in absolute terms even if their own % colour looks large.

#### Threshold-weighted Quantile Score levels

`twQS_α = ρ_α(v(y) − v(q̂_α))`, with the pinball loss `ρ_α(u) = u·(α − 1{u<0})`, the chaining
function `v(x) = max(x, T)` for `above` (`min(x, T)` for `below`) and `q̂_α` the α-quantile of the
day's ensemble (linear interpolation between sorted members). Two different quantities enter:

- **T** is the station climatological percentile from the observation climatology files
  (`q0`…`q100`, integer percentiles only). It is read from an existing column, never
  extrapolated; all configs use p1, p5, p95, p98 or p99.
- **α** is a level of the **forecast** distribution, not a climatological percentile.

Default levels (`_TW_QS_ALPHAS` in `src/ens_scores.py`):

| Event type | α levels | Columns |
|------------|----------|---------|
| `above` (warm, wet, windy) | 0.90, 0.95, 0.98 | `tw_quantile_score_q090`, `_q095`, `_q098` |
| `below` (cold) | 0.10, 0.05, 0.02 | `tw_quantile_score_q010`, `_q005`, `_q002` |

The per-level columns are produced automatically when `tw_quantile_score` is requested; the
levels always follow `scores.tw_qs_alphas` (or the default), and per-level names listed in a
config are ignored. Override per config with:

```yaml
scores:
  tw_qs_alphas:
    above: [0.90, 0.95, 0.98]
    below: [0.10, 0.05, 0.02]
```

**Why the levels stop at 0.98.** With M members the empirical ensemble quantile is resolved
only up to about α = M/(M+1) (0.98 for 50 members). Higher levels (0.99, 0.995, 0.999) all lie between
the two largest of 50 members, so they are nearly the same statistic, the ensemble maximum (on average
q̂_0.999 − q̂_0.99 ≈ 0.15 K for mx2t). There twQS measures mainly how far the observation exceeds the whole
ensemble (96–99 % of the score comes from under-forecasts, since over-forecasts are weighted by
1 − α), and it depends on the ensemble size: a perfect 50-member ensemble scores about 3× worse at
α = 0.999 than its own true quantile.

**Relation to twCRPS.** `twCRPS = 2 ∫₀¹ twQS_α dα` (exact for the standard CRPS; the fair
CRPS used here differs by ~1 %). twCRPS integrates every level α, and for mx2t (p99, 50
members) about 90 % of it comes from α < 0.9 and only ~1 % from α ≥ 0.98. twQS at fixed α is
one slice of that integrand, so the two scores can change by very different amounts (e.g.
−69 % for twQS at levels of 0.99 and above vs −26 % for twCRPS in the same cell) without either being
wrong. Use `diagnostics/ensemble/diagnose_ens_extremes.py` (panel 3) to see twQS over all α.

**Comparing ensembles of different size.** The quantile estimate near the tail depends on M,
so twQS comparisons are cleanest for ensembles with the same number of members.

Column-name format: multiples of 0.01 use the 3-digit code (`q090`, `q002`); finer levels use a
4-digit code (`q0995`, `q0001`).

---

## 9. Filters and Quality Control

### Season

Rows are filtered by the month of the **initialisation date** (`data['date']`), not the valid date. A Day-7 forecast issued in late November therefore falls in SON, even though its valid time is in early December.

| Season | Init-date months |
|--------|------------------|
| DJF | Dec, Jan, Feb |
| MAM | Mar, Apr, May |
| JJA | Jun, Jul, Aug |
| SON | Sep, Oct, Nov |
| ASO | Aug, Sep, Oct |

Other groups of months can be given by their initials (`"JJAS"`) or as lists of month numbers (`[[8, 9, 10, 11]]`).

### Orography (terrain complexity)

Classified by `sdfor` — the **sub-grid standard deviation of orography** (in metres). This field is interpolated from the `sdfor_path` GRIB file to station locations during extraction.

| Class | sdfor range | Terrain |
|-------|------------|---------|
| `flat` | 0–40 m | Plains, low-lying coastal areas |
| `hilly` | 40–120 m | Rolling hills, gentle slopes |
| `complex` | 120–3000 m | Alpine, mountainous terrain |

### Coastal station removal

Stations with `lsm ≤ coastal_lsm_threshold` (default 0.9) are considered coastal and removed. One land-sea mask is
used for both models, so both are verified at the same stations.

### Region (`filter.area`)

`extract_points.area` limits the **extraction**. `filter.area` selects a region of the extracted data, so that one
extraction can be scored for several regions. It must be inside the extraction area; otherwise the run stops.
An area can be:

- a name of the table (`src/areas.py`),
- a box `[North, West, South, East]` in degrees, with longitudes from −180 to 180,
- for `filter.area` only, a combination: `{include: [europe, asia], exclude: [[45, 5, 40, 20]]}`.

| Named area | Box [N, W, S, E] |
|------------|------------------|
| `europe` | 68, −15, 27, 50 |
| `france` | 51.5, −5.5, 42, 8.5 |
| `nh_extratropics` | 90, −180, 20, 180 |
| `tropics` | 20, −180, −20, 180 |
| `nh_extratropics_tropics` | 90, −180, −20, 180 |
| `north_america` | 85, −158, 10, −50 |
| `asia` | 75, 50, 10, 150 |

Example: extract with `extract_points.area: nh_extratropics_tropics`, then score two configurations with the same
`extract_points` block and `filter.area: nh_extratropics` (with terrain classes) and
`filter.area: tropics` (`orography_type: null`). `scripts/plot_combined_regions.py`
draws both as one scorecard (§13). Note that tropical regions have far fewer stations with a usable
20-year obs climatology, so `local_obs_climatology` thresholds rest on a thinner sample there.

### Quality control

Values outside physical limits (missing-value codes, sensor errors) are removed. A case is removed for both models.

| Variables | Limits (default) | Options | Checked |
|---|---|---|---|
| `2t`, `mx2t`, `mn2t` | −60 to 60 °C | `min_valid_temperature`, `max_valid_temperature` | observations and forecasts |
| `10ff`, `mx10ff` | 0 to 70 m/s | `min_valid_wind_speed`, `max_valid_wind_speed` | observations and forecasts |
| `tp24` | ≥ 0, no upper limit | `max_valid_precipitation` | observations |

The limit of the wind speed is a compromise. Observed values above 70 m/s are nearly always errors (in one year of
6-hourly observations in Europe there were 532, while no forecast exceeded 32 m/s) and a few of them change the
squared errors of the tail. Some errors remain below the limit: in the same data there were 330 values between 50 and
70 m/s, also with weak winds in the forecasts. A lower limit, such as 50 m/s, removes them where winds of that
strength do not occur. No statistical outlier test is made, because it would remove the real extremes that
are verified.

---

## 10. Output Files and Directory Structure

```
/path/to/results/my_experiment/
├── scores_by_leadtime_2t_DJF_flat.csv        ← scores of each forecast day, with their significance
├── overall_scores_2t_DJF_flat.csv            ← means over the forecast days
├── settings_2t_DJF_flat.json                 ← settings that produced these scores
├── ...                                       ← the same three files for each season and terrain class
├── observation_counts_2t.csv                 ← number of cases of each condition and forecast day
├── heatmap_smooth_twMAE_2t_modelA_vs_modelB_all_conditions.png   ← one scorecard per score
├── heatmap_smooth_panel_2t_modelA_vs_modelB_all_conditions.png   ← four scores (ensemble mode)
└── line_plots/
```

The names of the figures are explained in [Step 9](#step-9--plot). The names of the score files contain the threshold for
the methods `fixed` (`_30mm`) and `dataset_climatology` (`_99th`).

### CSV format

`scores_by_leadtime_*.csv` has one row per forecast day:

| Column | Content |
|---|---|
| `forecast_day`, `step_range`, `lead_time` | forecast day and its steps |
| `threshold` | threshold (mean over the cases when it varies) |
| `n_samples`, `n_exceedances` | number of cases and of observed events |
| `<score>_fc1`, `<score>_fc2` | score of model 1 and model 2 |
| `<score>_diff` | difference, model 2 − model 1 |
| `<score>_diff_ci_low`, `<score>_diff_ci_high` | confidence interval of the difference (with bootstrap) |
| `<score>_is_significant` | the interval does not contain zero |

`{score}_diff` in the CSV is a plain **absolute** difference: `fc2 − fc1` (model2 minus model1),
for every score including twMAE/twRMSE — it is not a percentage.

The **heatmap color/annotation** shown in the PNGs is computed separately at plot time (not
stored in the CSV) and is a percentage, whose definition depends on the score type. Blue always means that
model 2 is better:

- Error-type scores (`twMAE`, `twRMSE`, `mae`, `rmse`, `SEEPS`, the twMAE decomposition columns,
  `CRPS`, `twCRPS`, the `twCRPS_hits`/`_misses`/`_FA`/`_accuracy` decomposition columns,
  `count_misses_pct`, `count_FA_pct`, `tw_quantile_score`, `diagonal_score`, `ens_mean_mae`,
  `ens_mean_rmse`) and bounded error scores with perfect = 0 (`Brier`, `reliability`, `FAR`):
  `pct_diff = (fc2 − fc1) / fc1 × 100`.
  Lower is better, so **negative = model2 (fc2) better, shown blue; positive = model1 (fc1)
  better, shown red.**
- Signed, zero-crossing scores (`bias`, `ens_mean_bias`): a relative % of a quantity whose target
  is 0 is meaningless (it explodes near zero bias and flips sign when fc1 < 0), so these show the
  **reduction in |bias|**: `pct_diff = (|fc1| − |fc2|) / max(|fc1|, |fc2|) × 100`, bounded to
  ±100. **Positive = model2 has the smaller |bias|, shown blue.**
- Spread–skill ratios (`spread_skill_ratio`, `extreme_spread_skill_ratio`), perfect = 1: shown as
  **closeness to 1**, the same transform applied to (ratio − 1). **Positive = model2 is closer to
  1, shown blue** — so too much spread is not rewarded. For `extreme_spread_skill_ratio` the
  value expected from a reliable ensemble is below 1 (selection on the observation), so "closer
  to 1" can also reward an ensemble that is over-dispersive in the tail.
- "Higher-is-better" scores without a perfect value of 1 (`ens_spread`,
  `twCRPS_spread`, `count_hits_pct`):
  `pct_diff = (fc2 − fc1) / fc1 × 100`, **positive = model2 better, shown blue.**
- Skill scores with perfect = 1 (`ETS`, `PSS`, `SEDI`, `EDI`, `POD`, `BSS`, `CRPSS`,
  `correlation`): `pct_diff = (fc2 − fc1) / (1 − fc1) × 100` (normalised by the remaining
  headroom to a perfect score). **Positive = model2 (fc2) better, shown blue; negative =
  model1 (fc1) better, shown red.**

---

## 11. Ensemble Mode

Set `mode: "ensemble"`. The forecast days are given as in the deterministic mode (`forecast_days` and
`lead_time_frequency`) or as a list of `steps`. All the pipeline steps, filters and threshold methods
are the same, except `model_percentile`, which is only deterministic. The CAMS and harp sources are only
deterministic too.

```yaml
mode: "ensemble"
steps: [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]

ensemble:
  n_members: 50           # number of perturbed members
  include_control: true   # use the control forecast as an additional member (member 0)
```

### Comparing ensembles of different sizes / missing control members

Model 1 and model 2 do **not** need the same number of members. All ensemble
scores (twCRPS, Brier, ens_mean_bias, etc.) are computed from all the members of each
model, so e.g. a 51-member ensemble (control + 50 perturbed) can be compared directly
against a 50-member one (perturbed only, no archived control) — nothing
needs to be padded or truncated to match. Give the number of members of a model with
`read_data.forecast_modelN.n_members` when it differs from `ensemble.n_members`, or with `number: "1/to/8"` in
its `mars` or `quaver` block. All the members must be in the forecasts of every date and step: a date with
fewer members is an error, because the scores of a date would come from another ensemble.

For ensembles made only of perturbed members (e.g. an 8-member `rd` experiment with no control
anywhere), the simplest setup is `ensemble: {n_members: 8, include_control: false}` with
`number: "1/to/8"` for both models — no control is requested at all.

When only one of the models has no control forecast (common for research experiments), say it in the block of
its source (`local_grib`, `mars` or `quaver`) with `control_source`. A control that is expected and not found is an
error:

```yaml
read_data:
  forecast_model2:
    name: "j1l9_ens"
    source: "mars"
    mars:
      class: rd
      expver: "j1l9"
      # ... other mars keys ...
      control_source:
        mode: "omit"        # this model has no control forecast
```

With the sources `mars` and `quaver`, the deterministic run of **another experiment** can be used as control:

```yaml
      control_source:
        mode: "external"
        class: rd            # MARS identity of the substitute control run
        expver: "j1l8"        # (required: class + expver)
        type: fc              # optional, default "fc"
        stream: oper           # optional
        # model / grid / database: optional, inherited from this model's own
        # mars/quaver block if not given here
```

The default, `mode: "own"`, takes the control from the same experiment as the perturbed members.

### Differences in the calculation

- The lapse-rate correction is applied to **each member** during the extraction.
- The data are read one forecast day at a time, to limit the memory.
- Memory and run time depend on the number of members; see [COMPUTING.md](COMPUTING.md).
- Extraction can be divided into several jobs: see *Chunked extraction* in [§15](#15-batch-submission-on-ecmwf-hpc).

---

## 12. Obs Climatology Builder

The `local_obs_climatology` threshold method requires pre-built climatology files.

> **ECMWF users**: pre-built files for Europe (2t, tp, 10ff, 2005–2024) are
> already included in the repository under `obs_clim_local/`. You only need
> to run the builder if you want a different parameter, period, or domain.
>
> **External users**: the obs climatology builder (`obs_clim_local/obsclim.py`)
> retrieves observations from the STVL ECMWF internal database and will not
> work outside ECMWF. For external workflows, use `dataset_climatology` as
> the threshold method — it computes the percentile directly from the
> observations in your verification dataset without any external files.

### Standard Europe climatology (`obs_clim_local/`)

Builds **monthly** per-station percentile files for 2t, tp, and 10ff over a configurable multi-year period from STVL synop/hdobs data.

```bash
# Edit obs_clim_local/obsclim.py to set:
#   param      = '2t'  # or 'tp', '10si'
#   fyear      = 2005
#   lyear      = 2024
#   crit       = 0.65  # minimum availability fraction

# Submit as SLURM job:
sbatch obs_clim_local/run.sh
```

Output files are named:
```
clim_2t_1_01_20years_2005_2024_65   # month=01, 20 years, 65% availability
clim_2t_1_02_20years_2005_2024_65   # month=02
...
clim_2t_1_12_20years_2005_2024_65   # month=12
```

### Italy tp annual climatology (`obs_clim_local_Italy/`)

Builds a **whole-year** (non-seasonal) tp climatology for stations within Italy (lat 36–47°N, lon 6–19°E). All 12 monthly output files are identical (same annual pool).

```bash
sbatch obs_clim_local_Italy/run.sh
```

---

## 13. Diagnostic and Analysis Tools

### `diagnostics/deterministic/diagnose_extremes.py` — Comprehensive single-condition diagnostics

Produces **9 diagnostic figures** for a specific (day, season, orography, threshold) combination, numbered in reading order (`1_…` to `9_…`). Reads from the extracted parquet files; the main pipeline must have completed through Step 3 first. Thresholds are per station (`local_obs_climatology`), with the filters, daily values and event definition (`≥`/`≤`) of the pipeline, so the counts and twMAE match the scorecard CSV.

```bash
python diagnostics/deterministic/diagnose_extremes.py \
  --config configs/deterministic/config_2t_local_p1obsclim.yaml \
  --day 3 --threshold-pct 1 --season DJF --orog complex

# Or with a fixed threshold value:
python diagnostics/deterministic/diagnose_extremes.py \
  --config configs/deterministic/config_tp24_local_p99obs.yaml \
  --day 3 --threshold-value 30.0 --season JJA --orog flat

# Submit as SLURM job:
scripts/submit_diagnose_job.sh --config configs/deterministic/config_2t_local_p1obsclim.yaml \
  --day 3 --threshold-pct 1 --season DJF --orog complex
```

`--season` and `--orog` default to all; `--no-curves` skips figure 1.

**Figures generated:**

| # | File prefix | Content |
|---|-------------|---------|
| 1 | `1_score_curves` | ETS, PSS, SEDI, twMAE vs threshold percentile for all conditions (`--curve-pcts`, `--curve-scores`, `--curve-seasons`) |
| 2 | `2_skill_scores` | POD, FAR, CSI, ETS, PSS for both models (per-station thresholds) |
| 3 | `3_empirical_dist` | Observed and forecast distributions in exceedance space (value − station T); log axis for tp24/10ff |
| 4 | `4_contingency` | 2×2 contingency tables with counts |
| 5 | `5_twmae_decomposition` | twMAE split into hits / misses / false alarms (cost and count). Miss cost = obs beyond T; false-alarm cost = fc beyond T (`fc − T` above, `T − fc` below) |
| 6 | `6_conditional_bias_noise` | Systematic vs random error on extreme cases; titles and text adapt to `above`/`below` |
| 7 | `7_conditional_bias_decomposed` | Conditional bias split into real events (obs beyond T) and false alarms, so the two opposite-signed error sources are not averaged together |
| 8 | `8_twmae_skill_score` | twMAE skill relative to an observation-based reference, across the threshold sweep |
| 9 | `9_summary_scorecard` | All components, % change `(model2 − model1)/|model1|`, and an auto-generated narrative |

Further figures are kept as functions but not drawn by default; their files start with `opt_`: threshold evolution, frequency bias, Q-Q plots, extreme-intensity scatter, miss/FA severity, count evolution and conditional errors.

Output goes to `{save.output_directory}/day{N}_pct{P}_{SEASON}_{OROG}/`.

### `diagnostics/deterministic/diagnose_det_extremes_simple.py` — Quick deterministic diagnostic

A lightweight 3-row figure for a fast visual check; does not require the full score CSV.

```bash
python diagnostics/deterministic/diagnose_det_extremes_simple.py \
  --config configs/deterministic/config_2t_local_p99obsclim_aifs_ifs_single.yaml \
  --orog flat --days 1 3 --season JJA
```

**Rows produced:**
- **Row 1** — KDE of `(fc − T)` and `(obs − T)` for both models when obs exceeded T (0 = exactly at threshold; left = missed extreme).
- **Row 2** — Box plots of `(fc − obs)` error during extreme events (0 = perfect).
- **Row 3** — Stacked bar chart of hits / misses / false alarms, consistent with the heatmap CSV.

Pools data across the requested forecast days. Output PNG saved to `{save.output_directory}/`.

### `diagnostics/ensemble/diagnose_ens_extremes.py` — Comprehensive ensemble diagnostics (twCRPS vs quantile score)

Probabilistic counterpart of `diagnostics/deterministic/diagnose_extremes.py`. Built specifically to explain **why the threshold-weighted CRPS (`twCRPS`) and the threshold-weighted quantile score (`tw_quantile_score`) can rank two ensembles differently**. It uses the ensemble scoring path of the pipeline (filters → daily values → threshold → `ens_scores.calculate_ensemble_scores`), so every number matches the heatmap CSV for the corresponding `(season, orography, forecast_day)` cell. The multi-GB per-day parquet is read in chunks to stay within memory.

```bash
python diagnostics/ensemble/diagnose_ens_extremes.py \
  --config configs/ensemble/config_2t_ens_local_p99obsclim_aifsvsifs.yaml \
  --day 5 --season JJA --orog flat
```

Arguments: `--config` (required), `--day` (default 5), `--season` (default: all months), `--orog` (`flat`/`hilly`/`complex`, default `flat`), `--output-dir` (default `case_study_output/ens_diagnostics/<config stem>`). The `event_type` (warm/cold) and the twQS levels are taken from the config.

**Why twCRPS and the quantile score can disagree even though both use the same tail:**
`twCRPS = 2·∫₀¹ twQS(α) dα` (Gneiting & Ranjan, 2011): twCRPS integrates the pinball loss over
*every* quantile level, while `tw_quantile_score` is the mean of 3 discrete levels (α =
0.90/0.95/0.98 above, 0.10/0.05/0.02 below by default — see "Threshold-weighted Quantile Score
levels"). If one model is better over most of the α axis and the other near the reported
levels, the `twQS(α)` curves cross and the two scores pick different winners. Large differences
between the two are expected when the reported levels sit near the top of the ensemble, where
twQS mainly measures how often and by how much the observation exceeds all members.

**Figure 1 — `ens_score_attribution_*.png`** (six panels):
1. Forecast vs observed CDF in the tail — shows exactly what `twCRPS = ∫[F(z)−1{obs≤z}]²dz` integrates over (shaded region, z ≥ T).
2. Quantile-coverage curve — is each tail quantile `q̂_α` calibrated (curve below the 1:1 line at α → that quantile is forecast too low)?
3. `twQS(α)` swept across most of the [0,1] quantile axis (α∈[0.5,0.999] for warm / [0.001,0.5] for cold), with the 3 reported levels marked; beyond α ≈ M/(M+1) the ensemble quantile is just the largest (smallest) member — the shared quantity behind both scores. `twCRPS = 2·∫₀¹twQS(α)dα` holds over the *full* [0,1] domain; the plotted partial-domain area is an illustrative check only (the boxed numbers state whether its winner agrees with the exact twCRPS). A disagreement between twCRPS and twQS means the two models' `twQS(α)` curves cross somewhere in α.
4. twCRPS split by daily outcome at the threshold (hit / miss / false alarm; edge colour = model).
5. Head-to-head `%` difference, one row per score (twCRPS, twQS mean, twQS at each level) — a sign flip down the list means the scores disagree.
6. Auto-generated attribution summary: states the `twCRPS = 2·∫twQS dα` identity, the winner of each score, the coverage read-out, the extreme spread-skill ratio (compare the two models; < 1 is expected even for a reliable ensemble because cases are selected on the observation), and bootstrap-significant differences.

**Figure 2 — `ens_calibration_*.png`** (three panels): rank (Talagrand) histogram (U-shape → under-dispersive), spread–skill diagram (spread defined as in `spread_skill_ratio`, i.e. √((M+1)/M · mean unbiased variance), binned by spread; above 1:1 → under-dispersive/over-confident), and reliability diagram for `P(exceed T)` annotated with BSS.

The tool applies the same filters, daily values and thresholds as the pipeline, so its scores match the heatmap CSV. For a ~300 000-case cell with 50 members it needs ~3 minutes and up to ~96 GB of memory; submit it as a batch job (`.venv/bin/python`, which provides the `scores` package).

### `diagnostics/qq/plot_qq_extremes.py` — Q-Q plot (warm + cold + cold-zoom panels)

```bash
python diagnostics/qq/plot_qq_extremes.py \
  --config configs/deterministic/config_2t_local_p1obsclim.yaml \
  --day 3 --season DJF --orog complex
```

Three-panel figure:
- **Panel A**: Warm extremes (p90–p99.9), dots every 1%, × markers every 0.1%
- **Panel B**: Cold extremes overview (p0.1–p10), same marker scheme
- **Panel C**: Cold extremes zoom — connected line from p10 to p0.1, every 1% down to p1 then every 0.1%

### `diagnostics/qq/plot_qq.py` — General Q-Q plot

```bash
python diagnostics/qq/plot_qq.py --config configs/deterministic/config_tp24_precipitation.yaml \
  --season DJF MAM JJA SON --orog flat mid high
```

### `diagnostics/stations/plot_station_diagnostics.py` — Per-station spatial maps

Takes the **extracted points directory** as a positional argument (not a config file). Forecast mode (deterministic vs ensemble) is auto-detected from the parquet column names. Produces scatter maps on a European map with station dots coloured by bias, error, or threshold-exceedance class.

```bash
# Ensemble parquet in /extracted_points/2t_ens:
python diagnostics/stations/plot_station_diagnostics.py ./extracted_points/2t_ens \
  --threshold 30 --event-type above --variable 2t \
  --forecast-day 3 --model1-name ifs_ens --model2-name aifs_ens \
  --output-dir ./plots/station_diagnostics/2t_warm

# Deterministic:
python diagnostics/stations/plot_station_diagnostics.py ./extracted_points/2t \
  --threshold -5 --event-type below --variable 2t \
  --forecast-day 3 --model1-name ifs_oper --model2-name iekm \
  --output-dir ./plots/station_diagnostics/2t_cold
```

### `diagnostics/verification/plot_score_lines.py` — Score lines vs lead time and season

Re-plots the score line plots of Step 9 (see *What gets produced* in the plotting section) for a results directory that already exists, from its `scores_by_leadtime_*.csv` files. No recomputation and no extracted data are needed. The plotting code is in `src/line_plots.py`, shared with Step 9, so both give identical figures.

- `lines_vs_leadtime_<score>_<tag>`: score against forecast day; rows = terrain classes, columns = seasons.
- `lines_vs_season_<score>_<tag>`: score against season; rows = terrain classes, columns = selected forecast days (only when the results contain at least two seasons).

`<tag>` is the variable plus the threshold label of the file names (e.g. `10ff_12.0ms`); a directory holding several thresholds gives one set of figures per threshold. With `--config`, `filter.lead_times` and the `plot.line_plots` block of that config are applied as in the pipeline.

```bash
# Model names, variable, mode and area taken from the pipeline config
python diagnostics/verification/plot_score_lines.py \
  results/mx2t_ens_quaver_p99obsclim_aifsvsifs_fullyear \
  --config configs/ensemble/config_mx2t_ens_quaver_p99obsclim_aifsvsifs_fullyear.yaml

# Without a config: give the names explicitly; all scores
python diagnostics/verification/plot_score_lines.py results/<run> --names ifs aifs --scores all
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--config` | — | Pipeline YAML; supplies model names (`read_data.forecast_model1/2.name`), `variable`, `mode`, `filter.area` (title), `filter.lead_times` and `plot.line_plots` |
| `--variable` | from config / file names | Restrict to one variable when the directory holds several |
| `--names FC1 FC2` | `fc1 fc2` | Legend labels (override the config) |
| `--scores` | default list for the mode (as in Step 9) | Score names, or `all` for every score in the CSVs |
| `--season-days` | `1 3 5 7 10` (those available) | Columns of the score-vs-season figure |
| `--outdir` | `<results_dir>/line_plots` | Output directory |
| `--format`, `--dpi` | `png`, `150` | Figure format and resolution |

### `scripts/plot_combined_regions.py` — NH-orography + tropics in one scorecard

```bash
python scripts/plot_combined_regions.py <nh_config.yaml> <tropics_config.yaml> <output_dir>
```

Reads the `scores_by_leadtime` CSVs of an NH-extratropics run (orography split) and a tropics run
(unsplit) that share one extraction (§9, *Region*), and redraws every score as one heatmap with columns
NH FLAT | NH HILLY | NH COMPLEX | TROPICS through the normal plotting code (same colours, limits and
significance boxes).

### `scripts/plot_ocean_twcrps_panels.py` and `scripts/plot_ocean_ranking_summary.py` — multi-experiment views

```bash
python scripts/plot_ocean_twcrps_panels.py   [--score twCRPS|Brier|fCRPS|…] [output_dir]
python scripts/plot_ocean_ranking_summary.py [--score twCRPS|Brier|…]       [output_dir]
```

Written for the ocean-coupling ensemble study (Control vs Ocean A/B, GT, T; configs from
`scripts/make_ocean_ens_configs.py`), but the pattern generalises:
- **Panels**: one figure per variable with the four experiment scorecards side by side
  (NH FLAT | HILLY | COMPLEX | TROPICS × day 1–10), a fixed −30…+30 % colour bar, blue = experiment better
  than the reference, boxed = significant. Lower-is-better scores only.
- **Ranking summary**: (1) significantly better/worse cell counts, mean % change and mean rank per
  experiment; (2) mean % change per variable × experiment with the better/worse counts in each cell.
  Significance is always *vs the reference*; experiments are not tested against each other.

Default output: `plots/ocean_ens_FebAug2026/`.

### Case-study tools (`case_studies/`)

Two-step workflow for identifying and visualising specific dates where one model clearly outperforms the other. See [docs/CASE_STUDIES.md](CASE_STUDIES.md) for full details.

```bash
# Step 1 — rank all dates by model-performance gap:
python case_studies/find_case_studies.py \
  --config configs/deterministic/config_2t_local_p99obsclim_aifs_ifs_single.yaml \
  --days 3 5 7 --season JJA --top-n 20

# Step 2 — visualise the worst date:
python case_studies/plot_case_study.py \
  --config configs/deterministic/config_2t_local_p99obsclim_aifs_ifs_single.yaml \
  --date 20250718 --day 5 --season JJA
```

---

## 14. Observation Data Format — `.gpt` / Geopoints

Observation files must be in **Geopoints** format (file extension `.gpt` or
`.geo`). Geopoints is a plain-text format originally defined by Metview/ECMWF,
but it is straightforward to produce from any tabular observation dataset.

### File structure

One file for each **valid time**, with one row per station. The recommended layout has named columns, separated by
spaces or tabs:

```
#GEO
#FORMAT NCOLS
#COLUMNS
stnid latitude longitude level date time elevation value_0
#DATA
11035 48.2000 16.3667 0 20240101 0 198.0 269.65
03772 51.4667 -0.4500 0 20240101 0 25.0 275.25
```

| Column | Content | Needed |
|---|---|---|
| `latitude`, `longitude` | station position, decimal degrees | yes |
| `value_0` | observed value | yes |
| `elevation` | station height in m above sea level | for the lapse-rate correction of temperature |
| `stnid` | station identifier, without spaces | no; without it the position is used |
| `level`, `date`, `time` | not used by the tool; the valid time is that of the **file name** | no |

- **Units**: temperature in K or °C (recognised automatically), wind speed in m/s, 24 h precipitation in mm.
- `tp24` is the total of the 24 h that **end** at the valid time.
- Leave out the stations without a value (or give them the value `3e+38`).
- The traditional Geopoints layout without column names (`lat long level date time value`) is also
  accepted. Its `level` is taken as the height of the station.

### Names

`<variable>_obs_YYYYMMDDHH.geo`, where the variable is `2t` (also for `mx2t` and `mn2t`), `10ff` (also for `mx10ff`) or `tp24`,
for example `2t_obs_2024010106.geo`. All the files are in the folder `read_data.local_gpt.path`.

A forecast of day 1 with `lead_time_frequency: 6` that starts on 1 January 2024 needs the files of 1 January at 06, 12 and 18 UTC and
of 2 January at 00 UTC.

### Converting your observations

Example for a CSV file with the columns `station`, `lat`, `lon`, `elev`, `time` and `value`:

```python
import pandas as pd

variable = "2t"
df = pd.read_csv("my_obs.csv", dtype={"station": str}, parse_dates=["time"]).dropna(subset=["value"])

for time, group in df.groupby("time"):
    with open(f"{variable}_obs_{time:%Y%m%d%H}.geo", "w") as f:
        f.write("#GEO\n#FORMAT NCOLS\n#COLUMNS\n"
                "stnid latitude longitude level date time elevation value_0\n#DATA\n")
        for row in group.itertuples():
            f.write(f"{row.station} {row.lat:.4f} {row.lon:.4f} 0 {time:%Y%m%d} {time:%H%M} "
                    f"{row.elev:.1f} {row.value:.2f}\n")
```

### Where to obtain synoptic observations

- **SYNOP data** is exchanged under WMO agreements and is available from
  national meteorological services and global archives such as
  [NCEI ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)
  or [OGIMET](https://www.ogimet.com).
- At ECMWF, observations are available from STVL (the internal observation
  server) with `observation_source: "stvl"` or the backend `quaver_extract`.

---

## 15. Batch Submission on ECMWF HPC

### Submitting a job

```bash
cd /path/to/scorecards4extremes
sbatch scripts/submit_job.sh config_my_experiment.yaml
```

### Monitoring

```bash
squeue -u $USER                    # check queue status
tail -f scorecards_<JOBID>.out     # live output
tail -f scorecards_<JOBID>.err     # live errors
```

### Cancelling

```bash
scancel <JOBID>
```

### Restarting after wall-time kill

The pipeline supports **incremental restart** without re-doing already completed work:

- **Extraction**: the finished dates are kept in `_tmp/`. A run submitted again continues with the remaining ones.
- **Scoring** (`skip_scoring_if_exists: true`): the seasons and terrain classes with saved scores are not calculated again.

### Chunked extraction and automatic merge + scoring

The extraction works one date after another, so long periods are split into date chunks that run as
parallel jobs, then merged and scored automatically:

```bash
python scripts/chunk_extraction.py split configs/.../my_config.yaml --n-chunks 4 --submit
sbatch scripts/watch_and_score.sh configs/.../my_config.yaml 4 [extra_config.yaml ...]
```

- Chunk configs go to `configs/_chunks/<config name>/` (git-ignored), each with `extraction_only: true`
  and its own `<output_path>_chunkN`; `job_ids.txt` lists their jobs.
- `watch_and_score.sh` waits for the chunk jobs, resubmits incomplete chunks (they resume from their
  per-date `_tmp` cache), then submits one 128 GB job that merges the chunks
  (`chunk_extraction.py merge`) and scores the base config. The merge stops when a chunk or a day is missing, when two
  chunks have the same dates, or when they were made with different settings.
- **Extra configs** (optional arguments) are further scoring runs over the *same* merged extraction —
  e.g. a `filter.area: tropics` config next to an NH one. They are submitted with
  `--dependency=afterany:<merge+score job>` and `S4E_REQUIRE_EXTRACTED=1`.
- **`S4E_POST_SCRIPT=<batch script>`** (exported to the watcher) is submitted after all scoring jobs,
  e.g. a combined-region plot.
- **Guard:** with `S4E_REQUIRE_EXTRACTED=1`, `submit_job_quaver.sh` runs `scripts/check_extracted.py`
  first and refuses to start (exit 3, no auto-retry) if any expected `*_day<N>.parquet` is missing —
  otherwise `run.py` would silently re-extract from scratch.
- **A model whose archive changes during the period** (e.g. a research expver until some date, then the
  operational stream): write the chunk configs by hand so each chunk carries the right
  `read_data.forecast_modelN.quaver` identity and `unit_conversion_factor` (e.g. tp in m → ×1000 vs
  kg m⁻² → ×1), keeping the same model `name` so the chunks merge. Example:
  `configs/deterministic/config_*_aifsv2vsjbxy_FebAug2026*.yaml`.

> **Exit code 139 after "Extraction complete":** `quaver_extract` jobs often segfault while Python is
> shutting down, *after* writing all day files. SLURM then reports FAILED and `submit_job_quaver.sh`
> auto-resubmits; the resubmitted job finds the files and exits cleanly within a minute. Check the log
> for "extraction complete" before treating such a job as failed.

### Specialist submission scripts

| Script | Purpose | Resources |
|--------|---------|----------|
| `scripts/submit_job.sh` | Main pipeline (extract + score + plot) | 128 GB, 12 CPU, 48 h |
| `scripts/submit_job_quaver.sh` | Same, with the vtb/quaver environment; honours `S4E_MERGE_CHUNKS`, `S4E_REQUIRE_EXTRACTED`, auto-retry | 128 GB, 12 CPU, 48 h |
| `scripts/watch_and_score.sh` | Chunk watcher → merge + score (+ extra configs, `S4E_POST_SCRIPT`) | 1 GB, 1 CPU, 48 h |
| `scripts/submit_qq.sh` | Q-Q plot tool (`diagnostics/qq/plot_qq.py`) | 64 GB, 1 CPU, 1 h |
| `scripts/submit_diagnose.sh` | `diagnostics/deterministic/diagnose_extremes.py` (simple wrapper, passes all args through) | 32 GB, 1 CPU, 2 h |
| `scripts/submit_diagnose_job.sh` | `diagnostics/deterministic/diagnose_extremes.py` (race-condition-safe multi-job helper) | 64 GB, 4 CPU, 4 h |
| `scripts/submit_extraction.sh` | tp24 obs extraction from STVL | 64 GB, 4 CPU, 12 h |
| `case_studies/submit_find_cases.sh` | `find_case_studies.py` via `--export` env vars | 64 GB, 1 CPU, 4 h |
| `case_studies/submit_plot_case.sh` | `plot_case_study.py` via `--export` env vars | 32 GB, 1 CPU, 1 h |
