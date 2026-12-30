# Scorecards4Extremes — User Guide

**Version:** May 2026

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

**Scorecards4Extremes** is a verification toolkit designed specifically for extreme weather events. It compares two forecast models (model 1 vs model 2) against synoptic observations, computing skill scores that focus on the extreme tails of the forecast distribution.

### Key design principles

- **Two-model comparison** — all scores are expressed as the relative difference between model 1 and model 2, shown as percentage improvement/degradation.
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
│   ├── preprocess.py               ← Step 2: Unit conversion, lapse-rate, accumulation
│   ├── extract_points.py           ← Step 3: Interpolate to station locations (deterministic)
│   ├── extract_points_ensemble.py  ← Step 3: Interpolate to station locations (ensemble)
│   ├── filter.py                   ← Step 4: Season, orography, QC filters
│   ├── threshold.py                ← Step 5: Compute event threshold
│   ├── det_scores.py               ← Step 6: Deterministic verification scores
│   ├── ens_scores.py               ← Step 6: Ensemble verification scores
│   ├── save.py                     ← Step 8: Write results to CSV
│   ├── plot.py                     ← Step 9: Draw heatmap scorecards
│   ├── cams_extract.py             ← Step 3 backend: raw CAMS NetCDF extraction
│   ├── harp_extract.py             ← Step 3 backend: harp SQLite station tables (LAMs)
│   ├── quaver_extract.py           ← Step 3 backend: quaver extraction
│   ├── quaver_backend.py           ← quaver retrieval helper
│   ├── quaver_compute_backend.py   ← quaver compute helper
│   ├── mars_retrieve.py            ← MARS/STVL retrieval helper
│   ├── plot_paper.py               ← Publication-quality figure helper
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
forecast_days: [1, 2, 3, 4, 5]    # used in deterministic mode
steps: [24, 48, 72, ...]          # used in ensemble mode (hours)
lead_time_frequency: 24    # sub-daily interval (hours) for deterministic 2t
skip_extraction_if_exists: true   # skip step 3 if parquet files already exist
skip_scoring_if_exists:    false  # skip step 6 if score CSV already exists

# ── STEP 1: Read data ───────────────────────────────────────────────────────
read_data:
  forecast_model1:
    name: "model_A"           # label used in filenames and plots
    source: "local_grib"      # local_grib | mars | quaver   (mars/quaver: ECMWF only)
    unit_conversion_factor: 1000.0   # applied to GRIB values (e.g. m→mm for tp)
    local_grib:
      path: "/path/to/model_A/grib"
    # For source: "mars" instead, provide a `mars:` block (see §4 Step 1 — Direct retrieval)

  forecast_model2:
    name: "model_B"
    source: "local_grib"
    unit_conversion_factor: 1000.0
    local_grib:
      path: "/path/to/model_B/grib"

  observation_source: "local_gpt"   # local_gpt | stvl | quaver   (stvl/quaver: ECMWF only)
  local_gpt:
    path: "/path/to/obs/gpt_files"
  # For observation_source: "stvl" instead, provide a `stvl:` block (see §4 Step 1)

# ── STEP 2: Pre-process ─────────────────────────────────────────────────────
preprocess:
  wind_speed_from_components: false  # true for 10ff (u,v → speed)
  lapse_rate_correction: true        # true for 2t only
  lapse_rate: -0.0065                # K/m (environmental lapse rate)
  precipitation_accumulation_hours: null  # 24 for tp24; null otherwise

# ── STEP 3: Extract points ─────────────────────────────────────────────────
extract_points:
  output_path: "/perm/user/extracted_points/my_experiment"
  save_format: "pandas"   # only "pandas" (parquet) currently supported
  area: "europe"          # europe | nh_extratropics | tropics | nh_extratropics_tropics | [N, W, S, E]
                          # bounding box applied during extraction (null = no box; see filter.area)

# ── Auxiliary fields (for lapse-rate correction and terrain classification) ─
auxiliary_fields:
  model1:
    lsm_path:  "/path/to/lsm_model1.grib"
    orog_path: "/path/to/orog_model1.grib"
  model2:
    lsm_path:  "/path/to/lsm_model2.grib"
    orog_path: "/path/to/orog_model2.grib"
  sdfor_path:  "/path/to/sdfor.grib"   # sub-grid standard deviation of orography

# ── STEP 4: Filter data ────────────────────────────────────────────────────
filter:
  area: null             # optional named region selected AFTER extraction (requires
                         # extract_points.area: null) — lets one extraction be scored per region (§8)
  lead_times: null       # null = use all; or list of hours e.g. [24, 48, 72]
  season: ["DJF", "JJA"]  # DJF | MAM | JJA | SON | ASO (Aug-Sep-Oct) | null
  orography_type: ["flat", "hilly", "complex"]
  orography_ranges:
    flat:    [0, 40]
    hilly:   [40, 120]
    complex: [120, 3000]
  remove_coastal_stations: true
  coastal_lsm_threshold: 0.9     # stations with lsm < 0.9 are considered coastal
  min_valid_temperature: -60.0   # 2t QC bounds (°C)
  max_valid_temperature:  60.0
  max_valid_precipitation: 800.0 # tp24 QC ceiling (mm)

# ── STEP 5: Threshold ──────────────────────────────────────────────────────
threshold:
  method: "local_obs_climatology"   # See section 6 for all methods
  event_type: "above"               # above | below
  local_obs_climatology:
    path: "/home/user/scorecards4extremes/obs_clim_local"
    parameter: "tp"
    percentile: 99
    window_days: 1
    n_years: 20
    first_year: 2005
    last_year: 2024
    min_availability_pct: 65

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

# -- Ensemble --
scores:
  ensemble:
    - "twCRPS"
    - "fCRPS"
    - "Brier"
    - "BSS"
    - "tw_quantile_score"        # mean over the α levels; per-level columns are added
                                 # automatically (q090/q095/q098 above, q010/q005/q002 below)
    - "extreme_spread_skill_ratio"
  # tw_qs_alphas:                # optional override of the default α levels
  #   above: [0.90, 0.95, 0.98]
  #   below: [0.10, 0.05, 0.02]
  stratify_by:
    - "lead_time"

# ── STEP 7: Bootstrap ─────────────────────────────────────────────────────
bootstrap:
  enabled: true
  n_samples: 1000      # 200–500 for fast runs, 1000 for publication quality
  confidence_level: 0.95

# ── STEP 8: Save ──────────────────────────────────────────────────────────
save:
  output_directory: "/perm/user/results/my_experiment"
  save_scores_csv: true
  save_forecast_obs_pairs: false

# ── STEP 9: Plot ──────────────────────────────────────────────────────────
plot:
  enabled: true            # master switch (false = skip all plotting)
  heatmap_style: "smooth"  # "smooth" or "normal"
  create_summary: true     # also draw the multi-panel summary figure
  dpi: 300                 # output resolution (dots per inch)
  format: "png"            # png | pdf | svg
  # forecast_days: [1, 3, 5]  # optional: restrict heatmaps to these lead days
  line_plots:              # score lines vs lead time / season (see below)
    enabled: true
    # scores: [twCRPS, CRPSS, BSS, tw_quantile_score, event_rate]
```

---

## 4. Pipeline Steps in Detail

### Step 1 — Read Data

Reads GRIB forecast files and `.gpt` observation files from local disk (or from the Quaver/STVL backend). For `local_grib` source, files must be named:

- 2t: `2t_YYYYMMDD.grib`
- tp24: `tp24_YYYYMMDD.grib`
- 10ff: `10u_YYYYMMDD.grib` and `10v_YYYYMMDD.grib` (U and V components separately)

For `local_gpt` observations:
- 2t: `2t_obs_YYYYMMDD00.geo` or `2t_YYYYMMDD.gpt`
- tp24: `tp24_obs_YYYYMMDD00.geo` or `tp24_YYYYMMDD.gpt`
- 10ff: `10ff_obs_YYYYMMDD00.geo` or `10ff_YYYYMMDD.gpt`

#### Direct retrieval — `source: "mars"` and `observation_source: "stvl"` *(ECMWF only)*

Instead of pointing at pre-retrieved files, a config can ask the tool to fetch the
data it needs itself, so no external retrieval script is required. This runs inline
as the first thing in Step 1 (on a compute node where the `mars` CLI and the
ECMWF-internal `vtb` package are available), then the pipeline proceeds exactly as
for local files. Only the steps the config actually needs are retrieved
(derived from `forecast_days` × `lead_time_frequency`), and retrieval is idempotent
— existing files are skipped, partial files from a failed retrieval are deleted.

**Forecasts (`source: "mars"`)** — replace the `local_grib` block with a `mars` block:

```yaml
forecast_model1:
  name: "j5vo"
  source: "mars"
  unit_conversion_factor: 1.0
  mars:
    class:  rd            # rd (research) | od (IFS oper) | ai (AIFS)
    type:   fc            # fc for deterministic; ignored in ensemble mode (cf+pf auto)
    stream: oper          # oper | enfo   (auto enfo when mode: ensemble)
    expver: "j5vo"
    levtype: sfc          # default sfc
    time:   "00"          # base cycle, default 00
    database: fdb         # optional (research/fdb data)
    grid: "0.25/0.25"     # optional regrid
    base_path: "/ec/vol/destine/continuous_evaluation/2mtemp/forecast/raw"
```

The data is stored in a folder **derived from the MARS identity keys**:
`{base_path}/{class}_{stream}_{expver}` (e.g. `.../raw/rd_oper_j5vo`,
`.../raw/od_enfo_0001`). Because the folder name is built from the same keys used to
retrieve, **the folder can never disagree with the expver retrieved** — this removes
the long-standing footgun of a hand-named folder not matching its contents. `param` is
derived from `variable` (`2t`/`mx2t`/`mn2t`→`2t`, `10ff`→`10u`+`10v`, `tp24`→`tp`);
files are written with the standard names the extractor reads (`2t_YYYYMMDD.grib`,
etc.). `mx2t`/`mn2t` retrieve ordinary `2t` (they are NOT native archived fields) and
differ only in the daily aggregation applied at scoring time. For
`mode: ensemble` the control and 50 perturbed (`pf`) members are retrieved
together. `base_path` must not be under `$HOME` (small quota) — use `/ec/vol/...`,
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
time and written as Metview geopoints `{variable}_obs_YYYYMMDDHH.geo`. They are written
into an **identity-derived sub-folder** of `base_path`, named `stvl_{sorted_sources}`
(e.g. `.../obs/raw/stvl_synop`, `.../obs/raw/stvl_hdobs_synop`). This mirrors the
identity-folder scheme used for MARS forecasts and, crucially, **keeps STVL obs separate
from any pre-staged `local_gpt` observations that may already live directly under
`base_path`**. Without the sub-folder the two write the same `{variable}_obs_*.geo`
names, so with `skip_extraction_if_exists`/skip-if-present logic a `stvl` run would
silently reuse whichever obs happened to be there first (this was a real bug where a
`mars`+`stvl` run produced byte-identical results to a `local_gpt` run). The STVL
parameter is derived from `variable` (`tp24` uses `tp` with a 24 h period).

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
known CAMS species and no pre-extracted parquet already exists (governed by
`skip_extraction_if_exists`, same as any other backend); no explicit `backend:` key
is required. See [§5 CAMS variables](#5-supported-variables) for the species table
and caveats (deterministic only, no orography/lapse-rate correction, no
`local_obs_climatology`/`station_climatology` threshold support).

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
  values of both models and the observations. Set `require_complete_days: true` so that station days with
  missing hours are removed. Do not combine it with the `clim_mx2t_*`/`clim_mn2t_*`/`clim_mx10ff_*` percentiles, which
  are made from 6-hourly observations.
- **Observation ids**: rows with a blank or infinite station id are dropped.
- Config generators: `scripts/make_lam_vs_gdt_longrun.py` (long runs), `scripts/make_lam_heatwave_summer26.py` (event forecasts).
- Slides: `scripts/plot_chain_slides.py` draws heatmaps and station maps (overall and by terrain) of IFS → Global DT → LAMs.

### Step 2 — Pre-process

- **Lapse-rate correction** (2t only): adjusts forecast 2t values to station elevation using `correction = lapse_rate × (station_height − model_height)`. Applied per member in ensemble mode. Enabled with `lapse_rate_correction: true`; setting it `false` disables the correction consistently in both deterministic and ensemble modes. Stations with an unrealistic correction (> 50 °C) or elevation mismatch (> 10000 m) are dropped as a quality safeguard, identically across all extraction backends.
- **Unit conversion**: `unit_conversion_factor` multiplied into GRIB values (e.g. 1000.0 converts m → mm for precipitation).
- **24 h accumulation** (tp24): `tp[step] − tp[step−24]` applied when `precipitation_accumulation_hours: 24`.
- **Wind speed** (10ff): computed as `sqrt(u² + v²)` per member.

### Step 3 — Extract Points

Interpolates gridded forecast fields to observation station lat/lon coordinates using nearest-gridpoint. Outputs one **parquet file per forecast day** (e.g. `2t_model1_vs_model2_day1.parquet`).

> **CAMS variables** use a different, fused Step 1+3 backend (`cams_extract.py`) that reads
> raw per-site model/obs NetCDF directly (no gridded interpolation needed — see
> [§5 CAMS variables](#5-supported-variables)). It writes the same parquet schema minus
> `sdfor`/`lsm` (no orography data for these species), so Steps 4-9 are unaffected.

Each parquet file contains columns:
- `date`, `step`, `lat`, `lon`, `height`, `sdfor` — metadata
- `obs_value` — observed value
- `fc1_value`, `fc2_value` — deterministic forecast values
- `fc1_member_0 … fc1_member_50`, `fc2_member_0 … fc2_member_50` — ensemble members
- `lsm` — land-sea mask value at station (for coastal filter)

The `skip_extraction_if_exists: true` flag skips this step if the parquet files already exist, saving significant time on reruns.

> **Reminder — a short test run will silently shrink a full run.** The check is only
> "do `*_day{N}.parquet` files exist", not "do they cover `start_date`..`end_date`".
> So if you trialled a config on a few days and then widen the date range, Step 3 is
> skipped, the old short files are scored, and the run *looks* successful. Delete the
> test parquet (or set `skip_extraction_if_exists: false`) before the full run.

For ensemble mode, intermediate per-date files are cached in a `_tmp/` subfolder. If a job is killed and resubmitted, already-extracted dates are automatically skipped.

### Step 4 — Filter Data

Applied to the loaded parquet data:

1. **Date range** — rows outside `[start_date, end_date]` are removed.
2. **Lead time** — if `lead_times` is specified, only those steps are kept.
3. **Season** — filter by month. Supported seasons: `DJF` (Dec–Feb), `MAM` (Mar–May), `JJA` (Jun–Aug), `SON` (Sep–Nov), `ASO` (Aug–Oct).
4. **Orography** — stations classified by `sdfor` (sub-grid standard deviation of orography): flat (0–40 m), hilly (40–120 m), complex (>120 m).
5. **Coastal removal** — stations with `lsm < coastal_lsm_threshold` are removed.
6. **QC filters** — temperature bounds and precipitation ceiling (physical-validity caps).

### Step 5 — Threshold

See [Section 7](#7-threshold-methods).

### Step 6 — Scores

See [Section 8](#8-verification-scores).

### Step 7 — Bootstrap

Generates 95% confidence intervals for score differences using a paired **date-block** bootstrap: whole initialisation dates are resampled with replacement, keeping all stations of a drawn date together, so same-day spatial correlation between stations does not inflate the effective sample size. This applies to both backends (`local` and `quaver`); if a cell has fewer than 5 distinct dates it falls back to case-level resampling. It runs inside Step 6, not as a separate module. The result for each score is stored as `score_diff`, `ci_lower`, `ci_upper` columns in the output CSV. Cells where the CI does not include zero are considered statistically significant.

### Step 8 — Save

Writes CSVs to `save.output_directory`. One CSV per `(season, orography_type)` combination, named e.g.:
```
scores_DJF_flat.csv
scores_DJF_hilly.csv
scores_DJF_complex.csv
scores_JJA_flat.csv
...
```

> **Give every experiment its own `output_directory`.** The per-score CSV names encode
> the threshold (via `_format_threshold_string()`), but the **heatmap PNGs and
> `observation_counts` files do not** — they are keyed only by `(season, orography)`. So
> two configs that differ *only* in threshold (e.g. a `fixed35` run and a `p99` run) but
> share one `output_directory` will silently **overwrite each other's heatmaps and count
> files** while leaving both sets of CSVs intact — an easy way to end up with a heatmap
> that doesn't match its CSV. Point each config at a dedicated folder (encode the model
> pair and threshold in the path, e.g. `results/2t_local_fixed35_ifs_oper_aifs1.0_oper`).

### Step 9 — Plot

Draws heatmap scorecards from the scores computed in Step 6. The colouring shows the **relative % difference** of model 1 vs model 2 for every (lead time × season × orography) cell: positive values (green) mean model 1 is better; the colourscale is symmetric (default ±20%, per-score).

#### Configuration options

All options live under the `plot:` block. Only these keys are read — any others are ignored.

| Key | Values | Default | Effect |
|-----|--------|---------|--------|
| `enabled` | `true` / `false` | `true` | Master switch. `false` skips Step 9 entirely. |
| `heatmap_style` | `"smooth"` / `"normal"` | `"normal"` | `smooth` = interpolated heatmaps **plus** a combined 4-score panel figure; `normal` = discrete blocky heatmaps, one per score. Use `smooth` for publication-style figures. |
| `create_summary` | `true` / `false` | `true` | Additionally draw the multi-panel diagnostic summary figure. Only produced for single-condition runs, and skipped automatically when re-plotting from saved CSVs (raw pairs aren't reloaded). |
| `dpi` | integer | `300` | Output resolution in dots-per-inch. Lower (e.g. `150`) for quick previews, higher for print. |
| `format` | `"png"` / `"pdf"` / `"svg"` | `"png"` | Output file type. Use `pdf`/`svg` for scalable vector figures. |
| `forecast_days` | list of ints, e.g. `[1, 3, 5]` | all scored days | Restrict the heatmap columns to these lead days. Omit to show every day that was scored. |
| `color_limits` | mapping, e.g. `{twMAE: 20}` or `{default: 20}` | built-in per score (e.g. twMAE ±50%) | Symmetric colourbar range (±%) of the % difference heatmaps, per score name; `default` applies to every score not listed. Use a narrower range when differences are small. |
| `line_plots.enabled` | `true` / `false` | `true` | Draw the score line plots (below) into `<output_directory>/line_plots/`. |
| `line_plots.scores` | list of score names, or `"all"` | ensemble: `[twCRPS, CRPSS, BSS, tw_quantile_score, event_rate]`; deterministic: `[ETS, PSS, twMAE, bias, event_rate]` | Scores drawn as line plots (two figures per score). Names not present in the results are skipped with a message. |
| `line_plots.season_plot_days` | list of ints | `[1, 3, 5, 7, 10]` (those available) | Forecast days shown as columns of the score-vs-season figure. |

#### What gets produced

With `heatmap_style: "smooth"` a typical run writes, per season:

| File | Content |
|------|---------|
| `heatmap_smooth_panel_<var>_<m1>_vs_<m2>_<season>.<fmt>` | 4-panel summary scorecard (the headline figure) |
| `heatmap_smooth_<score>_<var>_<m1>_vs_<m2>_<season>.<fmt>` | one per-score heatmap for each available score |
| `line_plots/lines_vs_leadtime_<score>_<var>[_<thr>].<fmt>` | both models vs forecast day; rows = terrain classes (or regions), columns = seasons |
| `line_plots/lines_vs_season_<score>_<var>[_<thr>].<fmt>` | both models vs season; rows = terrain classes, columns = `season_plot_days` (only with ≥ 2 seasons) |

In the line plots the model2 marker is filled where the model2 − model1 difference is significant (95 % bootstrap) and open otherwise. `event_rate` is the observed event frequency (n_exceedances / n_samples); for deterministic runs the forecast event frequency of each model, reconstructed from POD, PSS and FAR, is drawn as dashed lines. Line plots are drawn after the heatmaps and a failure in them only prints a warning.

The 4-panel headline figure contains:

| Panel | Score | Interpretation |
|-------|-------|----------------|
| A | twCRPS (ensemble) / twMAE (deterministic) | Overall threshold-weighted error |
| B | TW Spread/Skill Ratio (ensemble) / twRMSE (deterministic) | Reliability / spread |
| C | twQS at the middle level present (q095 / q005 with the default levels) | Tail calibration at moderate extreme |
| D | twQS at the most extreme level present (q098 / q002 with the default levels) | Tail calibration at the extreme |

Positive values (green) indicate model 1 is better than model 2. The colorscale is symmetric ±20%.

#### Re-plotting without re-scoring

To tweak plot styling/format without recomputing scores, set `skip_scoring_if_exists: true` at the top level of the config and rerun. If the score CSVs already exist in the `save.output_directory`, Steps 4–8 are skipped and only Step 9 runs against the saved results (the `create_summary` figure is skipped in this mode).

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

Because both `skip_*_if_exists` flags are `true`, extraction and scoring are skipped and the run only redraws the figures from the saved CSVs — fast, and safe to repeat while iterating on `format`, `dpi`, `heatmap_style`, or `forecast_days`.

---

## 5. Supported Variables

### 2m Temperature (`2t`)

- GRIB parameter: `2t` (shortName)
- Observations: synop 2m temperature (°C after K→°C)
- Pre-processing: Kelvin→Celsius conversion always applied; lapse-rate correction strongly recommended for complex terrain
- Typical threshold: p1 (cold extremes) or p99 (warm extremes) from obs climatology
- `lead_time_frequency: 6` gives 6-hourly steps; results aggregated to daily means before scoring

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
> the max/min meaningless. Ensemble configs already retrieve 6-hourly `steps`,
> so no change is needed there.

Build the `clim_mx2t_*` / `clim_mn2t_*` climatology files with
`obs_clim_local/run_mx2tmn2t.sh` (daily max/min of 6-hourly STVL 2t, consistent
with the forecast aggregation) before running a `local_obs_climatology`
threshold. MARS availability of the underlying 2t can be checked with
`check_mx2t_availability.sh`.

### 24h Precipitation (`tp24`)

- GRIB parameter: `tp` (total precipitation, accumulated from T+0)
- Observations: 24h accumulated precipitation from synop/hdobs (mm)
- Pre-processing: m→mm conversion (`unit_conversion_factor: 1000`); 24h de-accumulation (`precipitation_accumulation_hours: 24`)
- Typical threshold: p99 (heavy precipitation)
- `lead_time_frequency: 24` (daily)

### 10m Wind Speed (`10ff`)

- GRIB parameters: `10u`, `10v` (U and V components)
- Wind speed computed as `sqrt(u² + v²)`
- Observations: 10m instantaneous wind speed (m/s)
- Typical threshold: p98 (strong winds)
- `wind_speed_from_components: true` required in `preprocess`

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
- An existing `10ff` extraction can be reused: extraction files are named after
  `variable`, so link the `10ff_*_day{d}.parquet` files as `mx10ff_*_day{d}.parquet`
  in a separate `output_path` instead of re-extracting.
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
  `model_percentile` apply — `station_climatology` and `local_obs_climatology`
  require pre-built per-station climatology files that don't exist for CAMS
  species (see [§7 Threshold Methods](#7-threshold-methods)).
- **Area filtering** still works via `filter.area` (predefined boxes: `europe`,
  `nh_extratropics`, `tropics`, `north_america`) since it's a plain lat/lon subset.
  There is no China/Asia box — use `area: null` for the china network.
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
  data (e.g. dates past the end of the archive), that date is skipped with
  `[WARN] no obs window for <date> — skipping` and no parquet is written for it.

None of these are errors: scores are computed from whatever (site, step) pairs remain.
Only a *systematically* empty run — every date skipped — points at a config problem
(wrong `obs_path` or network), which is caught separately with a hard error listing
the paths tried.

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
  area: null                # no predefined China box — see below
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

> **Reminder 2 — a short test run will silently shrink a full run.** With
> `skip_extraction_if_exists: true` (set in every CAMS config), `run.py` skips Step 3
> as soon as the `*_day{N}.parquet` files exist. It does not check that they cover
> `start_date`..`end_date`. So after trialling a config on two or three days, delete
> the test parquet or set the flag to `false` before running the full period —
> otherwise the short test files are scored and the scorecard looks fine while
> covering days instead of a year. See also [Step 3](#step-3--extract-points).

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
if you have genuinely crossed networks, the run then reports **"no matched rows"**,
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
networks. `local_obs_climatology` and `station_climatology` are unavailable for CAMS
species (see [§7 Threshold Methods](#7-threshold-methods)).

### Area filtering

Only four named boxes exist (`src/filter.py`):

| Name | lat / lon box |
|------|----------------|
| `europe` | 27–68 N, 15 W–50 E |
| `nh_extratropics` | 20–90 N, global |
| `tropics` | 20 S–20 N, global |
| `north_america` | 10–85 N, 158–50 W |

There is **no China or Asia box**. Use `area: null` for the china network — its
station list already constrains the geography. Each network is regional anyway
(AirNow ≈ North America, Airbase ≈ Europe, china_aq ≈ China; AERONET is global), so
area filtering is usually optional.

> An **unrecognised** area name is not an error: it prints a warning and leaves the
> data completely unfiltered. Check the Step-4 log line if a run returns more
> stations than you expected.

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
| `no <network> observation files found for any of the N date(s) tried` (lists the paths tried) | wrong `obs_path`, or root vs dated subdir confusion | compare the printed candidates with the archive table above |
| `[WARN] ... expid 'X' does not end with '_airbase'` | expid may belong to another network | verify the directory; harmless if the ver0d name is irregular |
| `[WARN] <file> has no '<obs_var>' variable — treating <date> as a day without obs` | archive gap: that daily file was written without the species (see *Missing observation data* above) | none needed — the day is skipped, the run continues |
| `[WARN] no obs window for <date> — skipping` | no obs data in that forecast's whole window (missing files, or dates past the archive end) | none needed if occasional; if it hits *every* date, check `obs_path` |
| `[WARN] no matched rows` on every date | model and obs are from different networks, so station IDs never intersect | make the model dir and `network:` agree |
| Scores look wrong but the run "worked" | threshold in the wrong unit | check the unit column in the matrix above |

The Step-3 header echoes the resolved network, obs variable, conversion mode, and the
exact obs paths being tried — check it first when a run comes back empty.

---

## 7. Threshold Methods

All methods are specified under `threshold.method` in the config.

### `fixed`

A single global value applied uniformly to all stations and dates.

```yaml
threshold:
  method: "fixed"
  fixed:
    value: -10.0
    event_type: "below"
```

Best for: WMO warning thresholds, physical process studies.
Caveat: ignores geographic and seasonal climatological variability.

### `dataset_climatology`

The Nth percentile of the observations in the current verification dataset (in-sample).

```yaml
threshold:
  method: "dataset_climatology"
  event_type: "above"
  dataset_climatology:
    percentile: 99
    use_filtered_data: true
```

Best for: quick exploratory runs where no external climatology is available.
Caveat: threshold changes if the dataset period or station list changes; not reproducible across experiments.

### `local_obs_climatology` *(recommended; requires pre-built climatology files)*

Per-station percentile from an **independent historical obs climatology**, pre-computed by `obs_clim_local/obsclim.py`.

> **ECMWF users**: the builder (`obs_clim_local/obsclim.py`) retrieves observations from the ECMWF STVL database. Pre-built files for Europe covering 2005–2024 are included in the repository at `obs_clim_local/`.
>
> **External users**: the obs climatology builder requires STVL (ECMWF-internal). If you do not have STVL access you cannot generate new climatology files. For your first runs, use `dataset_climatology` instead (see above) — it requires no external files and produces comparable results for a single well-defined verification period.

Stations are matched by nearest lat/lon (≤ 0.1° tolerance).

```yaml
threshold:
  method: "local_obs_climatology"
  event_type: "below"
  local_obs_climatology:
    path: "/path/to/scorecards4extremes/obs_clim_local"
    parameter: "2t"      # 2t | tp | 10si
    percentile: 1        # 1 for cold extremes, 99 for warm/wet
    window_days: 1
    n_years: 20
    first_year: 2005
    last_year: 2024
    min_availability_pct: 65
```

This method uses **monthly** climatology files (one per calendar month) allowing the threshold to vary seasonally. Produces the most physically consistent and stable results.

- The files contain integer percentiles only (`q0`…`q100`); `percentile` must be one of them. A
  missing column is reported as a warning and those rows get no threshold — nothing is
  interpolated or extrapolated.
- The month is taken from the **valid** date. The threshold is assigned to sub-daily rows
  before daily aggregation (max/min for `mx2t`/`mx10ff`/`mn2t`, mean otherwise).
- Thresholds are rounded to float32, the precision of the stored observations and forecasts, so
  values exactly equal to T (e.g. −4.1 °C) count as events in every path. *(Before 2026-12-07 a
  float64 threshold could misclassify such ties — ~80 of 4 705 events for one mn2t cell; total
  twMAE/twCRPS were unaffected. Existing results were not recomputed.)*

### `model_percentile`

Percentile of the model 1 forecast distribution (useful for model-relative thresholds).

### `station_climatology` *(ECMWF only — quaver backend)*

Retrieves per-station percentiles from the STVL ECMWF observation climatology database (1980–2009 baseline). Requires the `quaver` backend and ECMWF network access. Not available to external users; use `dataset_climatology` or `local_obs_climatology` instead.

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
| SEEPS | `SEEPS` | **tp24 only** (skipped with a note for other variables). Stable Equitable Error in Probability Space (Rodwell et al. 2010), ECMWF's headline precipitation score; dry/light/heavy categories, lower = better, ≈1 for a no-skill forecast. Computed over **all** cases (not threshold-masked), using a per-station in-sample climatology; stations with dry probability outside [0.1, 0.85] are dropped. |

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
- *Before 2026-12-07* BSS used the sample event frequency and CRPSS the pooled-observation
  reference for all methods. Existing scorecards were not recomputed.

**Fair and unbiased ensemble scores (finite-ensemble corrections).** With small ensembles (e.g. 8
members) the plain estimators are biased, so the tool uses:

- `fCRPS`, `twCRPS`: **fair** CRPS (Ferro 2014) — the pairwise term uses M(M−1); the bootstrap and the
  hit/miss/FA and accuracy/spread decompositions use the same fair form.
- `Brier` (and therefore `BSS`): **fair** Brier score (p̂ − o)² − p̂(1 − p̂)/(M − 1) for both fixed and
  per-station thresholds. *(Per-station thresholds used the plain score before 2026-10-15.)*
- `ens_spread`: √(mean over cases of the **unbiased** member variance, ÷(M−1)) — the standard
  spread–skill definition (Leutbecher 2009, ECMWF; Fortin et al. 2014), directly comparable with
  `ens_mean_rmse`. *(Before 2026-10-15 it was the mean of per-case standard deviations ÷M, about 6.5 %
  low for 8 members.)* For a perfectly calibrated M-member ensemble, RMSE ≈ √((M+1)/M) · spread.
- `ens_mean_rmse` (the skill/accuracy side) is the plain RMSE of the ensemble mean, as in ECMWF
  spread–error plots; its expected square is (1 + 1/M)σ², so it is inflated for small ensembles.
  `ens_mean_rmse_fair` = √(MSE − s²/M) removes that, for comparisons across ensemble sizes.
- `spread_skill_ratio` (all cases) and `extreme_spread_skill_ratio` (cases where the observation
  reaches T): **size-corrected** √((M+1)/M) · spread / RMSE, so a statistically consistent ensemble
  scores 1 for any M on `spread_skill_ratio` (all backends). `extreme_spread_skill_ratio` stays
  below 1 even for a consistent ensemble because the cases are selected on the observation. *(Before 2026-10-15 the extreme ratio had no size factor, so a
  perfect 8-member ensemble read ≈ 0.94; the general ratio is new.)*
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
only up to about α = M/(M+1) (0.98 for 50 members). The previous defaults (0.99, 0.995, 0.999,
used from 2026-09 to 2026-12-07) all lie between the two largest of 50 members, so the three
levels were nearly the same statistic (the ensemble maximum; on average q̂_0.999 − q̂_0.99 ≈
0.15 K for mx2t). At those levels twQS measured mainly how far the observation exceeded the whole
ensemble (96–99 % of the score came from under-forecasts, since over-forecasts are weighted by
1 − α), and it depended on ensemble size: a perfect 50-member ensemble scored about 3× worse at
α = 0.999 than its own true quantile. Levels at or below M/(M+1) avoid this.

**Relation to twCRPS.** `twCRPS = 2 ∫₀¹ twQS_α dα` (exact for the standard CRPS; the fair
CRPS used here differs by ~1 %). twCRPS integrates every level α, and for mx2t (p99, 50
members) about 90 % of it comes from α < 0.9 and only ~1 % from α ≥ 0.98. twQS at fixed α is
one slice of that integrand, so the two scores can change by very different amounts (e.g.
−69 % for twQS at the old deep levels vs −26 % for twCRPS in the same cell) without either being
wrong. Use `diagnostics/ensemble/diagnose_ens_extremes.py` (panel 3) to see twQS over all α.

**Comparing ensembles of different size.** The quantile estimate near the tail depends on M,
so twQS comparisons are cleanest for ensembles with the same number of members.

Column-name format: multiples of 0.01 use the 3-digit code (`q090`, `q002`); finer levels use a
4-digit code (`q0995`, `q0001`). `src/plot.py` recognises all current and earlier level names,
so existing results still plot. Existing scorecards were **not** recomputed: results produced
before 2026-12-07 with the default levels contain `q099/q0995/q0999` (or `q001/q0005/q0001`)
columns, and their `tw_quantile_score` significance was tested on the most extreme level only.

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

### Orography (terrain complexity)

Classified by `sdfor` — the **sub-grid standard deviation of orography** (in metres). This field is interpolated from the `sdfor_path` GRIB file to station locations during extraction.

| Class | sdfor range | Terrain |
|-------|------------|---------|
| `flat` | 0–40 m | Plains, low-lying coastal areas |
| `hilly` | 40–120 m | Rolling hills, gentle slopes |
| `complex` | 120–3000 m | Alpine, mountainous terrain |

### Coastal station removal

Stations with `lsm < coastal_lsm_threshold` (default 0.9) are considered coastal and removed. With the
`quaver_extract` backend a single common land-sea mask (IFS static analysis) is interpolated to the
stations, so both models are filtered identically.

> **Ensemble runs before 2026-10-15:** the streaming ensemble scoring path did not apply
> `remove_coastal_stations` (nor `filter.area`, below) — ensemble scorecards kept coastal stations even
> when configured to remove them. Both filters are now applied in the deterministic and the ensemble
> path; re-score older ensemble results (no re-extraction needed) to make them consistent.

### Region (`filter.area`)

`extract_points.area` limits the **extraction** to a box. `filter.area` selects a region **after**
extraction, from data extracted over a larger box — it only acts when `extract_points.area` is `null`
(otherwise the data are already cut and the setting is ignored with a warning). This allows one
expensive extraction to be scored for several regions:

| Named area | Box [N, W, S, E] |
|------------|------------------|
| `europe` | 68, −15, 27, 50 |
| `france` | 51.5, −5.5, 42, 8.5 (filter only) |
| `nh_extratropics` | 90, −180, 20, 180 |
| `tropics` | 20, −180, −20, 180 |
| `nh_extratropics_tropics` | 90, −180, −20, 180 (extract once, then split) |

Pattern: extract with `extract_points.area: nh_extratropics_tropics`, then score two configs that point
at the same `output_path` with `extract_points.area: null` and `filter.area: nh_extratropics` (with an
orography split) / `filter.area: tropics` (e.g. `orography_type: null`). `scripts/plot_combined_regions.py`
draws both as one scorecard (§12). Note that tropical regions have far fewer stations with a usable
20-year obs climatology, so `local_obs_climatology` thresholds rest on a thinner sample there.

### Quality control

- **Temperature**: obs outside `[min_valid_temperature, max_valid_temperature]` (°C) are removed.
- **Precipitation**: obs above `max_valid_precipitation` (mm) are removed.

> **Note:** Gaussian mean±N·std outlier ("sigma clipping") removal has been removed from the pipeline. It is statistically invalid for skewed fields such as `tp24`, where it strips the genuine extreme tail being verified. Only the physical-validity caps above are applied.

---

## 10. Output Files and Directory Structure

```
/perm/user/results/my_experiment/
├── scores_by_leadtime_2t_DJF_flat.csv                 ← per-lead-time scores + CIs
├── overall_scores_2t_DJF_flat.csv                     ← period-aggregated scores
├── scores_by_leadtime_2t_DJF_complex.csv
├── ...
├── heatmap_smooth_twMAE_2t_modelA_vs_modelB_DJF.png   ← one heatmap per score
├── heatmap_smooth_twCRPS_2t_modelA_vs_modelB_DJF.png
├── ...
└── heatmap_smooth_panel_2t_modelA_vs_modelB_DJF.png   ← 4-panel summary scorecard
```

Heatmap filenames follow `heatmap_smooth[_<score>]_<variable>_<model1>_vs_<model2>_<season>.<format>`
(the `_smooth` segment is dropped when `heatmap_style: "normal"`; `<format>` follows `plot.format`).
Terrain classes are column groups **within** each figure, not separate files.

### CSV format

Each score CSV contains one row per forecast lead time with columns:

```
lead_time | fc1_ETS | fc2_ETS | ETS_diff | ETS_ci_lower | ETS_ci_upper | ...
```

`{score}_diff` in the CSV is a plain **absolute** difference: `fc2 − fc1` (model2 minus model1),
for every score including twMAE/twRMSE — it is not a percentage.

The **heatmap color/annotation** shown in the PNGs is computed separately at plot time (not
stored in the CSV) and is a percentage, normalized differently depending on the score type —
and the color convention flips between the two groups:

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

Set `mode: "ensemble"` and list `steps` instead of `forecast_days`.

### Config differences from deterministic

```yaml
mode: "ensemble"
steps: [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]

ensemble:
  n_members: 50
  include_control: true   # include control member (member 0) as member 51
```

### Comparing ensembles of different sizes / missing control members

Model 1 and model 2 do **not** need the same number of members. All ensemble
scores (twCRPS, Brier, ens_mean_bias, etc.) are computed **independently per
model** from whatever `fc{1,2}_member_*` columns that model actually has, so
e.g. a 51-member ensemble (control + 50 perturbed) can be compared directly
against a 50-member one (perturbed only, no archived control) — nothing
needs to be padded or truncated to match.

For ensembles made only of perturbed members (e.g. an 8-member `rd` experiment with no control
anywhere), the simplest setup is `ensemble: {n_members: 8, include_control: false}` with
`number: "1/to/8"` for both models — no control is requested at all.

When a model has no archived control member (common for research/`rd`
experiments), configure how to handle it per model under its `mars:` (method
2) or `quaver:` (method 3) block with `control_source`:

```yaml
read_data:
  forecast_model2:
    name: "j1l9_ens"
    source: "mars"          # or "quaver" for method 3 (same control_source keys)
    mars:
      class: rd
      expver: "j1l9"
      # ... other mars keys ...
      control_source:
        mode: "omit"        # this model simply has no control member (default
                             # if control_source is unset AND retrieval fails:
                             # falls back to perturbed-only automatically with
                             # a [WARN] print — set 'omit' to skip the attempt
                             # entirely and avoid that per-date retrieval cost)
```

Or substitute a **different experiment's deterministic run** as the control
(e.g. a sibling research experiment that WAS run deterministically):

```yaml
      control_source:
        mode: "external"
        class: rd            # MARS identity of the substitute control run
        expver: "j1l8"        # (required: class + expver)
        type: fc              # optional, default "fc"
        stream: oper           # optional (method 2 only omits if unset;
                                # method 3/quaver defaults to "oper")
        # model / grid / database: optional, inherited from this model's own
        # mars/quaver block if not given here
```

`mode: "own"` (or omitting `control_source` entirely) is the default: control
is retrieved from the SAME experiment as the perturbed members, exactly as
before. This currently applies to methods 2 (`mars`) and 3 (`quaver`); method
1 (`local_grib`) already tolerates a pre-staged GRIB file with no control
field (falls back to perturbed-only automatically) but does not support
substituting an external control file.

### Extraction differences

- Ensemble extraction is handled by `src/extract_points_ensemble.py`
- Per-date files are saved in a `_tmp/` subfolder during extraction; on completion they are merged into per-day parquet files
- Each parquet row contains `fc1_member_0 … fc1_member_50` and `fc2_member_0 … fc2_member_50` columns by default — but the two counts can differ (see above) if one model has no control member
- Lapse-rate correction is applied **per member**

### Scoring differences

- Sub-daily steps (e.g. 6-hourly) are **aggregated to daily means** before scoring when `method: local_obs_climatology` is active
- Worker processes are capped at 4 to avoid memory spikes during parallel bootstrap
- Bootstrap `n_samples: 200` is recommended for large ensemble jobs (reduces run time ~5×)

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

Produces **9 diagnostic figures** for a specific (day, season, orography, threshold) combination, numbered in reading order (`1_…` to `9_…`). Reads from the extracted parquet files; the main pipeline must have completed through Step 3 first. Thresholds are per station (`local_obs_climatology`), assigned to sub-daily rows before daily aggregation and with the pipeline's `≥`/`≤` event definition, so the counts and twMAE match the scorecard CSV.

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

> **Archived ensemble scripts (2026-12-07).** One-off or superseded ensemble analyses were moved
> to `_archive/diagnostics/ensemble/` (`diagnose_twcrps_simple`, `analyse_ens_tw_discrepancy`,
> `plot_tail_diagnostics`, `analyse_ensemble_mechanisms`, `plot_ensemble_comparison`,
> `analyse_10ff_discrimination`, `analyse_warm_extremes_discrimination`,
> `analyse_intensity_vs_occurrence_tp24`, `plot_twmae_vs_twcrps_MJJ`,
> `twcrps_decomposition_detail_MJJ`). Several used pooled thresholds, skipped the daily
> aggregation or were hard-coded to one experiment. `diagnose_ens_extremes.py` covers their
> purpose and reproduces the scorecard values exactly.

### `diagnostics/ensemble/diagnose_ens_extremes.py` — Comprehensive ensemble diagnostics (twCRPS vs quantile score)

Probabilistic counterpart of `diagnostics/deterministic/diagnose_extremes.py`. Built specifically to explain **why the threshold-weighted CRPS (`twCRPS`) and the threshold-weighted quantile score (`tw_quantile_score`) can rank two ensembles differently**. It reproduces the pipeline's *exact* ensemble scoring path (Step 5 threshold on sub-daily data → Step 5b daily aggregation → `ens_scores.calculate_ensemble_scores`), so every number matches the heatmap CSV for the corresponding `(season, orography, forecast_day)` cell. The multi-GB per-day parquet is read in chunks to stay within memory.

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

The tool applies the same filters as the ensemble scoring path in `src/run.py` (area, coastal `lsm > threshold`, 2t-family QC, tp24 cap, season, orography), assigns the threshold on sub-daily rows and then aggregates to daily values, so its scores match the heatmap CSV exactly (checked for mx2t, 50 members, Europe, day 3, flat). For a ~300 000-case cell with 50 members it needs ~3 minutes and up to ~96 GB of memory; submit it as a batch job (`.venv/bin/python`, which provides the `scores` package).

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

Re-plots the score line plots of Step 9 (see *What gets produced* in the plotting section) for a results directory that already exists, from its `scores_by_leadtime_*.csv` files. No recomputation and no extracted data are needed. The plotting code is in `src/line_plots.py`, shared with Step 9, so both give identical figures; the tool was originally contributed on the CAMS branch.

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
(unsplit) that share one extraction (§8, *Region*), and redraws every score as one heatmap with columns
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

A Geopoints file looks like this (the `#GEO` header is mandatory):

```
#GEO
FORMAT XYV
DATE 20240101
TIME 000000
#DATA
lat       lon       height   date      time  value
48.2000   16.3667   198.0    20240101  0     -3.5
51.4667   -0.4500    25.0    20240101  0      2.1
47.8000    2.5000   152.0    20240101  0      0.8
...
```

- `lat`, `lon`: station coordinates in decimal degrees
- `height`: station elevation in metres above sea level
- `date`: YYYYMMDD
- `time`: HHMMSS (use 000000 for 00 UTC)
- `value`: the observed variable value in the units expected by the pipeline
  (°C for 2t, mm for tp24, m/s for 10ff)

### Naming convention

The pipeline (`src/read_data.py`) looks for files named:

| Variable | Pattern 1 | Pattern 2 |
|----------|-----------|-----------|
| `2t` | `2t_YYYYMMDD.gpt` | `2t_obs_YYYYMMDD00.geo` |
| `tp24` | `tp24_YYYYMMDD.gpt` | `tp24_obs_YYYYMMDD00.geo` |
| `10ff` | `10ff_YYYYMMDD.gpt` | `10ff_obs_YYYYMMDD00.geo` |

All files for the verification period must be in the directory specified by
`read_data.local_gpt.path`.

### Converting your observations to Geopoints format

If your observations are in a different format (CSV, NetCDF, etc.), convert
them with a short Python script before running the pipeline:

```python
import pandas as pd

# Example: convert a CSV with columns lat, lon, elev, date, value
df = pd.read_csv("my_obs.csv")

for date, group in df.groupby("date"):
    lines = ["#GEO", "FORMAT XYV", f"DATE {date}", "TIME 000000", "#DATA",
             "lat       lon       height   date      time  value"]
    for _, row in group.iterrows():
        lines.append(
            f"{row.lat:.4f}  {row.lon:.4f}  {row.elev:.1f}  "
            f"{date}  0  {row.value:.2f}"
        )
    out_file = f"2t_{date}.gpt"
    with open(out_file, "w") as f:
        f.write("\n".join(lines))
```

### Where to obtain synoptic observations

- **SYNOP data** is exchanged under WMO agreements and is available from
  national meteorological services and global archives such as
  [NCEI ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)
  or [OGIMET](https://www.ogimet.com).
- **ERA5 station-level diagnostics** or **SEVIRI AMVs** from the
  [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu)
  can supplement surface obs for some applications.
- At ECMWF, observations are available from STVL (the internal observation
  server) via the `quaver` backend or `vtb.media.stvl_retrieve()`.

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

- **Extraction** (`skip_extraction_if_exists: false`): Per-date progress is cached in `_tmp/`. On resubmission, already-extracted dates are skipped automatically.
- **Scoring** (`skip_scoring_if_exists: true`): If score CSVs already exist, the scoring step is skipped entirely.

### Chunked extraction and automatic merge + scoring

`quaver_extract` processes dates serially, so long periods are split into date chunks that run as
parallel jobs, then merged and scored automatically:

```bash
python scripts/chunk_extraction.py split configs/.../my_config.yaml --n-chunks 4 --submit
sbatch scripts/watch_and_score.sh configs/.../my_config.yaml 4 [extra_config.yaml ...]
```

- Chunk configs go to `configs/_chunks/<config name>/` (git-ignored), each with `extraction_only: true`
  and its own `<output_path>_chunkN`; `job_ids.txt` lists their jobs.
- `watch_and_score.sh` waits for the chunk jobs, resubmits incomplete chunks (they resume from their
  per-date `_tmp` cache), then submits one 128 GB job that merges the chunks
  (`chunk_extraction.py merge`) and scores the base config.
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
