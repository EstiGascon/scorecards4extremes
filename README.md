# Scorecards for Extremes

A verification toolkit for extreme weather events. It compares two NWP forecast
models against surface observations, computing skill scores that focus on the
extreme tails of the forecast distribution, and produces heatmap scorecards and
Q-Q diagnostic plots.

## Features

- **Two-model comparison** — model 1 is the reference and model 2 the evaluated system; the scorecards show the relative difference of model 2 with respect to model 1 (blue = model 2 better, red = model 1 better)
- **Tail-focused metrics** — threshold-weighted scores (twMAE, twRMSE, twCRPS, twQS) concentrate the evaluation on extreme cases
- **Meteorological variables** — 2 m temperature (`2t`), daily max/min 2 m temperature (`mx2t`/`mn2t`, derived from 6-hourly `2t`), 24 h precipitation (`tp24`), 10 m wind speed (`10ff`) and its daily maximum (`mx10ff`)
- **CAMS atmospheric composition variables** — AOD (`aod500`), PM2.5/PM10 (`pm2p5`/`pm10`), and trace gases (`go3`, `no2`, `so2`, `co`, `no`) via a dedicated raw-NetCDF extraction backend (`cams_extract.py`, selected automatically, deterministic mode only)
- **Deterministic and ensemble** modes
- **Bootstrap significance testing** — confidence intervals of the score differences (paired bootstrap of whole dates, reproducible)
- **Finite-ensemble corrections** — fair CRPS/twCRPS/Brier and unbiased ensemble spread, so small (e.g. 8-member) and large ensembles are compared on equal terms
- **Regions from one extraction** — extract once over a large box, then score NH extratropics, tropics, Europe… via `filter.area`; combined and multi-experiment panel plots in `scripts/`
- **Season × terrain stratification** — results broken down by season (DJF/MAM/JJA/SON) and terrain complexity (flat/hilly/complex)

## Quick start

```bash
# 1. Install (see docs/INSTALL.md for system dependencies and Metview)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install metview

# 2. Try the tool with synthetic data (about two minutes; scorecards in examples/results/)
python examples/make_example_data.py
python run.py examples/config_example_synthetic.yaml

# 3. Copy a config template and set the dates, data paths and output paths
cp config_example.yaml my_run.yaml

# 4. Run
python run.py my_run.yaml
```

For a full step-by-step walkthrough, see [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Documentation

| Document | Content |
|----------|---------|
| [docs/INSTALL.md](docs/INSTALL.md) | System dependencies, virtual environment, Metview, ECMWF-only features |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | Step-by-step first run in 5 steps |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Full reference — config schema, pipeline steps, scores, threshold methods, diagnostics |
| [docs/CLAUDE_CONFIGS_AND_JOBS.md](docs/CLAUDE_CONFIGS_AND_JOBS.md) | Creating configs and running jobs by instructing Claude Code — what to ask, what to check |
| [docs/SCIENCE.md](docs/SCIENCE.md) | Mathematical definitions of all scores |
| [docs/THRESHOLD_METHODS.md](docs/THRESHOLD_METHODS.md) | The methods to define the extreme events |
| [docs/COMPUTING.md](docs/COMPUTING.md) | Hardware requirements, SLURM config, runtime estimates |
| [docs/CASE_STUDIES.md](docs/CASE_STUDIES.md) | Case-study identification and visualisation tools |
| [CHANGELOG.md](CHANGELOG.md) | Changes that affect results or configurations |

## How it works

```
config.yaml
    │
    ▼
python run.py my_config.yaml
    │
    ├─ Step 1  src/read_data.py          Check (or retrieve) forecasts and observations
    ├─ Step 2  src/preprocess.py         Options: lapse-rate correction, accumulation
    ├─ Step 3  src/extract_points.py     Forecasts at the observation stations
    │          (or quaver_extract, cams_extract, harp_extract)
    ├─ Step 4  src/filter.py             Period, area, season, terrain, coast, quality control;
    │          src/daily_aggregation.py  daily maximum, minimum or mean
    ├─ Step 5  src/threshold.py          Threshold of the extreme events
    ├─ Step 6  src/det_scores.py /       Verification scores (ETS, SEDI, twMAE, twCRPS, …)
    │          src/ens_scores.py
    ├─ Step 7  src/bootstrap.py          Confidence intervals (calculated within Step 6)
    ├─ Step 8  src/save.py               CSV results and the settings that produced them
    └─ Step 9  src/plot.py               Heatmap scorecards and line plots
```

## Repository layout

```
run.py              Entry point — run `python run.py <config.yaml>`
config_example.yaml Annotated config template
requirements.txt

src/                Core pipeline modules (the scorecards tool itself)
configs/            Ready-to-use config files (deterministic/, ensemble/, cams/)
scripts/            SLURM submission + helper scripts (submit_job.sh, …)
diagnostics/        Q-Q and extreme-event diagnostic plots
analysis/           One-off analysis and figure scripts
case_studies/       Case-study identification and visualisation
docs/               Documentation (INSTALL, USER_GUIDE, SCIENCE, …)
tests/              Unit tests
```

## Requirements

Python ≥ 3.11. See [docs/INSTALL.md](docs/INSTALL.md) for the
full dependency list and system libraries. Main third-party packages: `metview`, `scores`, `xarray`,
`pandas`, `matplotlib`, `Cartopy`.

> **Note**: the MARS, STVL and Quaver sources and the builder of the observation climatology need
> ECMWF services and do not work on external systems. The standard workflow with local files
> (`local_grib`, `local_gpt`) only needs Metview, which is open source.

