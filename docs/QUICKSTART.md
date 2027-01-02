# Scorecards4Extremes — Quick Start

Get your first scorecard running in 5 steps.

---

## Prerequisites

- Python ≥ 3.11 with the project virtual environment set up (see [INSTALL.md](INSTALL.md))
- GRIB forecast files of two models, one file per initial date (00 UTC); see the file names in [§4 of the User Guide](USER_GUIDE.md#step-1--read-data)
- Observation files in Geopoints format, one per valid time; see [§14 of the User Guide](USER_GUIDE.md#14-observation-data-format--gpt--geopoints) for the format and a conversion script
- GRIB files of the land-sea mask and of the sub-grid standard deviation of orography (`sdfor`), and for temperature the orography of each model. They are only needed by the coastal filter, the terrain classes and the lapse-rate correction, which can be switched off
- **Ensemble runs** additionally require ≥ 64 GB RAM; use a batch/HPC system if your laptop has less

---

## Try it first with synthetic data

The example needs the Python environment and Metview, but no data of your own. From the main folder of the repository:

```bash
source .venv/bin/activate
python examples/make_example_data.py
python run.py examples/config_example_synthetic.yaml
```

The first command writes forecasts of two models, observations and static fields to `examples/data/`; the second
makes the scorecards in `examples/results/`. It takes about two minutes, most of it in the extraction with Metview.
The fields are random: `model_B` has smaller errors than `model_A` by construction, so most cells are blue.
The files in `examples/data/` also show the names and formats that the tool expects.

---

## Step 1 — Pick a config template

Choose the closest template for your use case:

| Template | Variable | Threshold | Mode |
|----------|----------|-----------|------|
| `configs/deterministic/config_2t_local_p99obsclim.yaml` | 2 m temperature | p99 warm | deterministic |
| `configs/deterministic/config_2t_local_p1obsclim.yaml` | 2 m temperature | p1 cold | deterministic |
| `configs/deterministic/config_tp24_local_p99obsclim.yaml` | 24 h precipitation | p99 heavy | deterministic |
| `configs/deterministic/config_10ff_local_p99obsclim.yaml` | 10 m wind speed | p99 strong | deterministic |
| `configs/ensemble/config_2t_ens_local_p99obsclim.yaml` | 2 m temperature | p99 warm | ensemble |
| `configs/ensemble/config_tp24_ens_local_p99obsclim.yaml` | 24 h precipitation | p99 heavy | ensemble |

The templates in `configs/` contain paths of the ECMWF systems. Outside ECMWF start from the
example, which has no ECMWF dependencies:

```bash
cp config_example.yaml my_run.yaml
```

Or copy an existing experiment template:

```bash
cp configs/deterministic/config_tp24_local_p99obsclim.yaml my_run.yaml
```

---

## Step 2 — Edit the key fields

Open `my_run.yaml` and change these. **Model 1 is the reference and model 2 the evaluated system**: the
scorecards show whether model 2 is better or worse than model 1.

```yaml
start_date: "2024-01-01"          # ← your verification period start
end_date:   "2024-12-31"          # ← your verification period end

read_data:
  forecast_model1:
    name: "reference"              # ← short label of the reference (file names, plot titles)
    local_grib:
      path: "/data/forecasts/model1" # ← path to model 1 GRIB files

  forecast_model2:
    name: "my_model"               # ← short label of the evaluated model
    local_grib:
      path: "/data/forecasts/model2" # ← path to model 2 GRIB files

  local_gpt:
    path: "/data/observations"       # ← path to the observation files

auxiliary_fields:                    # ← paths of the static fields (see Prerequisites)
  sdfor_path: "/data/aux/sdfor.grib"
  lsm_path:   "/data/aux/lsm.grib"

extract_points:
  output_path: "/data/extracted_points/my_run"  # ← forecasts and observations at the stations (can be large)

save:
  output_directory: "./results/my_run"      # ← where to save results
```

Everything else can stay at the template defaults for a first run. If you do not have the static
fields, set `filter.remove_coastal_stations: false` and `filter.orography_type: null`, and for
temperature `preprocess.lapse_rate_correction: false`.

---

## Step 3 — Run (interactive, small test)

For a quick check over a few dates (set `end_date` a few days after `start_date`):

```bash
cd /path/to/scorecards4extremes
source .venv/bin/activate
python run.py my_run.yaml
```

This runs all the steps in the current terminal. If a date has no forecast file, the run stops after
the extraction with the list of dates and reasons; the other dates are kept and are not extracted again.

For the full period, extend `end_date` and use another `extract_points.output_path` (or set
`skip_extraction_if_exists: false`): with `skip_extraction_if_exists: true` the extracted files of the
short test are used again, and the log only gives a warning with the dates that have no data.

---

## Step 4 — Run (batch, full period)

For the full verification period, submit as a SLURM job:

```bash
sbatch scripts/submit_job.sh my_run.yaml
```

Monitor progress:

```bash
squeue -u $USER
tail -f scorecards_<JOBID>.out
```

---

## Step 5 — View results

Output files appear in `save.output_directory`. For a precipitation run with a percentile threshold:

```
./results/my_run/
├── heatmap_smooth_twMAE_tp24_reference_vs_my_model_all_conditions.png   ← one scorecard per score
├── heatmap_smooth_panel_tp24_reference_vs_my_model_all_conditions.png   ← four scores in one figure (ensemble mode)
├── line_plots/                                                          ← both models against lead time and season
├── scores_by_leadtime_tp24_99th_DJF_flat.csv                            ← scores per forecast day
├── overall_scores_tp24_99th_DJF_flat.csv                                ← means over the forecast days
├── settings_tp24_99th_DJF_flat.json                                     ← settings that produced the scores
└── observation_counts_tp24.csv                                          ← sample size of each condition
```

> `all_conditions` is replaced by the season when the run has a single season and terrain class.
> Seasons and terrain classes are the columns **within** each figure, not separate files.
> With `heatmap_style: "normal"` the `_smooth` part is dropped.

How to read a scorecard:

- Rows are forecast days; columns are terrain classes and seasons.
- The number in the centre is the difference of model 2 with respect to model 1, in %.
- **Blue: model 2 is better. Red: model 1 (the reference) is better.**
- **Black border: the difference is statistically significant** at the level of `bootstrap.confidence_level`.
- Small numbers: number of observed events (top right) and score of model 2 (bottom right).

---

## Common next steps

### Re-run only the plots (no re-extraction or re-scoring)

Set both skip flags in the config and rerun:

```yaml
skip_extraction_if_exists: true
skip_scoring_if_exists:    true
```

Then change the `plot:` section and run again:

```bash
.venv/bin/python run.py my_run.yaml
```

### Run diagnostic Q-Q plots

```bash
.venv/bin/python diagnostics/qq/plot_qq_extremes.py \
  --config my_run.yaml \
  --day 3 --season DJF --orog complex
```

### Run detailed diagnostics (22-plot set)

```bash
sbatch scripts/submit_diagnose.sh my_run.yaml --day 3 --season DJF --orog complex
```

### Switch to ensemble mode

Change these fields in the config:

```yaml
mode: "ensemble"
steps: [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]

scores:
  ensemble:
    - "twCRPS"
    - "fCRPS"
    - "Brier"
    - "BSS"
    - "tw_quantile_score"
    - "extreme_spread_skill_ratio"
```

`ensemble.n_members` gives the number of perturbed members and `ensemble.include_control` whether the
control forecast is used (see [§11 of the User Guide](USER_GUIDE.md#11-ensemble-mode)). A long period with
50 members can need several jobs (see [COMPUTING.md](COMPUTING.md)).

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|-------------|-----|
| `... dates could not be extracted` | Missing or incomplete forecast files | Read the reason given for each date. If the forecasts do not exist, list the dates in `extract_points.allow_missing_dates` |
| `was extracted with other settings` | The files in `extract_points.output_path` belong to another configuration | Use another `output_path`, or `skip_extraction_if_exists: false` |
| `was made with other settings` | The scores in `save.output_directory` belong to another configuration | Use another `output_directory`, or `skip_scoring_if_exists: false` |
| `cannot be read as a Geopoints file` | Wrong observation file format | See [§14 of the User Guide](USER_GUIDE.md#14-observation-data-format--gpt--geopoints) |
| `no data after the filters` | Season, terrain or area without stations | Try `season: null` and `orography_type: null` first |
| Empty cells in the scorecard | Too few events | Use a lower percentile or a longer period |
| Memory error in interactive | > 8 GB needed | Use `sbatch scripts/submit_job.sh` instead |
| Job killed before finishing | Ensemble needs > 48h | See `docs/COMPUTING.md` for restart strategy |
