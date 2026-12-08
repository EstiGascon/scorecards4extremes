# Creating configs and running jobs with Claude Code

This guide explains how to set up and run new Scorecards4Extremes verifications by giving
instructions to Claude Code, without editing YAML files or writing SLURM commands yourself.
For the meaning of each config key, score and threshold method, see
[USER_GUIDE.md](USER_GUIDE.md); this document is about **how to ask** for the work and **what
to check** before and after.

---

## Contents

1. [What Claude can do in this repository](#1-what-claude-can-do-in-this-repository)
2. [Setting up](#2-setting-up)
3. [How a new experiment is built](#3-how-a-new-experiment-is-built)
4. [What to tell Claude: the request checklist](#4-what-to-tell-claude-the-request-checklist)
5. [Example requests](#5-example-requests)
6. [Reviewing the configs before launch](#6-reviewing-the-configs-before-launch)
7. [Launching, monitoring and recovering jobs](#7-launching-monitoring-and-recovering-jobs)
8. [Results, scorecards and figure text](#8-results-scorecards-and-figure-text)
9. [Known pitfalls to mention up front](#9-known-pitfalls-to-mention-up-front)
10. [Working habits that help](#10-working-habits-that-help)
11. [Quick reference](#11-quick-reference)

---

## 1. What Claude can do in this repository

Claude Code works directly in your clone of the repository on the ECMWF HPC. It reads the
code and existing configs, runs shell commands (MARS listings, `sbatch`, `squeue`, `sacct`),
writes files and reports back. In practice it can:

- check whether the forecast and observation data you want exist (MARS / FDB listings);
- write a **config generator script** and produce all the configs for an experiment
  (variables × regions × periods), including the extraction chunks;
- submit extraction chunks, a watcher that merges and scores them, and the final
  multi-variable scorecard;
- monitor jobs, diagnose failures from the `.out`/`.err` logs and resubmit;
- re-score or re-plot an existing extraction with a different region, orography split,
  threshold or score list, without retrieving data again;
- run the diagnostic tools for one cell of a scorecard;
- draft figure captions and descriptions in an objective scientific style.

Claude asks before actions that are costly or hard to undo (large job submissions,
deleting files, committing). You stay in control of what is launched.

---

## 2. Setting up

1. **Start Claude Code in the repository root** (the directory containing `run.py`), either
   with the `claude` command in a terminal on the HPC or through the VS Code extension
   connected to the HPC. Claude only sees files under the directory it is started in.
2. **Python environment.** The pipeline runs with `.venv/bin/python` (see
   [INSTALL.md](INSTALL.md)). If the environment is missing, ask: *"Set up the .venv
   following docs/INSTALL.md."*
3. **Your own clone.** The batch scripts in `scripts/` set
   `#SBATCH --chdir=/home/moeg/scorecards4extremes`, the maintainer's clone. If you work in
   your own clone, ask once: *"Adapt the --chdir and REPO_ROOT paths in the submit and
   watcher scripts to my clone."*
4. **Permissions.** Claude Code asks for approval before running commands. You can approve
   commands one by one, or allow routine read-only ones (`squeue`, `sacct`, `ls`, `grep`)
   permanently when prompted.
5. **Project conventions (`CLAUDE.md`).** The file [`CLAUDE.md`](../CLAUDE.md) at the
   repository root is read automatically at the start of every Claude Code session. It holds
   the conventions of this project — model1 = reference, configs via generator scripts, job-ID
   logs, no large data under `$HOME`, ask before large submissions, deletions or commits,
   objective tone in figure text — so you do not need to repeat them in each request. Edit it
   like any other file if the conventions change; keep it short.

---

## 3. How a new experiment is built

Knowing the structure helps you read what Claude proposes. A typical experiment
(e.g. "model A vs model B, four variables, one year, NH extratropics") consists of:

| Piece | Where | Purpose |
|-------|-------|---------|
| Generator script | `scripts/make_<experiment>.py` | Writes all configs of the experiment from one place. To change something, Claude edits the generator and re-runs it — the YAMLs are outputs. |
| Base configs | `configs/deterministic/` or `configs/ensemble/` | One per variable (and region/period). Defines models, period, threshold, filters, scores, output paths. |
| Chunk configs | `configs/_chunks/<config name>/` | The same config split into date ranges, so the data retrieval runs as parallel jobs. |
| Combine specs | `configs/_combine/` | Which results go into the multi-variable scorecard (`scripts/plot_combined_variables.py`). |
| Launcher | `scripts/launch_<experiment>.sh` | Submits the chunk jobs and one watcher per variable; logs job IDs. |
| Watcher | `scripts/watch_and_score.sh` | Waits for the chunks, resubmits failed ones, merges the extractions, submits scoring and plotting, then the combined scorecard. |
| Job log | `configs/_<experiment>_launch_jobids.txt` | Every submitted job ID, with a time stamp. |
| Outputs | `extracted_points/<name>/`, `results/<name>/` | Extracted forecast/observation pairs (parquet) and score CSVs + heatmaps. |

Names follow the pattern
`config_<variable>_<method/backend>_<threshold>_<model1>vs<model2>_<period>_<region>.yaml`,
e.g. `config_mx2t_method3_quaverextract_p99obsclim_ifsvsiekm_day3_AprMar2026_nhextrop.yaml`.
Each generated config starts with a comment header stating what it compares and which
script generated it.

---

## 4. What to tell Claude: the request checklist

The more of these points you state, the fewer questions Claude has to ask and the fewer
assumptions it makes. If you leave one out, Claude will either use the repository default
(and say so) or ask.

**Models**
- Model 1 (reference) and model 2 (evaluated): name as you want it on the plots, and how to
  retrieve it — e.g. IFS operational (`class=od`, `expver=0001`), a research experiment
  (`class=rd`, `expver=iekm`), an ensemble experiment, AIFS.
- Whether an experiment is archived in **MARS or only in FDB** (FDB-only experiments need a
  different retrieval and may be purged).
- Model resolution, if not standard (it selects the land-sea mask and orography files).
- For ensembles: the number of members of each system, and whether the control is included.

**Variables and thresholds**
- Variables: `2t`, `mx2t`, `mn2t`, `tp24`, `10ff`, `mx10ff` (or CAMS species, see the user
  guide).
- Extreme definition: percentile and direction, e.g. "p99 above" for heat, wind and
  precipitation, "p1 below" for cold. The default threshold method is the per-station,
  per-month observation climatology (`local_obs_climatology`).

**Period and lead times**
- Whether your dates are **initialisation** or **valid** dates. ("Valid December–November"
  for day 3 means initialisations from 28 November.)
- Forecast days or lead times (e.g. "day 3 only", "days 1–5", "days 1–10").
- Known gaps or changes inside the period (missing dates, an operational cycle change).

**Domain and stratification**
- Region: `europe`, `nh_extratropics`, `tropics`, `nh_extratropics_tropics`,
  `north_america`, `france` (new boxes can be added).
- Orography split (default `flat` 0–40 m, `hilly` 40–120 m, `complex` > 120 m terrain
  complexity) and whether seasons are pooled or split (DJF/MAM/JJA/SON).
- Whether coastal stations are kept (usually removed; kept for wind).

**Scores and outputs**
- Deterministic (ETS, PSS, SEDI, twMAE, …) or ensemble (twCRPS, BSS, CRPSS, twQS, …), and
  which ones go into the final multi-variable scorecard.
- Bootstrap sample size (200 for quick looks, 1000 for publication).
- Whether you want the combined scorecard figure and caption at the end.

**Practical constraints**
- Where large data may be written (project space, never `$HOME`).
- Whether jobs may be submitted straight away or only after you review the configs.

---

## 5. Example requests

These can be pasted and adapted. Plain language works; precise wording is not required.

### 5.1 New deterministic comparison

> Create a new deterministic comparison: IFS operational (od, 0001) as model 1 vs the
> research experiment iekm (rd, iekm) as model 2. Variables mx2t > p99, mn2t < p1,
> tp24 > p99 and mx10ff > p99 (keep coastal stations for mx10ff), per-station obs
> climatology thresholds. Valid dates December 2025 to November 2026, day 3 only,
> NH extratropics, orography flat/hilly/complex, seasons pooled. Scores ETS, PSS, SEDI,
> twMAE, bias, MAE, RMSE, bootstrap 200. Write a generator script, show me the configs,
> and do not submit until I confirm. At the end I want the ETS/PSS/twMAE multi-variable
> scorecard.

### 5.2 New ensemble comparison

> Set up an ensemble comparison of the 50-member experiment X (class rd, expver abcd,
> perturbed members only) against the operational ENS (50 perturbed members, control
> excluded) for mx2t > p99 and 10ff > p99, Europe, February–October 2026, days 1–10.
> Scores twCRPS, fCRPS, BSS, CRPSS, twQS, spread-skill. First check in MARS that all
> dates and members exist for both systems and tell me what is missing.

### 5.3 Check data availability only

> Before creating anything: check whether expver jcfi has 2t, mx2t, mn2t, tp and 10u/10v
> for every init date from 1 February to 31 October 2026, steps up to 120 h. Is it in
> MARS or FDB only? List missing dates and the units of tp.

### 5.4 Extend or shorten a period

> The iekm experiment now runs until 30 November 2026. Extend the IFS vs iekm day-3
> configs to that date, reusing the existing extraction chunks, and only retrieve the new
> dates.

### 5.5 Re-score an existing extraction (no new retrieval)

> Using the existing mx2t extraction of the AIFS vs IFS full-year run, add a scoring run
> restricted to Europe with seasons split. Do not re-extract.

### 5.6 Add a variable to an existing experiment

> Add tp24 > p99 to the AIFS v2 vs jcfi experiment with the same settings as the other
> variables, and include it in the combined scorecard.

### 5.7 Re-plot only

> Re-plot the combined scorecard of the IFS vs iekm day-3 run with twMAE colour limits of
> ±30 % and the variables in the order mx2t, mn2t, tp24, mx10ff. Do not recompute scores.

### 5.8 Diagnose one cell of a scorecard

> In the IFS vs iekm day-3 scorecard, mn2t complex terrain shows a large twMAE
> improvement. Run the deterministic diagnostic for that cell and explain which component
> (hits, misses, false alarms) drives it.

### 5.9 Status and failures

> Check the status of the jobs I launched yesterday for the jcfi experiment. If any chunk
> failed, find out why from the logs, fix the cause and resubmit only what is needed.

### 5.10 Figure caption and text

> Write the figure caption and a short description of the combined scorecard for a
> report, objective tone, stating the period, region, thresholds, scores and how to read
> the colours and significance markers.

---

## 6. Reviewing the configs before launch

Ask Claude to show you a summary before submitting (*"summarise the generated configs in a
table"*). Check in particular:

- **Models:** `class`, `expver`, `stream`, `type` of both models, and which one is model 1
  (reference) and model 2 (evaluated). Swapping them flips the colours of every scorecard.
- **Dates:** `start_date` / `end_date` are **initialisation** dates; check they give the
  valid period you intend for the chosen forecast days.
- **Forecast days / lead times** and `lead_time_frequency` (6-hourly by default).
- **Threshold:** method, percentile, `event_type` (`above`/`below`), and the climatology
  `parameter` matching the variable (e.g. `mx2t` files for mx2t, `mn2t` for mn2t).
- **Region and filters:** `area`, orography ranges, `remove_coastal_stations`, season.
- **Units:** `unit_conversion_factor` for each model (precipitation in m vs mm is a common
  difference between systems).
- **Auxiliary fields:** land-sea mask and orography files matching each model's resolution.
- **Output paths:** `extract_points.output_path` and `save.output_directory` must be unique
  to this experiment, so nothing existing is overwritten.
- **Reuse flags:** `skip_extraction_if_exists` / `skip_scoring_if_exists` — useful for
  restarts, but they also mean an old output with the same name will be silently reused.
- **Job size:** number of chunks and resources per job.

---

## 7. Launching, monitoring and recovering jobs

**Launching.** Claude submits through the launcher (or `sbatch scripts/submit_job_quaver.sh
<config>` for a single config) and appends every job ID to
`configs/_<experiment>_launch_jobids.txt`. A launch typically creates:

- N extraction chunk jobs per variable (data retrieval, MARS-bound, small memory);
- one watcher per variable (1 GB, waits up to 48 h);
- after the chunks: a merge + scoring job, then the combined-scorecard job.

**Monitoring.** Ask *"What is the status of the <experiment> jobs?"*. Claude reads the job
log file and uses `squeue` / `sacct` to report what is pending, running, finished or
failed, and how far the extraction has progressed. You can also ask it to check
periodically.

**Recovering.** The watcher resubmits chunks that did not finish cleanly (e.g. time limit);
they resume from their per-date cache. For other failures ask Claude to read the
`scorecards_<jobid>.out/.err` or `watch_<jobid>.out` logs. Common causes:

| Symptom in the log | Usual cause |
|--------------------|-------------|
| MARS: no data / missing fields | date or step not archived, wrong `expver`/`class`, FDB-only experiment |
| `Disk quota exceeded` | data or logs written under `$HOME` |
| Out of memory (`OUT_OF_MEMORY`) | scoring job with too little memory for a large ensemble |
| No rows after filtering | region, orography or season leaves no stations; wrong area name |
| Scores all NaN for one model | unit mismatch or all values outside the QC range |

**Cleaning up.** Log files accumulate in the repository root. Ask *"remove the old .out,
.err and ecsbatch.log files"* when they are no longer needed.

---

## 8. Results, scorecards and figure text

- Per-variable heatmaps and CSVs are written to `results/<name>/`
  (`heatmap_smooth_<score>_<variable>_<model1>_vs_<model2>_all_conditions.png`).
- Combined multi-variable scorecards are written where the `_combine` spec says; Claude
  reports the path when the last job finishes.
- To view figures from VS Code, open them from the file explorer; ask Claude for the path
  if you are unsure where they are.
- Ask Claude to explain how to read any figure, or to write a caption. State the audience
  (report, slide, paper) and the length you want.
- For the meaning and definition of every score (including the reference climatologies of
  BSS/CRPSS and the twQS levels), see [USER_GUIDE.md § 8](USER_GUIDE.md#8-verification-scores).

---

## 9. Known pitfalls to mention up front

Telling Claude about these in the first request avoids wasted runs:

- **FDB-only experiments.** Some research experiments are only in FDB, not MARS, and can be
  purged. Say so, or ask Claude to check where the data are.
- **Units differ between systems** (e.g. precipitation in m for one model, mm for another).
- **Operational changes inside the period.** The operational IFS changed on 12 May 2026; an
  "IFS operational" reference spanning that date mixes two model versions.
- **Missing dates** in one model: scores are computed on the dates both models and the
  observations have.
- **Initialisation vs valid dates** (see § 4).
- **Ensemble sizes:** compare ensembles of the same size, or say which members to use
  (e.g. exclude the control).
- **Storage:** never write GRIB or extracted data under `$HOME`; the `$HOME` quota is small.
- **Recomputation:** if a code change does not need to be applied to existing results, say
  *"do not recompute anything"*.

---

## 10. Working habits that help

- **One experiment per request**, with the checklist of § 4. Follow-up changes ("also add
  Europe") are fine in the same session.
- **Ask for a plan first** for anything large: *"Tell me what you would generate and how
  many jobs you would submit, then wait."*
- **Prefer a generator script.** If you need to change 40 configs later, one edit in the
  generator is safer than 40 YAML edits. Claude does this by default.
- **Ask Claude to verify** rather than assume: data availability, units, number of stations
  per region, event rates.
- **Keep sessions focused.** A long session is summarised automatically when it gets large;
  for a new topic, a new session is cleaner. Notes that matter later (job ID files, the
  generator script) stay in the repository.
- **Version control.** Claude does not commit or push unless you ask. When you do, ask for
  a branch and a pull request (`main` is protected).

---

## 11. Quick reference

| You want to… | Say something like… |
|--------------|---------------------|
| Start a new comparison | "Create configs for <model2> vs <model1>, <variables + thresholds>, <period>, <days>, <region>; show me before submitting." |
| Check data first | "Check in MARS/FDB that <expver> has <params> for <dates/steps>; list gaps and units." |
| Launch | "Submit the <experiment> configs with watchers and the combined scorecard." |
| Follow progress | "Status of the <experiment> jobs?" |
| Fix failures | "Find why job <id> failed and resubmit only what is needed." |
| Change region/stratification | "Re-score the existing extraction for <region>/<seasons>, no new retrieval." |
| Change a plot | "Re-plot <figure> with <change>; do not recompute." |
| Investigate a result | "Run the diagnostic for <variable>, day <d>, <orography> and explain the difference." |
| Get text | "Write the caption and description of <figure> for <audience>." |
| Clean up | "Remove old .out/.err/ecsbatch.log files." |
