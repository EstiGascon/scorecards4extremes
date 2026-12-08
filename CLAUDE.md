# Instructions for Claude Code in this repository

Scorecards4Extremes: verification of extreme events (deterministic and ensemble) against
station observations. Full reference: docs/USER_GUIDE.md. How users request configs and
jobs: docs/CLAUDE_CONFIGS_AND_JOBS.md.

## Conventions
- model1 is the reference, model2 the evaluated system; scorecards show model2 vs model1.
- Create or change configs through a generator script in scripts/ (make_<experiment>.py),
  not by hand-editing many YAMLs. Generated configs carry a header naming their generator.
- Check data availability (MARS or FDB, dates, steps, members, units) before generating
  configs for a new experiment, and report gaps.
- Record every submitted job ID in configs/_<experiment>_launch_jobids.txt.
- Run Python with .venv/bin/python; tests: .venv/bin/python -m pytest tests -q.
- Jobs go through sbatch (scripts/submit_job_quaver.sh, launchers, watch_and_score.sh);
  interactive sessions are limited to 8 GB.

## Storage
- Never write GRIB, extracted data or large outputs under $HOME (small quota). Use the
  project space, e.g. /ec/vol/destine2/scorecards4extremes.

## Ask first
- Before submitting more than ~10 jobs, deleting files, or recomputing existing results.
- Before committing or pushing; work on a branch and open a pull request (main is protected).

## Writing
- Figure captions, documentation and slides: objective scientific tone, no promotional wording.
