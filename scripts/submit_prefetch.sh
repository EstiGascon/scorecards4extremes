#!/bin/bash
#SBATCH --job-name=scorecards_prefetch
#SBATCH --output=prefetch_%j.out
#SBATCH --error=prefetch_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --chdir=/home/moeg/scorecards4extremes

# ==============================================================================
# Pre-fetches a date SUBSET of an ensemble quaver_extract chunk into its _tmp
# cache concurrently with that chunk's own (already-running) run.py job, to
# get multiple MARS/tape-mover requests in flight at once instead of one
# sequential queue of per-date requests. See scripts/prefetch_ensemble_dates.py
# for why this is safe to run alongside the owning chunk job.
#
# Usage:
#   sbatch scripts/submit_prefetch.sh <config.yaml> <start_date> <end_date>
# ==============================================================================

echo "=========================================="
echo "Scorecards4Extremes — Prefetch Job"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $HOSTNAME"
echo "Start time: $(date)"
echo ""

CONFIG=${1:?'Usage: sbatch submit_prefetch.sh <config.yaml> <start_date> <end_date>'}
START=${2:?'Usage: sbatch submit_prefetch.sh <config.yaml> <start_date> <end_date>'}
END=${3:?'Usage: sbatch submit_prefetch.sh <config.yaml> <start_date> <end_date>'}

export TMPDIR=/ec/res4/scratch/$USER/tmp
mkdir -p $TMPDIR
export METVIEW_PYTHON_START_TIMEOUT=120

_TB="/usr/local/apps/ecmwf-toolbox/2026.04.0.0/GNU/8.5"
export PATH="${_TB}/bin:$PATH"
export ECMWF_TOOLBOX_DIR="${_TB}"
export ECCODES_DIR="${_TB}"
export ECCODES_PYTHON_USE_FINDLIBS="1"
export FINDLIBS_DISABLE_PACKAGE="yes"
export MAGICS_DIR="${_TB}"
export MAGPLUS_HOME="${_TB}"
export MAGPLUS_DEV="OFF"
export MAGPLUS_INFO="OFF"
export METVIEW_DIR="${_TB}"
export FDB5_DIR="${_TB}"
export ODC_DIR="${_TB}"

source "/home/moeg/scorecards4extremes/.venv/bin/activate"
export PYTHONPATH="/usr/local/apps/vtb/1.3.3/lib/python3.12/site-packages:${PYTHONPATH}"

echo "Running: python scripts/prefetch_ensemble_dates.py $CONFIG $START $END"
echo ""
python -u scripts/prefetch_ensemble_dates.py "$CONFIG" "$START" "$END"
exit_code=$?

echo ""
echo "=========================================="
echo "Prefetch job completed with exit code: $exit_code"
echo "End time: $(date)"
echo "=========================================="
exit $exit_code
