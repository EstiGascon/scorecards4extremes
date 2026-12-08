#!/bin/bash
#SBATCH --job-name=seeps_quaver
#SBATCH --output=seeps_quaver_%j.out
#SBATCH --error=seeps_quaver_%j.out
#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --chdir=/home/moeg/scorecards4extremes
# Runs scripts/seeps_quaver_ifs_vs_iekm.py with the ECMWF quaver 3.6.4 stack.
# quaver 3.6.4 needs vtb 1.2.x (vtb 1.3.3, used by the extraction backends, is
# API-incompatible) and pytables, so this uses the system python3/3.12.11-01
# (which provides tables, psycopg, metview, eccodes) instead of the project venv.
# Usage: sbatch scripts/submit_seeps_quaver.sh compute m1|m2 START END | retrieve START END

# Minimal setup (avoid verbose output that might buffer)
export TMPDIR=/ec/res4/scratch/$USER/tmp
mkdir -p $TMPDIR
export METVIEW_PYTHON_START_TIMEOUT=120

# Set all env vars that ecmwf-toolbox/new module provides, explicitly.
# module load may fail silently on compute nodes due to module conflicts
# (ecmwf-toolbox conflicts with fdb, eccodes, atlas etc. that may be pre-loaded).
# Setting these directly ensures metview (a shell script) can find its components.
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
export PATH=/usr/local/apps/python3/3.12.11-01/bin:$PATH
export PYTHONPATH="/usr/local/apps/vtb/1.2.6/lib/python3.12/site-packages:${PYTHONPATH:-}"
/usr/local/apps/python3/3.12.11-01/bin/python3 -u scripts/seeps_quaver_ifs_vs_iekm.py "$@"
