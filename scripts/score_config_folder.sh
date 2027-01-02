#!/bin/bash
#SBATCH --job-name=score_folder
#SBATCH --output=score_folder_%j.out
#SBATCH --error=score_folder_%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
# Score all the configs of a folder in one job, from data already extracted.
# For small data sets (each run up to about 6 GB of memory). A config without extracted data is not run.
# The log of each run is written to the output folder of its scores.
#
# Usage (from the main folder of the repository):  sbatch scripts/score_config_folder.sh <folder>
[[ -f run.py ]] || { echo "Submit this job from the main folder of the repository (the one with run.py)"; exit 2; }
FOLDER=${1:?'Usage: sbatch scripts/score_config_folder.sh <folder with configs>'}
export OMP_NUM_THREADS=1

score() {
    out=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['save']['output_directory'])" "$1")
    mkdir -p "$out"
    if .venv/bin/python scripts/check_extracted.py "$1" > "$out/run.log" 2>&1 \
            && .venv/bin/python -u run.py "$1" >> "$out/run.log" 2>&1; then
        echo "OK      $1"
    else
        echo "FAILED  $1  (see $out/run.log)"; return 1
    fi
}
export -f score
find "$FOLDER" -name '*.yaml' | sort | xargs -P 14 -I{} bash -c 'score "$1"' _ {}
