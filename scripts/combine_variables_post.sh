#!/bin/bash
#SBATCH --job-name=combine_vars
#SBATCH --output=combine_vars_%j.out
#SBATCH --error=combine_vars_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --chdir=/home/moeg/scorecards4extremes

# Queued by watch_and_score.sh (S4E_POST_SCRIPT) after each variable's scoring
# job. Draws the combined multi-variable scorecard once every variable listed in
# $S4E_COMBINE_SPEC has been scored; earlier invocations exit quietly.
set -u
SPEC=${S4E_COMBINE_SPEC:?"set S4E_COMBINE_SPEC to the plot_combined_variables.py spec file"}
source /home/moeg/scorecards4extremes/.venv/bin/activate
python -u scripts/plot_combined_variables.py "$SPEC" --only-if-complete
