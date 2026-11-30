#!/bin/bash
#SBATCH --job-name=combine_regions
#SBATCH --output=combine_%j.out
#SBATCH --error=combine_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --chdir=/home/moeg/scorecards4extremes

# ==============================================================================
# Polls until BOTH an NH-extratropics and a tropics scoring run have written
# their scores_by_leadtime CSV(s), then merges them into one 4-column
# (NH flat|hilly|complex|Tropics) scorecard via scripts/plot_combined_regions.py.
#
# The two regions are independent extractions (different area filters), each
# driven by its own chunk+watch_and_score.sh pipeline, so there is no single
# job ID to depend on here (watch_and_score.sh exits right after submitting
# the scoring job, it doesn't wait for it) -- polling on the actual output
# files is the robust way to know both sides are really done.
#
# Usage:
#   sbatch scripts/combine_region_watcher.sh <nh_config.yaml> <tropics_config.yaml> <output_dir>
# ==============================================================================
set -u
NH_CFG=${1:?"Usage: combine_region_watcher.sh <nh_config.yaml> <tropics_config.yaml> <output_dir>"}
TR_CFG=${2:?"Usage: combine_region_watcher.sh <nh_config.yaml> <tropics_config.yaml> <output_dir>"}
OUT_DIR=${3:?"Usage: combine_region_watcher.sh <nh_config.yaml> <tropics_config.yaml> <output_dir>"}

source "/home/moeg/scorecards4extremes/.venv/bin/activate"

results_dir () {
    python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('$1'))
print(cfg['save']['output_directory'])
"
}

NH_DIR=$(results_dir "$NH_CFG")
TR_DIR=$(results_dir "$TR_CFG")
VAR=$(python3 -c "import yaml; print(yaml.safe_load(open('$NH_CFG'))['variable'])")
# NH is split by orography (run_step9 writes one scores_by_leadtime file per
# type); a loose "any one file matches" glob is satisfied as soon as the FIRST
# orography type is written, racing ahead of the others still being written by
# the same job a few seconds later (seen 2026-11-21: combine fired on nh_flat
# alone and crashed on a missing nh_complex file). Require every configured
# orography type's file to exist before considering NH ready.
ORO_TYPES=$(python3 -c "import yaml; print(' '.join(yaml.safe_load(open('$NH_CFG'))['filter']['orography_type']))")

echo "$(date): waiting for scores in $NH_DIR (orography: $ORO_TYPES) and $TR_DIR (variable=$VAR)"

nh_is_ready () {
    local o
    for o in $ORO_TYPES; do
        compgen -G "$NH_DIR/scores_by_leadtime_${VAR}*_${o}.csv" > /dev/null || return 1
    done
    return 0
}

while true; do
    nh_ready=$(nh_is_ready && echo 1 || echo 0)
    tr_ready=$(compgen -G "$TR_DIR/scores_by_leadtime_${VAR}*.csv" > /dev/null && echo 1 || echo 0)
    if [[ "$nh_ready" == "1" && "$tr_ready" == "1" ]]; then
        break
    fi
    echo "$(date): nh_ready=$nh_ready tr_ready=$tr_ready -- still waiting"
    sleep 300
done

echo "$(date): both regions scored -- combining"
python -u scripts/plot_combined_regions.py "$NH_CFG" "$TR_CFG" "$OUT_DIR"
exit_code=$?
echo "$(date): combine finished with exit code $exit_code"
exit $exit_code
