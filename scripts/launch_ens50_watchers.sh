#!/bin/bash
# ==============================================================================
# For every extraction group printed by make_ocean_ens50_configs.py:
#   submit its 4 chunk configs, record their job IDs in job_ids.txt,
#   and start scripts/watch_and_score.sh (merge + scoring + combined plot).
#
# Usage (from the repo root, on the login node):
#   python scripts/make_ocean_ens50_configs.py > configs/_ocean_ens50_jobs.txt
#   bash scripts/launch_ens50_watchers.sh configs/_ocean_ens50_jobs.txt
# ==============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

JOBS=${1:?'Usage: bash scripts/launch_ens50_watchers.sh <jobs_file.txt>'}
N_CHUNKS=4

while IFS='|' read -r owner extras post; do
    owner=${owner//[[:space:]]/}; post=${post//[[:space:]]/}   # strip spaces (paths contain none)
    [[ -z $owner ]] && continue
    cdir="configs/_chunks/$owner"
    echo "=== $owner"

    : > "$cdir/job_ids.txt"
    for i in $(seq 0 $((N_CHUNKS - 1))); do
        id=$(sbatch --parsable scripts/submit_job_quaver.sh "$cdir/${owner}_chunk${i}.yaml")
        echo "${id%%;*}" >> "$cdir/job_ids.txt"
        echo "  chunk$i: job ${id%%;*}"
    done

    # $extras deliberately unquoted: space-separated list of extra configs
    sbatch --export=ALL,S4E_POST_SCRIPT="$post" \
        scripts/watch_and_score.sh "configs/ensemble/$owner.yaml" "$N_CHUNKS" $extras
done < "$JOBS"