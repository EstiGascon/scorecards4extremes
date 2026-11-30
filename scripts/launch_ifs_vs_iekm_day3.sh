#!/bin/bash
# Launch the 4 IFS-oper vs iekm day-3 NH-extratropics configs: 12 extraction
# chunks + 1 watcher (merge + score) each. Every watcher queues
# combine_variables_post.sh after its scoring job; the last one to finish draws
# the combined ETS / PSS / twMAE scorecard.
# Configs come from scripts/make_ifs_vs_iekm_day3_DecNov2026.py.
set -u
cd "$(dirname "$0")/.." || exit 1
TRACK="configs/_ifsvsiekm_day3_launch_jobids.txt"
N=12
SPEC="configs/_combine/ifsvsiekm_day3_DecNov2026_nhextrop.yaml"

echo "# $(date -u +%FT%TZ) IFS oper vs iekm, day 3, NH extratropics, inits 2025-11-28..2026-11-27" >> "$TRACK"

for var in mx2t tp24 mx10ff mn2t; do
    thr=p99obsclim
    [[ "$var" == "mn2t" ]] && thr=p1obsclim
    name="config_${var}_method3_quaverextract_${thr}_ifsvsiekm_day3_DecNov2026_nhextrop"
    cdir="configs/_chunks/${name}"
    : > "$cdir/job_ids.txt"
    for i in $(seq 0 $((N - 1))); do
        id=$(sbatch --parsable scripts/submit_job_quaver.sh "$cdir/${name}_chunk${i}.yaml")
        echo "$id" >> "$cdir/job_ids.txt"
        echo "CHUNK $id $name chunk$i" | tee -a "$TRACK"
    done
    wid=$(sbatch --parsable \
        --export=ALL,S4E_POST_SCRIPT="$PWD/scripts/combine_variables_post.sh",S4E_COMBINE_SPEC="$PWD/$SPEC" \
        scripts/watch_and_score.sh "configs/deterministic/${name}.yaml" "$N")
    echo "WATCHER $wid $name" | tee -a "$TRACK"
done
