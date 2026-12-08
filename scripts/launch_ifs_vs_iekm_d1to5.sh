#!/bin/bash
# Launch the IFS-oper vs iekm days 1-5 NH-extratropics configs (MayNov2026):
# 7 extraction chunks (days 1, 2, 4, 5; day 3 is linked) + 1 watcher (merge +
# score) per variable; mn2t is scored on the mx2t extraction.
# Configs come from scripts/make_ifs_vs_iekm_d1to5_MayNov2026.py.
set -u
cd "$(dirname "$0")/.." || exit 1
TRACK="configs/_ifsvsiekm_d1to5_launch_jobids.txt"
LABEL="MayNov2026"
# Deterministic extraction peaks at a few GB and <1 CPU (MARS-bound).
CHUNK_RES="--cpus-per-task=2 --mem=16G"

echo "# $(date -u +%FT%TZ) IFS oper vs iekm, days 1-5, NH extratropics, inits 2026-05-12..2026-11-25" >> "$TRACK"

for var in mx2t tp24 mx10ff; do
    name="config_${var}_method3_quaverextract_p99obsclim_ifsvsiekm_d1to5_${LABEL}_nhextrop"
    cdir="configs/_chunks/${name}"
    N=$(ls "$cdir"/${name}_chunk*.yaml | wc -l)
    : > "$cdir/job_ids.txt"
    for i in $(seq 0 $((N - 1))); do
        id=$(sbatch --parsable $CHUNK_RES scripts/submit_job_quaver.sh "$cdir/${name}_chunk${i}.yaml")
        echo "$id" >> "$cdir/job_ids.txt"
        echo "CHUNK $id $name chunk$i" | tee -a "$TRACK"
    done
    wid=$(S4E_CHUNK_RES="$CHUNK_RES" sbatch --parsable --export=ALL \
          scripts/watch_and_score.sh "configs/deterministic/${name}.yaml" "$N")
    echo "WATCHER $wid $name" | tee -a "$TRACK"
done

src="configs/deterministic/config_mx2t_method3_quaverextract_p99obsclim_ifsvsiekm_d1to5_${LABEL}_nhextrop.yaml"
tgt="configs/deterministic/config_mn2t_method3_quaverextract_p1obsclim_ifsvsiekm_d1to5_${LABEL}_nhextrop.yaml"
sid=$(sbatch --parsable --export=ALL scripts/score_from_shared_extraction.sh "$src" "$tgt")
echo "SHARED-SCORE $sid mn2t on mx2t extraction" | tee -a "$TRACK"
