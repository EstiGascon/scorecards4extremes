#!/bin/bash
# Launch all 12 iekm-vs-j5j2 deterministic configs (4 variables x 3 regions):
# chunked extraction (N=3) + watcher (auto-merge + auto-score) each, plus a
# combine-region poller per variable for the nhextrop+tropics pair.
set -u
cd "$(dirname "$0")/.." || exit 1
TRACK="configs/_iekmvsj5j2_launch_jobids.txt"
: > "$TRACK"
N=3

VARS=(mn2t mx2t mx10ff tp24)
REGIONS=(europe nhextrop tropics)

launch_one () {
    local name=$1
    local cdir="configs/_chunks/${name}"
    : > "$cdir/job_ids.txt"
    for i in $(seq 0 $((N - 1))); do
        id=$(sbatch --parsable scripts/submit_job_quaver.sh "$cdir/${name}_chunk${i}.yaml")
        echo "$id" >> "$cdir/job_ids.txt"
        echo "CHUNK $id $name chunk$i" | tee -a "$TRACK"
    done
    wout=$(sbatch --parsable --export=ALL,S4E_MERGE_CHUNKS="$N" \
        scripts/watch_and_score.sh "configs/deterministic/${name}.yaml" "$N")
    echo "WATCHER $wout $name" | tee -a "$TRACK"
}

for var in "${VARS[@]}"; do
    for region in "${REGIONS[@]}"; do
        thr=p1obsclim
        [[ "$var" != "mn2t" ]] && thr=p99obsclim
        name="config_${var}_method3_quaverextract_${thr}_iekmvsj5j2_MayNov2026_${region}"
        echo "=== $name ==="
        launch_one "$name"
    done

    # combine NH extratropics + tropics into one 4-column scorecard, once both finish
    thr=p1obsclim
    [[ "$var" != "mn2t" ]] && thr=p99obsclim
    nh_cfg="configs/deterministic/config_${var}_method3_quaverextract_${thr}_iekmvsj5j2_MayNov2026_nhextrop.yaml"
    tr_cfg="configs/deterministic/config_${var}_method3_quaverextract_${thr}_iekmvsj5j2_MayNov2026_tropics.yaml"
    out_dir="results/${var}_method3_quaverextract_${thr}_iekmvsj5j2_MayNov2026_nhextrop_tropics"
    cid=$(sbatch --parsable scripts/combine_region_watcher.sh "$nh_cfg" "$tr_cfg" "$out_dir")
    echo "COMBINE $cid $var ($nh_cfg + $tr_cfg -> $out_dir)" | tee -a "$TRACK"
done
