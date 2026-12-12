#!/bin/bash
# Launch the 4 IFS-oper vs iekm day-3 NH-extratropics configs of one period:
# extraction chunks + 1 watcher (merge + score) per variable; mn2t is scored on
# the mx2t extraction. Chunks whose output already exists (e.g. linked from
# another period) are not resubmitted. Every scoring job is followed by
# combine_variables_post.sh, and the last one to finish draws the scorecards.
# Configs come from scripts/make_ifs_vs_iekm_day3_DecNov2026.py --period <period>.
#
# Usage: scripts/launch_ifs_vs_iekm_day3.sh <period> [<variant>]   (e.g. AprMar2026)
#   variant tp24conservative: only tp24 (MIR grid-box-average to 0.1 deg); the
#   combined figures reuse the existing mn2t/mx2t/mx10ff results.
set -u
PERIOD=${1:?"usage: launch_ifs_vs_iekm_day3.sh <period> [<variant>]  (e.g. AprMar2026, DecNov2026)"}
VARIANT=${2:-}
cd "$(dirname "$0")/.." || exit 1
TRACK="configs/_ifsvsiekm_day3_launch_jobids.txt"
STEM="configs/_combine/ifsvsiekm_day3_${PERIOD}_nhextrop${VARIANT:+_$VARIANT}"
case "$VARIANT" in
    "")               VARS="mx2t tp24 mx10ff"; VTAG="" ;;
    tp24conservative) VARS="tp24";             VTAG="_gba01" ;;
    *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
SPECS="$PWD/$STEM.yaml $PWD/${STEM}_twMAE.yaml $PWD/${STEM}_ETS.yaml"
# Deterministic extraction peaks at ~3 GB and <1 CPU (MARS-bound); the 12-CPU /
# 128 GB header default of submit_job_quaver.sh is only needed for merge+score.
CHUNK_RES="--cpus-per-task=2 --mem=16G"

echo "# $(date -u +%FT%TZ) IFS oper vs iekm, day 3, NH extratropics, period $PERIOD${VARIANT:+, variant $VARIANT}" >> "$TRACK"

for var in $VARS; do
    name="config_${var}_method3_quaverextract_p99obsclim${VTAG}_ifsvsiekm_day3_${PERIOD}_nhextrop"
    cdir="configs/_chunks/${name}"
    N=$(ls "$cdir"/${name}_chunk*.yaml | wc -l)
    : > "$cdir/job_ids.txt"
    for i in $(seq 0 $((N - 1))); do
        if compgen -G "extracted_points/${name#config_}_chunk${i}/*_day*.parquet" > /dev/null; then
            echo "CHUNK - $name chunk$i (already extracted, not submitted)" | tee -a "$TRACK"
            continue
        fi
        id=$(sbatch --parsable $CHUNK_RES scripts/submit_job_quaver.sh "$cdir/${name}_chunk${i}.yaml")
        echo "$id" >> "$cdir/job_ids.txt"
        echo "CHUNK $id $name chunk$i" | tee -a "$TRACK"
    done
    wid=$(S4E_CHUNK_RES="$CHUNK_RES" S4E_POST_SCRIPT="$PWD/scripts/combine_variables_post.sh" \
          S4E_COMBINE_SPEC="$SPECS" sbatch --parsable --export=ALL \
          scripts/watch_and_score.sh "configs/deterministic/${name}.yaml" "$N")
    echo "WATCHER $wid $name" | tee -a "$TRACK"
done

[ -n "$VARIANT" ] && exit 0

# mn2t is scored on the mx2t extraction (same raw 6-hourly 2t; daily min vs max
# is only taken at scoring time), so it is never retrieved separately.
src="configs/deterministic/config_mx2t_method3_quaverextract_p99obsclim_ifsvsiekm_day3_${PERIOD}_nhextrop.yaml"
tgt="configs/deterministic/config_mn2t_method3_quaverextract_p1obsclim_ifsvsiekm_day3_${PERIOD}_nhextrop.yaml"
sid=$(S4E_POST_SCRIPT="$PWD/scripts/combine_variables_post.sh" S4E_COMBINE_SPEC="$SPECS" \
    sbatch --parsable --export=ALL scripts/score_from_shared_extraction.sh "$src" "$tgt")
echo "SHARED-SCORE $sid mn2t on mx2t extraction" | tee -a "$TRACK"
