#!/bin/bash
# Score the IFS-oper vs iekm day-3 configs of one period over a sub-region of the
# existing NH-extratropics extraction (nothing is retrieved): one scoring job per
# config (S4E_REQUIRE_EXTRACTED=1 stops it if the extraction is missing), then one
# combine_variables_post.sh job for the combined figures, with and without the
# tp24conservative variant.
# Configs come from
#   scripts/make_ifs_vs_iekm_day3_DecNov2026.py --period <period> --subregion <sub>
#   scripts/make_ifs_vs_iekm_day3_DecNov2026.py --period <period> --subregion <sub> --variant tp24conservative
#
# Usage: scripts/score_ifs_vs_iekm_day3_subregion.sh <period> <subregion>   (e.g. AprMar2026 europe)
set -u
PERIOD=${1:?"usage: score_ifs_vs_iekm_day3_subregion.sh <period> <subregion>"}
SUB=${2:?"usage: score_ifs_vs_iekm_day3_subregion.sh <period> <subregion>"}
cd "$(dirname "$0")/.." || exit 1
TRACK="configs/_ifsvsiekm_day3_launch_jobids.txt"
D="configs/deterministic"
CONFIGS="$D/config_mn2t_method3_quaverextract_p1obsclim_ifsvsiekm_day3_${PERIOD}_${SUB}.yaml
$D/config_mx2t_method3_quaverextract_p99obsclim_ifsvsiekm_day3_${PERIOD}_${SUB}.yaml
$D/config_tp24_method3_quaverextract_p99obsclim_ifsvsiekm_day3_${PERIOD}_${SUB}.yaml
$D/config_mx10ff_method3_quaverextract_p99obsclim_ifsvsiekm_day3_${PERIOD}_${SUB}.yaml
$D/config_tp24_method3_quaverextract_p99obsclim_gba01_ifsvsiekm_day3_${PERIOD}_${SUB}.yaml"
SPECS=""
for v in "" _tp24conservative; do
    for s in "" _twMAE _ETS; do
        SPECS="$SPECS $PWD/configs/_combine/ifsvsiekm_day3_${PERIOD}_${SUB}${v}${s}.yaml"
    done
done
for f in $CONFIGS $SPECS; do [ -f "$f" ] || { echo "missing $f -- run the generator first"; exit 1; }; done

echo "# $(date -u +%FT%TZ) IFS oper vs iekm, day 3, $SUB sub-region of the nhextrop extraction, period $PERIOD" >> "$TRACK"
IDS=""
for cfg in $CONFIGS; do
    id=$(sbatch --parsable --export=ALL,S4E_REQUIRE_EXTRACTED=1 scripts/submit_job_quaver.sh "$cfg")
    IDS="$IDS:$id"
    echo "SCORE $id $(basename "$cfg" .yaml)" | tee -a "$TRACK"
done
cid=$(S4E_COMBINE_SPEC="${SPECS# }" sbatch --parsable --export=ALL \
      --dependency=afterany$IDS scripts/combine_variables_post.sh)
echo "COMBINE $cid ifsvsiekm_day3_${PERIOD}_${SUB}{,_tp24conservative}" | tee -a "$TRACK"
