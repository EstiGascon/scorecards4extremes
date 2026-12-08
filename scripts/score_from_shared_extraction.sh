#!/bin/bash
#SBATCH --job-name=score_shared
#SBATCH --output=score_shared_%j.out
#SBATCH --error=score_shared_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --chdir=/home/moeg/scorecards4extremes

# Score a config on another config's extraction instead of retrieving again,
# e.g. mn2t on the mx2t extraction (both are raw 6-hourly 2t at the stations;
# the daily min/max is only taken at scoring time).
#
# 1. symlinks <target_var>_<fc1>_vs_<fc2>_dayN.parquet in the target's
#    extraction folder to the source's merged day files (may dangle until the
#    source merge has run),
# 2. waits until the source has been scored for every orography type, which
#    guarantees its merged day files are complete,
# 3. submits the target scoring with S4E_REQUIRE_EXTRACTED=1 (never extracts),
#    then $S4E_POST_SCRIPT (if set) after it.
#
# Usage: sbatch scripts/score_from_shared_extraction.sh <source_config.yaml> <target_config.yaml>
set -u
SRC=${1:?"usage: score_from_shared_extraction.sh <source_config.yaml> <target_config.yaml>"}
TGT=${2:?"usage: score_from_shared_extraction.sh <source_config.yaml> <target_config.yaml>"}
REPO_ROOT="/home/moeg/scorecards4extremes"
cd "$REPO_ROOT" || exit 1
source "$REPO_ROOT/.venv/bin/activate"

# prints: src_dir tgt_dir src_base tgt_base src_results "days..." "orogs..."
read -r SRC_DIR TGT_DIR SRC_BASE TGT_BASE SRC_RES DAYS OROGS < <(python3 - "$SRC" "$TGT" <<'PY'
import sys, yaml
s, t = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
for k in ("forecast_days", "lead_time_frequency", "start_date", "end_date", "read_data"):
    if s.get(k) != t.get(k):
        sys.exit(f"source and target differ in '{k}' -- extraction is not shareable")
if s["extract_points"]["area"] != t["extract_points"]["area"]:
    sys.exit("source and target differ in extract_points.area -- extraction is not shareable")
base = lambda c: f"{c['variable']}_{c['read_data']['forecast_model1']['name']}_vs_{c['read_data']['forecast_model2']['name']}"
strip = lambda p: p[2:] if p.startswith("./") else p
print(strip(s["extract_points"]["output_path"]), strip(t["extract_points"]["output_path"]),
      base(s), base(t), strip(s["save"]["output_directory"]),
      ",".join(map(str, t["forecast_days"])), ",".join(s["filter"].get("orography_type") or ["all"]))
PY
) || exit 1

mkdir -p "$TGT_DIR"
for d in ${DAYS//,/ }; do
    ln -sfn "../$(basename "$SRC_DIR")/${SRC_BASE}_day${d}.parquet" "$TGT_DIR/${TGT_BASE}_day${d}.parquet"
    echo "linked $TGT_DIR/${TGT_BASE}_day${d}.parquet -> ${SRC_BASE}_day${d}.parquet"
done

src_scored () {
    local o
    for o in ${OROGS//,/ }; do
        if [[ "$o" == all ]]; then
            compgen -G "$SRC_RES/scores_by_leadtime_*.csv" > /dev/null || return 1
        else
            compgen -G "$SRC_RES/scores_by_leadtime_*_${o}.csv" > /dev/null || return 1
        fi
    done
}
until src_scored; do
    echo "$(date): waiting for $SRC_RES to be scored (merged extraction complete)"
    sleep 300
done

JID=$(sbatch --parsable --export=ALL,S4E_REQUIRE_EXTRACTED=1 "$REPO_ROOT/scripts/submit_job_quaver.sh" "$TGT")
echo "$(date): submitted scoring $JID for $TGT on the shared extraction"
if [[ -n "${S4E_POST_SCRIPT:-}" ]]; then
    PID=$(sbatch --parsable --export=ALL --dependency=afterany:"$JID" "$S4E_POST_SCRIPT")
    echo "submitted post-processing $PID ($S4E_POST_SCRIPT) after $JID"
fi
