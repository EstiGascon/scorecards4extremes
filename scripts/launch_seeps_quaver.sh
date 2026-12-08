#!/bin/bash
# ECMWF-standard SEEPS (quaver) for IFS oper vs iekm, day 3, inits 2025-03-29..2026-03-28
# (valid Apr 2025 - Mar 2026). Splits the dates into parallel compute jobs per model
# (IFS oper is slower: marsod queue/tape) and queues the retrieval/comparison after them.
# Usage: scripts/launch_seeps_quaver.sh [START END]
set -u
cd "$(dirname "$0")/.." || exit 1
START=${1:-2025-03-29}; END=${2:-2026-03-28}
TRACK="configs/_seeps_quaver_launch_jobids.txt"
echo "# $(date -u +%FT%TZ) SEEPS quaver IFS oper vs iekm day 3, inits $START..$END" >> "$TRACK"
ids=""
for spec in "m1 15" "m2 8"; do
    set -- $spec; model=$1; n=$2
    while read -r lo hi; do
        id=$(sbatch --parsable scripts/submit_seeps_quaver.sh compute "$model" "$lo" "$hi")
        echo "COMPUTE $id $model $lo $hi" | tee -a "$TRACK"; ids="$ids:$id"
    done < <(python3 - "$START" "$END" "$n" <<'PY'
import sys, datetime as dt
s, e, n = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]), int(sys.argv[3])
days = (e - s).days + 1
edges = [s + dt.timedelta(days=round(i * days / n)) for i in range(n + 1)]
for i in range(n):
    print(edges[i], edges[i + 1] - dt.timedelta(days=1))
PY
)
done
rid=$(sbatch --parsable --time=02:00:00 --dependency=afterany$ids scripts/submit_seeps_quaver.sh retrieve "$START" "$END")
echo "RETRIEVE $rid (after all compute jobs)" | tee -a "$TRACK"
