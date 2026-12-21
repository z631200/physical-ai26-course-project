#!/usr/bin/env bash
# P2 step 2 (handoff §3.2): temporary V7.8-C2 trial recordings with the ACT export rule (--export-mode act).
# seed 505 x 3 (same starts as diagnostics/v78_seed505.jsonl), then seed 606 x 10, one fresh process each.
# LeRobot data go to a scratch directory only; diagnostics and logs stay in the workspace. Never overwrites.
# usage: bash run-p2-trial.sh [--dry-run] <scratch_dir>
set -euo pipefail
WS="$(cd "$(dirname "$0")" && pwd)"
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
scratch=${1:?scratch dir}
V78=(--sm v7 --save-rule eval --v7-carry-dec 150 --v7-lat-fb --v7-cmd-check fix --v7-along-fb --v7-along-ki 0.10
     --v7-hold-retreat --v7-along-damp --v7-along-aw --v7-along-tail --v7-settle c2 --cup-range eval --light-range eval)
for spec in "505 3" "606 10"; do
  set -- $spec; seed=$1; n=$2; name=p2_act_seed$seed
  for f in "$WS/diagnostics/$name.jsonl" "$WS/$name.log" "$scratch/lerobot/local/$name"; do
    [ -e "$f" ] && { echo "refusing to overwrite $f"; exit 1; }
  done
  cmd=(python -u "$WS/record-cups.py" auto "${V78[@]}" --export-mode act --seed "$seed" --count "$n" --name "$name"
       --views --diag "$WS/diagnostics/$name.jsonl")
  if [ $DRY -eq 1 ]; then echo "[dry-run] HF_LEROBOT_HOME=$scratch/lerobot ${cmd[*]}"; continue; fi
  set +u; source "$WS/activate-sim.sh"; set -u
  export PYGAME_HIDE_SUPPORT_PROMPT=1
  echo "=== $name start $(date '+%F %T')"
  HF_LEROBOT_HOME="$scratch/lerobot" "${cmd[@]}" > "$WS/$name.log" 2>&1 && rc=0 || rc=$?
  echo "=== $name end $(date '+%F %T') rc=$rc attempts=$(grep -c '^EXPORT' "$WS/$name.log") saved=$(grep -o 'FINISHING .* saved [0-9]*' "$WS/$name.log" | grep -o '[0-9]*$')"
  [ $rc -eq 0 ] || exit $rc
done
