#!/usr/bin/env bash
# P2-3 (handoff §3.2 step 3): formal V7.8-C2 ACT demonstration collection, pre-registered batches.
#   b505 main          seed 505, 50 attempts (always)
#   b707 supplement A  seed 707, 20 attempts (only if fewer than 50 unique qualifying demos after b505)
#   b808 supplement B  seed 808, 10 attempts (only if still fewer than 50)
# Same controller and settings as E53 (run-p2-trial.sh) with --export-mode act. Each batch: its own LeRobot dataset
# datasets/local/cup_v78_c2_act_<batch>, diagnostics/cup_v78_c2_act_<batch>.jsonl, record-cup_v78_c2_act_<batch>.log.
# The final 50-episode dataset cup_v78_c2_act is built afterwards by offline-checks/p2_collect_merge.py.
# usage: bash run-p2-collect.sh [--dry-run]
set -euo pipefail
WS="$(cd "$(dirname "$0")" && pwd)"
DS="$WS/physical-ai26-course-project/datasets/local"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
V78=(--sm v7 --save-rule eval --v7-carry-dec 150 --v7-lat-fb --v7-cmd-check fix --v7-along-fb --v7-along-ki 0.10
     --v7-hold-retreat --v7-along-damp --v7-along-aw --v7-along-tail --v7-settle c2 --cup-range eval --light-range eval)
for spec in "b505 505 50" "b707 707 20" "b808 808 10"; do
  set -- $spec; batch=$1; seed=$2; n=$3; name=cup_v78_c2_act_$batch
  if [ "$batch" != b505 ]; then
    have=$(python3 -I "$WS/offline-checks/p2_collect_select.py" --count)
    if [ "$have" -ge 50 ]; then echo "=== $have unique qualifying demos; $batch not needed"; break; fi
    echo "=== $have unique qualifying demos; running $batch"
    used=$(grep -l "\"seed\": $seed[,}]" "$WS"/diagnostics/*.jsonl "$WS"/physical-ai26-course-project/outputs/rollout/*.jsonl 2>/dev/null || true)
    [ -z "$used" ] || { echo "seed $seed already used in: $used"; exit 1; }
  fi
  for f in "$WS/diagnostics/$name.jsonl" "$WS/record-$name.log" "$DS/$name"; do
    [ -e "$f" ] && { echo "refusing to overwrite $f"; exit 1; }
  done
  cmd=(python -u "$WS/record-cups.py" auto "${V78[@]}" --export-mode act --seed "$seed" --count "$n" --name "$name"
       --views --diag "$WS/diagnostics/$name.jsonl")
  if [ $DRY -eq 1 ]; then echo "[dry-run] ${cmd[*]}"; echo "[dry-run] dataset $DS/$name"; continue; fi
  set +u; source "$WS/activate-sim.sh"; set -u
  export PYGAME_HIDE_SUPPORT_PROMPT=1
  echo "=== $name start $(date '+%F %T') HF_LEROBOT_HOME=$HF_LEROBOT_HOME"
  "${cmd[@]}" > "$WS/record-$name.log" 2>&1 && rc=0 || rc=$?
  echo "=== $name end $(date '+%F %T') rc=$rc attempts=$(grep -c '^EXPORT' "$WS/record-$name.log") saved=$(grep -o 'FINISHING .* saved [0-9]*' "$WS/record-$name.log" | grep -o '[0-9]*$')"
  [ $rc -eq 0 ] || exit $rc
done
echo "=== selection: $(python3 -I "$WS/offline-checks/p2_collect_select.py" --count)/50"
