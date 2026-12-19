#!/usr/bin/env bash
# P1 (handoff §3.1.1): V5 checkpoint comparison, h100, seed 42, 5 rounds, one fresh process per checkpoint.
# usage: bash run-p1-ckpt.sh <batch> <ckpt> [<ckpt> ...]      e.g. bash run-p1-ckpt.sh b1 056170
# Per checkpoint it creates physical-ai26-course-project/outputs/v5_ckpt_dev/<batch>/<ckpt>/ with a full copy of
# pretrained_model (rollout.py rewrites config.json on load; the originals stay untouched), runs the official
# scripts/rollout.py through rollout-diag.py, copies the new official outputs/rollout/<ts>.jsonl next to it and
# captures the Isaac Sim window every 4 s into shots/ (JPEG, 1280 px wide). Refuses to reuse an existing run dir.
set -u
WS="$HOME/桌面/phyai_team"
REPO="$WS/physical-ai26-course-project"
PY="$REPO/.venv/bin/python"
batch=${1:?batch}; shift
declare -A SHA=([056170]=963cbf4ed7 [011234]=ee2986b5cf [022468]=42de37b601 [033702]=38bdcafb00 [044936]=3e9e4f4fc5)

shoot() {  # $1 = shots dir; runs until killed
  local d=$1 n=0 id
  mkdir -p "$d"
  while true; do
    id=$(xwininfo -root -tree 2>/dev/null | grep -i '"Isaac Sim' | grep -v mutter | head -1 | awk '{print $1}')
    if [ -n "$id" ]; then
      if xwd -id "$id" -silent > "$d/.tmp.xwd" 2>/dev/null; then
        "$PY" -I "$WS/xwd2png.py" "$d/.tmp.xwd" "$d/$(date +%H%M%S)_$(printf %03d $n).jpg" 1280 2>/dev/null && n=$((n+1))
      fi
    fi
    sleep 4
  done
}

for ck in "$@"; do
  src="$REPO/outputs/train/cup_v5_eval/checkpoints/$ck/pretrained_model"
  run="$REPO/outputs/v5_ckpt_dev/$batch/$ck"
  [ -d "$src" ] || { echo "missing $src"; exit 1; }
  [ -e "$run" ] && { echo "refusing to reuse $run"; exit 1; }
  mkdir -p "$run"
  cp -r "$src" "$run/pretrained_model"
  full=$(sha256sum "$run/pretrained_model/model.safetensors" | cut -d' ' -f1)
  [ "${full:0:10}" = "${SHA[$ck]}" ] || { echo "sha mismatch $ck $full"; exit 1; }
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_before.txt"
  sha256sum "$REPO/eval/cup_stacking_eval.py" "$REPO/scripts/rollout.py" > "$run/evaluator_sha256.txt"
  ls "$REPO/outputs/rollout" > "$run/.rollouts_before"
  cmd=(python ../rollout-diag.py --diag-out "$run/diag.jsonl" --task=eval/cup_stacking_eval.py
       --policy_type=lerobot-act --policy_checkpoint_path="$run/pretrained_model" --device=cuda --enable_cameras
       --eval_rounds=5 --seed=42 --num_envs=1 --policy_action_horizon=100)
  printf '%q ' "${cmd[@]}" > "$run/command.txt"; echo >> "$run/command.txt"
  echo "=== $ck start $(date '+%F %T')  run=$run"
  shoot "$run/shots" & sp=$!
  ( source "$WS/activate-sim.sh" && "${cmd[@]}" ) > "$run/rollout.log" 2>&1
  rc=$?
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; rm -f "$run/shots/.tmp.xwd"
  new=$(comm -13 "$run/.rollouts_before" <(ls "$REPO/outputs/rollout"))
  for f in $new; do cp "$REPO/outputs/rollout/$f" "$run/"; done
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_after.txt"
  echo "=== $ck end $(date '+%F %T') rc=$rc official=[$new] shots=$(ls "$run/shots" | wc -l)"
  grep -iE "success|round|episode" "$run/rollout.log" | tail -8
  [ $rc -eq 0 ] || { echo "stop: $ck exited $rc"; exit $rc; }
done
