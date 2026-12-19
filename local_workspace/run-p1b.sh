#!/usr/bin/env bash
# P1-B (handoff §3.1.4): second-round paired replication, batch b2 only: 044936 then 056170, h100,
# dev seed 20261219, 30 rounds each, one fresh process per checkpoint. (b1 used run-p1-ckpt.sh: seed 42, 5 rounds.)
# usage: bash run-p1b.sh [--dry-run] [ckpt ...]     default checkpoints: 044936 056170 (in this order)
# Per checkpoint it creates physical-ai26-course-project/outputs/v5_ckpt_dev/<batch>/<ckpt>/ with a full copy of
# pretrained_model (rollout.py rewrites config.json on load; the originals stay untouched), runs the official
# scripts/rollout.py through rollout-diag.py, copies the new official outputs/rollout/<ts>.jsonl next to it and
# captures the Isaac Sim window every 4 s into shots/ (JPEG, 1280 px wide). Refuses to reuse an existing run dir.
set -u
WS="$HOME/桌面/phyai_team"
REPO="$WS/physical-ai26-course-project"
PY="$REPO/.venv/bin/python"
batch=b2; ROUNDS=30; SEED=20261219
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -gt 0 ] || set -- 044936 056170
declare -A SHA=([056170]=963cbf4ed7 [044936]=3e9e4f4fc5)
for ck in "$@"; do [ -n "${SHA[$ck]:-}" ] || { echo "b2 allows only 044936 056170, got $ck"; exit 1; }; done
if grep -l "\"seed\": $SEED" "$REPO"/outputs/rollout/*.jsonl 2>/dev/null | grep -q .; then
  echo "seed $SEED already appears in outputs/rollout; stop"; exit 1; fi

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
  if [ $DRY -eq 1 ]; then
    echo "[dry-run] $ck: src sha $(sha256sum "$src/model.safetensors" | cut -c1-10) (expect ${SHA[$ck]}); run dir $run"
    echo "[dry-run] python ../rollout-diag.py --diag-out $run/diag.jsonl --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$run/pretrained_model --device=cuda --enable_cameras --eval_rounds=$ROUNDS --seed=$SEED --num_envs=1 --policy_action_horizon=100"
    python3 -c "import json;c=json.load(open('$src/config.json'));print('[dry-run] config n_action_steps',c['n_action_steps'],'chunk',c['chunk_size'],'temporal_ensemble_coeff',c.get('temporal_ensemble_coeff'))"
    continue
  fi
  mkdir -p "$run"
  cp -r "$src" "$run/pretrained_model"
  full=$(sha256sum "$run/pretrained_model/model.safetensors" | cut -d' ' -f1)
  [ "${full:0:10}" = "${SHA[$ck]}" ] || { echo "sha mismatch $ck $full"; exit 1; }
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_before.txt"
  sha256sum "$REPO/eval/cup_stacking_eval.py" "$REPO/scripts/rollout.py" > "$run/evaluator_sha256.txt"
  sha256sum "$src/model.safetensors" > "$run/source_sha256.txt"
  ls "$REPO/outputs/rollout" > "$run/.rollouts_before"
  cmd=(python ../rollout-diag.py --diag-out "$run/diag.jsonl" --task=eval/cup_stacking_eval.py
       --policy_type=lerobot-act --policy_checkpoint_path="$run/pretrained_model" --device=cuda --enable_cameras
       --eval_rounds=$ROUNDS --seed=$SEED --num_envs=1 --policy_action_horizon=100)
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
