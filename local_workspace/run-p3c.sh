#!/usr/bin/env bash
# P3-C (LOCAL_EVAL_HANDOFF.md §3, handoff §3.3.3): development short test of the V7.8-C2 ACT final checkpoint 056170,
# h100 (TE off), dev seed 42, 5 rounds, single env, official 20 s limit, Isaac Sim window visible.
# usage: bash run-p3c.sh [--dry-run]
# Creates physical-ai26-course-project/outputs/v78_c2_dev/p3/056170/ with a working copy of pretrained_model
# (rollout.py may rewrite config.json; the read-only originals under glows-results/p3 are never used directly),
# runs the official scripts/rollout.py through rollout-diag.py, copies the new official outputs/rollout/<ts>.jsonl to
# official.jsonl and captures the Isaac Sim window every 4 s into shots/ (JPEG, 1280 px wide). Refuses to reuse the
# run dir. Not part of P4; does not use the P4 seed 20261217.
set -u
WS="$HOME/桌面/phyai_team"
REPO="$WS/physical-ai26-course-project"
PY="$REPO/.venv/bin/python"
SRC="$WS/glows-results/p3/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model"
RUN="$REPO/outputs/v78_c2_dev/p3/056170"
ROUNDS=5; SEED=42
SHA=978355ca9bd0b578ab15d92ff8216e2016992820e5794126131b298dcb711e08
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

shoot() {  # $1 = shots dir; runs until killed (same as run-p1b.sh)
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

[ -s "$SRC/model.safetensors" ] || { echo "missing $SRC"; exit 1; }
[ "$(sha256sum "$SRC/model.safetensors" | cut -d' ' -f1)" = "$SHA" ] || { echo "source sha mismatch"; exit 1; }
[ -e "$RUN" ] && { echo "refusing to reuse $RUN"; exit 1; }
cmd=(python -u ../rollout-diag.py --diag-out "$RUN/diag.jsonl" --task=eval/cup_stacking_eval.py
     --policy_type=lerobot-act --policy_checkpoint_path="$RUN/pretrained_model" --device=cuda --enable_cameras
     --eval_rounds=$ROUNDS --seed=$SEED --num_envs=1 --policy_action_horizon=100)
if [ $DRY -eq 1 ]; then
  echo "[dry-run] src $SRC (sha ok)"; echo "[dry-run] run dir $RUN"; echo "[dry-run] ${cmd[*]}"
  python3 -c "import json;c=json.load(open('$SRC/config.json'));print('[dry-run] config n_action_steps',c['n_action_steps'],'chunk',c['chunk_size'],'temporal_ensemble_coeff',c.get('temporal_ensemble_coeff'),'device',c.get('device'))"
  exit 0
fi
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN" "$RUN/shots"
( cd "$SRC" && sha256sum * ) > "$RUN/source_sha256.txt"
cp -r "$SRC" "$RUN/pretrained_model"
chmod u+w "$RUN/pretrained_model" "$RUN"/pretrained_model/*      # working copy only
diff -qr "$SRC" "$RUN/pretrained_model" || { echo "copy differs"; exit 1; }
( cd "$RUN/pretrained_model" && sha256sum * ) > "$RUN/sha256_before.txt"
sha256sum "$REPO/scripts/rollout.py" "$REPO/eval/cup_stacking_eval.py" "$WS/rollout-diag.py" "$WS/cup_diag.py" > "$RUN/evaluator_sha256.txt"
ls "$REPO/outputs/rollout" > "$RUN/.rollouts_before"
printf '%q ' "${cmd[@]}" > "$RUN/command.txt"; echo >> "$RUN/command.txt"
echo "=== 056170 start $(date '+%F %T')  run=$RUN"
shoot "$RUN/shots" & sp=$!
( cd "$REPO" && source "$WS/activate-sim.sh" && "${cmd[@]}" ) > "$RUN/rollout.log" 2>&1
rc=$?
kill $sp 2>/dev/null; wait $sp 2>/dev/null; rm -f "$RUN/shots/.tmp.xwd"
new=$(comm -13 "$RUN/.rollouts_before" <(ls "$REPO/outputs/rollout"))
for f in $new; do cp "$REPO/outputs/rollout/$f" "$RUN/"; done
n=$(echo "$new" | grep -c .)
[ "$n" -eq 1 ] && cp "$REPO/outputs/rollout/$new" "$RUN/official.jsonl"
( cd "$RUN/pretrained_model" && sha256sum * ) > "$RUN/sha256_after.txt"
( cd "$SRC" && sha256sum -c --quiet "$RUN/source_sha256.txt" ) && echo "source unchanged"
echo "=== 056170 end $(date '+%F %T') rc=$rc official=[$new] shots=$(ls "$RUN/shots" | wc -l)"
grep -iE "success|round|episode|attach failed" "$RUN/rollout.log" | tail -12
exit $rc
