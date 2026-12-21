#!/usr/bin/env bash
# P4 (LOCAL_EVAL_HANDOFF.md §4, handoff §3.4): formal paired evaluation of three ACT final checkpoints on the same
# 50 scenarios: V3 058630 (reference), V5 056170 (baseline), V7.8-C2 056170 (candidate), in this order.
# Fixed: official scripts/rollout.py + eval/cup_stacking_eval.py through rollout-diag.py, seed 20261217,
# --eval_rounds 50, h100 (TE off), 1 env, official 20 s limit, Isaac Sim window visible. One fresh process per model.
# usage: bash run-p4.sh [--dry-run] [v3|v5|v78 ...]        default: v3 v5 v78
# Per model it creates physical-ai26-course-project/outputs/p4/<model>/ (refuses to reuse it) with a writable working
# copy of pretrained_model (rollout.py may rewrite config.json; sources are never used directly), hashes, command,
# rollout.log, diag.jsonl, the new official outputs/rollout/<ts>.jsonl (+ copy official.jsonl), screenshots from
# sim-shots.sh (simulator process tree only) and the course coverage compare against the model's own store
# (run with the timestamped log so the store figure names are new; copied to compare/).
# Stops on: wrong source hash, evaluator hash change, seed 20261217 already used outside P4, existing output,
# non-zero exit, missing/duplicate official log, official episodes != 0..49. Interrupted runs are kept, not rerun.
set -u
WS="$HOME/桌面/phyai_team"
REPO="$WS/physical-ai26-course-project"
P4="$REPO/outputs/p4"
SEED=20261217; ROUNDS=50
EVAL_SHA=5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf
ROLL_SHA=0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41
declare -A SRC=(
  [v3]="$REPO/outputs/train/cup_v3_eval/checkpoints/058630/pretrained_model"
  [v5]="$REPO/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model"
  [v78]="$WS/glows-results/p3/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model")
declare -A SHA=(
  [v3]=7f265338478763aa9d129d4b48202800095c3eaa06efd34fd0f9e0c0406602ae
  [v5]=963cbf4ed7aac8d41b65e1e55d026e3c4f2abea2aad071e7f85a60ffba943513
  [v78]=978355ca9bd0b578ab15d92ff8216e2016992820e5794126131b298dcb711e08)
declare -A STORE=([v3]=cup_v3_eval [v5]=cup_v5_eval [v78]=cup_v78_c2_act)
declare -A LABEL=([v3]="V3 058630" [v5]="V5 056170" [v78]="V7.8-C2 056170")
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -gt 0 ] || set -- v3 v5 v78
for m in "$@"; do [ -n "${SRC[$m]:-}" ] || { echo "unknown model $m (v3 v5 v78)"; exit 1; }; done

fail() { echo "STOP: $*"; exit 1; }

# ---------------- checks before any simulation ----------------------------------------------------------------
[ "$(sha256sum "$REPO/eval/cup_stacking_eval.py" | cut -d' ' -f1)" = "$EVAL_SHA" ] || fail "evaluator hash changed"
[ "$(sha256sum "$REPO/scripts/rollout.py" | cut -d' ' -f1)" = "$ROLL_SHA" ] || fail "rollout.py hash changed"
[ -n "${DISPLAY:-}" ] || fail "DISPLAY not set"
command -v xwd >/dev/null && command -v xprop >/dev/null || fail "xwd/xprop missing"
# seed 20261217 may appear only in official logs that P4 itself already archived
for f in "$REPO"/outputs/rollout/*.jsonl; do
  s=$(head -1 "$f" 2>/dev/null | python3 -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("seed"))
except Exception: print("")')
  [ "$s" = "$SEED" ] || continue
  own=0; for o in "$P4"/*/official.jsonl; do [ -f "$o" ] && cmp -s "$f" "$o" && own=1; done
  [ $own -eq 1 ] || fail "seed $SEED already used in $(basename "$f") (not a P4 log)"
done
grep -l "seed[\"=: ]*$SEED" "$WS"/diagnostics/*.jsonl 2>/dev/null | grep -q . && fail "seed $SEED appears in diagnostics/"
for m in "$@"; do
  src=${SRC[$m]}
  [ -s "$src/model.safetensors" ] || fail "missing $src"
  [ "$(sha256sum "$src/model.safetensors" | cut -d' ' -f1)" = "${SHA[$m]}" ] || fail "$m source hash mismatch"
  [ -e "$P4/$m" ] && fail "refusing to reuse $P4/$m"
  [ -d "$REPO/stores/${STORE[$m]}" ] || fail "missing store ${STORE[$m]}"
done
echo "checks ok: evaluator, rollout.py, display ${DISPLAY}, seed $SEED unused, sources, output dirs free"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'
df -h "$REPO" | awk 'NR==2{print "disk free: "$4}'

cmd_for() {  # $1 = model -> prints the command array definition target via global CMD
  local run="$P4/$1"
  CMD=(python -u ../rollout-diag.py --diag-out "$run/diag.jsonl" --task=eval/cup_stacking_eval.py
       --policy_type=lerobot-act --policy_checkpoint_path="$run/pretrained_model" --device=cuda --enable_cameras
       --eval_rounds=$ROUNDS --seed=$SEED --num_envs=1 --policy_action_horizon=100)
}

if [ $DRY -eq 1 ]; then
  for m in "$@"; do
    cmd_for "$m"
    echo "[dry-run] $m (${LABEL[$m]}): source ${SRC[$m]}"
    echo "[dry-run]   sha ok ${SHA[$m]:0:12}; run dir $P4/$m; store ${STORE[$m]}"
    python3 -c "import json;c=json.load(open('${SRC[$m]}/config.json'));print('[dry-run]   config n_action_steps',c['n_action_steps'],'chunk',c['chunk_size'],'temporal_ensemble_coeff',c.get('temporal_ensemble_coeff'))"
    echo "[dry-run]   (cd $REPO; source activate-sim.sh; ${CMD[*]})"
    echo "[dry-run]   shots: bash sim-shots.sh $P4/$m/shots <sim pid> 4"
    echo "[dry-run]   compare: store.py compare --store stores/${STORE[$m]} --spec my_specs/object_pose.ttl --rollout-log $P4/$m/<ts>.jsonl --json $P4/$m/compare/compare.json"
  done
  exit 0
fi

# ---------------- runs ----------------------------------------------------------------------------------------
mkdir -p "$P4"
for m in "$@"; do
  src=${SRC[$m]}; run="$P4/$m"
  mkdir "$run" "$run/shots" "$run/compare" || fail "cannot create $run"
  ( cd "$src" && sha256sum * ) > "$run/source_sha256.txt"
  cp -r "$src" "$run/pretrained_model"
  chmod u+w "$run/pretrained_model" "$run"/pretrained_model/*          # working copy only
  diff -qr "$src" "$run/pretrained_model" >/dev/null || fail "$m copy differs"
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_before.txt"
  sha256sum "$REPO/scripts/rollout.py" "$REPO/eval/cup_stacking_eval.py" "$WS/rollout-diag.py" "$WS/cup_diag.py" \
    "$WS/sim-shots.sh" > "$run/evaluator_sha256.txt"
  ls "$REPO/outputs/rollout" > "$run/.rollouts_before"
  cmd_for "$m"
  printf '%q ' "${CMD[@]}" > "$run/command.txt"; echo >> "$run/command.txt"
  echo "=== $m (${LABEL[$m]}) start $(date '+%F %T') run=$run"
  ( cd "$REPO" && source "$WS/activate-sim.sh" >/dev/null && exec "${CMD[@]}" ) > "$run/rollout.log" 2>&1 &
  simpid=$!
  bash "$WS/sim-shots.sh" "$run/shots" "$simpid" 4 &
  shotpid=$!
  ( sleep 150; if grep -q ' accept$' "$run/shots/.capture.log" 2>/dev/null; then
      echo "    [$m] screenshots: simulator window accepted"
    else echo "    [$m] WARNING: no simulator window accepted after 150 s (see shots/.capture.log)"; fi ) &
  chk=$!
  wait "$simpid"; rc=$?
  kill "$chk" 2>/dev/null; wait "$shotpid" 2>/dev/null
  new=$(comm -13 "$run/.rollouts_before" <(ls "$REPO/outputs/rollout"))
  for f in $new; do cp "$REPO/outputs/rollout/$f" "$run/"; done
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_after.txt"
  ( cd "$src" && sha256sum -c --quiet "$run/source_sha256.txt" ) || fail "$m SOURCE CHANGED"
  n=$(echo "$new" | grep -c .)
  echo "=== $m end $(date '+%F %T') rc=$rc official=[$new] shots=$(ls "$run/shots" | grep -c jpg)"
  grep -E "Final success rate|attach failed" "$run/rollout.log" | tail -3
  [ $rc -eq 0 ] || fail "$m exited $rc (outputs kept in $run)"
  [ "$n" -eq 1 ] || fail "$m: expected one new official log, found $n"
  cp "$REPO/outputs/rollout/$new" "$run/official.jsonl"
  python3 - "$run/official.jsonl" "$SEED" "$ROUNDS" <<'PY' || fail "$m official log check failed"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
h, eps = rows[0], [r['episode'] for r in rows[1:] if r.get('type') == 'episode']
assert h.get('type') == 'header' and h.get('seed') == int(sys.argv[2]) and h.get('num_envs') == 1, h
assert eps == list(range(int(sys.argv[3]))), eps
print('    official log ok:', len(eps), 'episodes,', sum(r.get('status') == 'succeeded' for r in rows[1:]), 'succeeded')
PY
  # coverage compare in the analysis environment; timestamped log -> new figure / findings names in the store
  ts=${new%.jsonl}
  for f in "$REPO/stores/${STORE[$m]}/figures/compare/object_pose__${ts}__blue_cup.png" \
           "$REPO/stores/${STORE[$m]}/findings/object_pose__${ts}.ttl"; do
    [ -e "$f" ] && fail "$m: compare output $f exists"
  done
  ( cd "$REPO" && source "$WS/activate-act.sh" >/dev/null && \
    python scripts/store.py compare --store "stores/${STORE[$m]}" --spec my_specs/object_pose.ttl \
      --rollout-log "$run/$new" --format text --json "$run/compare/compare.json" ) > "$run/compare/compare.log" 2>&1 \
    || echo "    [$m] WARNING: compare exited non-zero (see compare/compare.log)"
  cp "$REPO/stores/${STORE[$m]}/figures/compare/object_pose__${ts}__"*.png "$run/compare/" 2>/dev/null
  cp "$REPO/stores/${STORE[$m]}/findings/object_pose__${ts}.ttl" "$run/compare/" 2>/dev/null
  grep -E "covered:|success:|In distribution|RESULT" "$run/compare/compare.log" | sed 's/^/    /'
done
echo "=== P4 runs finished $(date '+%F %T'); next: python -I offline-checks/p4_check.py"
