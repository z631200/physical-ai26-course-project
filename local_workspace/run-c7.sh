#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
ws=$PWD
source ./activate-sim.sh
base=$PWD/outputs/p5/c7
if [[ ${1:-} == retry-c1 ]]; then
  test -s "$base/v5/official.jsonl"
  test ! -e "$base/c1/diag.jsonl"
  test ! -e "$base/c1_init_failed"
  mv "$base/c1" "$base/c1_init_failed"
  models=(c1)
else
  mkdir "$base"
  models=(v5 c1)
fi
for m in "${models[@]}"; do
  d="$base/$m"
  mkdir "$d"
  cp -r "outputs/p5/c/$m/pretrained_model" "$d/"
  (cd "$d/pretrained_model"; sha256sum -c --quiet "$base/../c/$m/sha256_after.txt")
  ls outputs/rollout | sort > "$d/before"
  python -u ../rollout-c7.py --diag-out "$d/diag.jsonl" --task=eval/cup_stacking_eval.py     --policy_type=lerobot-act --policy_checkpoint_path="$d/pretrained_model" --device=cuda --enable_cameras     --eval_rounds=20 --seed=20261229 --num_envs=1 --policy_action_horizon=100 --episode_length_s=20 > "$d/run.log" 2>&1
  new=$(comm -13 "$d/before" <(ls outputs/rollout | sort))
  cp "outputs/rollout/$new" "$d/official.jsonl"
  test "$(grep -c 'C7 captured' "$d/run.log")" -eq 20
  echo "$m completed"
done
