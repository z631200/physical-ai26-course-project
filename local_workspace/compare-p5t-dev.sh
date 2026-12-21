#!/usr/bin/env bash
set -eo pipefail
ws="$(cd "$(dirname "$0")" && pwd)"
cd "$ws/physical-ai26-course-project"
source "$ws/activate-act.sh" >/dev/null
store=stores/cup_v5_eval
for m in v5 t10 t15 t20; do
  d="outputs/p5/t-dev/$m"
  logs=("$d"/20*.jsonl)
  test "${#logs[@]}" -eq 1
  cmp "${logs[0]}" "$d/official.jsonl"
  ts=$(basename "${logs[0]}" .jsonl)
  test ! -e "$store/findings/object_pose__${ts}.ttl"
  mkdir "$d/compare"
  python scripts/store.py compare --store "$store" --spec my_specs/object_pose.ttl \
    --rollout-log "$PWD/${logs[0]}" --format text --json "$d/compare/compare.json" > "$d/compare/compare.log" 2>&1
  cp "$store/figures/compare/object_pose__${ts}__"*.png "$store/findings/object_pose__${ts}.ttl" "$d/compare/"
  grep 'In distribution' "$d/compare/compare.log"
done
