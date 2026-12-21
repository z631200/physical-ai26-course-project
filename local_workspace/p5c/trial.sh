#!/usr/bin/env bash
set -eo pipefail
ws="$(cd "$(dirname "$0")/.." && pwd)"
[[ $# == 2 && -n "$2" && -d "$2" ]] || { echo 'Usage: bash p5c/trial.sh probe|rest EXISTING_TRIAL_DIR' >&2; exit 2; }
stage="$1"
case "$stage" in
  probe) ;;
  rest) "$ws/physical-ai26-course-project/.venv/bin/python" -IB "$ws/p5c/verify_trial.py" "$2" probe ;;
  *) exit 2 ;;
esac
dest="$(realpath -m "$2/$stage")"
mkdir "$dest"
source "$ws/activate-sim.sh"
export HF_LEROBOT_HOME="$dest/datasets"
python -Bu "$ws/p5c/record_trial.py" "$stage" "$dest" > "$dest/sim.log" 2>&1
grep 'C1 FINALIZED' "$dest/sim.log"
