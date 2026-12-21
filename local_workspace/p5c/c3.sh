#!/usr/bin/env bash
# Each command is independent. No simulation for check, merge or verify.
set -eo pipefail
ws="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ws"
area="$ws/p5c/formal_r1"
project="$ws/physical-ai26-course-project"
name=cup_p5c_recovery
c2=experiment_records/p5/c2
case "${1:-}" in
  check|record|merge|verify) ;;
  *) echo 'Usage: bash p5c/c3.sh check|record|merge|verify' >&2; exit 2 ;;
esac
sha256sum -c --quiet "$c2/E70.sha256" "$c2/v5.sha256" experiment_records/p5/c1/E69.sha256
grep -q '"status": "PASS"' "$c2/PASS.json"
grep -q 'RESULT: coverage spec met' "$c2/verify.log"
if [[ "$1" != verify ]]; then
  test ! -e "$project/datasets/local/$name"
  test ! -e "$project/stores/$name"
fi
case "$1" in
  check)
    test ! -e "$area"
    test -x "$project/.venv-sim/bin/python"
    echo 'C3 OFFLINE PREFLIGHT PASS' ;;
  record)
    mkdir "$area"
    source "$ws/activate-sim.sh"
    export HF_LEROBOT_HOME="$area/datasets"
    python -Bu "$ws/p5c/record_formal.py" --record-formal 2>&1 | tee "$area/sim.log"
    grep -Fq "C1 FINALIZED $area/datasets/local/cup_p5c_ten" "$area/sim.log"
    cd "$ws"
    (find p5c/formal_r1/datasets -type f | LC_ALL=C sort; echo p5c/formal_r1/diag.jsonl; echo p5c/formal_r1/sim.log) | xargs sha256sum > "$area/raw.sha256"
    echo 'C3 RAW SAVED. Run merge for validation.' ;;
  merge)
    source p5c/offline_env.sh
    test ! -e "$area/merge"
    "$project/.venv/bin/python" -IB p5c/compare_trial.py --formal > "$area/measurements.json"
    sha256sum -c --quiet "$area/raw.sha256"
    "$project/.venv/bin/python" -IBu p5c/merge.py formal 2>&1 | tee "$area/merge.log"
    sha256sum -c --quiet "$area/raw.sha256" ;;
  verify)
    sha256sum -c --quiet "$area/raw.sha256"
    bash p5c/coverage.sh formal ;;
esac
