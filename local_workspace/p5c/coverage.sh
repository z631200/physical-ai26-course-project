#!/usr/bin/env bash
set -eo pipefail
ws="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ws"
source p5c/offline_env.sh
case "${1:-}" in
  offline)
    [[ "$2" =~ ^[a-zA-Z0-9]+$ ]] || exit 2
    log="$ws/p5c/scratch/$2"
    root="$log/c2_offline_only"
    stores="$log/stores" ;;
  formal)
    log="$ws/p5c/formal_r1/merge"
    root="$ws/physical-ai26-course-project/datasets/local/cup_p5c_recovery"
    stores="$ws/physical-ai26-course-project/stores" ;;
  *) exit 2 ;;
esac
grep -q '"status": "PASS"' "$log/PASS.json"
sha256sum -c --quiet "$log/dataset.sha256"
source "$ws/activate-act.sh"
store="$stores/$(basename "$root")"
test ! -e "$store"
set -C
python -IB "$ws/p5c/coverage_c.py" "$log" "$root" > "$log/coverage.json"
python scripts/store.py ingest --dataset "$root" --stores "$stores" --task HCIS-CupStacking-SingleArm-v0 | tee "$log/ingest.log"
python scripts/store.py verify --store "$store" --spec my_specs/object_pose.ttl --format text | tee "$log/verify.log"
grep -q 'RESULT: coverage spec met' "$log/verify.log"
