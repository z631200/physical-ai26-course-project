set -eo pipefail
cd /home/cheng/桌面/phyai_team
ws=$PWD
name=cup_p5a_hybrid_r1
echo "A3 START $(date '+%F %T %Z')"
sha256sum -c experiment_records/p5/A2R.sha256 > /dev/null
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_r1_check.py > /dev/null
test ! -e experiment_records/p5/formal_r1.json
test ! -e "diagnostics/$name.jsonl"
test ! -e "record-$name.log"
test ! -e "physical-ai26-course-project/datasets/local/$name"
source "$ws/activate-sim.sh"
test "$HF_LEROBOT_HOME" = "$PWD/datasets"
set -C
python -u "$ws/record-cups.py" auto --sm p5a --p5a-tail-guard --save-rule eval \
  --cup-range eval --light-range eval --seed 505 --count 50 --name "$name" \
  --views --diag "$ws/diagnostics/$name.jsonl" > "$ws/record-$name.log" 2>&1
echo "RECORD EXIT 0 $(date '+%F %T %Z')"
cd "$ws"
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py formal_r1
echo "A3 END $(date '+%F %T %Z')"
