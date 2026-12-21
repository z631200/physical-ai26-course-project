#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export ACT_ENV="$PWD/../physical-ai26-course-project/.venv"
export OMP_NUM_THREADS=4
sha256sum -c p5t.tar.sha256
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HF_HOME="$tmp/cache"
tar -xf p5t.tar -C "$tmp"
cd "$tmp"
test "$(wc -l < SHA256SUMS)" -eq 24
sha256sum -c SHA256SUMS
bash run-t.sh dry-run
bash run-t.sh check
for n in p5t_smoke cup_p5t_r1; do
  test ! -e "physical-ai26-course-project/outputs/train/$n"
  test ! -e "$n-train.log"
done
sha256sum -c --quiet SHA256SUMS
echo 'PACKAGE PASS, no training outputs'
