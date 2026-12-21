#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
r=physical-ai26-course-project
src=$r/outputs/train/cup_v5_eval/checkpoints/056170
data=$r/datasets/local/cup_v5_eval
(cd "../$src/pretrained_model" && sha256sum -c --quiet "$OLDPWD/../$r/outputs/p4/v5/source_sha256.txt")
mkdir -p torch/hub/checkpoints
cp ../glows-p5a/torch/hub/checkpoints/resnet18-f37072fd.pth torch/hub/checkpoints/
echo 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  torch/hub/checkpoints/resnet18-f37072fd.pth' | sha256sum -c -
files=(run-t.sh resume.py verify-t.py torch/hub/checkpoints/resnet18-f37072fd.pth)
(cd .. && find "$src" "$data" -type f -print0 | sort -z | xargs -0 sha256sum) > SHA256SUMS
test "$(wc -l < SHA256SUMS)" -eq 20
sha256sum "${files[@]}" >> SHA256SUMS
tar -cf p5t.tar SHA256SUMS "${files[@]}" -C .. "$src" "$data"
sha256sum p5t.tar > p5t.tar.sha256
