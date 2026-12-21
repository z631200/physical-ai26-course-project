#!/usr/bin/env bash
# Rebuild from the workspace root with the same A3 data and P3/A4 backbone cache.
set -eo pipefail
cd "$(dirname "$0")/.."
py=physical-ai26-course-project/.venv/bin/python
"$py" -I offline-checks/p5w_plan.py
sha256sum -c --quiet experiment_records/p5/A3-dataset.sha256
cp experiment_records/p5/A3-dataset.sha256 glows-p5w/SHA256SUMS
"$py" glows-p5w/prepare_trainer.py
cd glows-p5w
mkdir -p torch/hub/checkpoints
cp ../glows-p5a/torch/hub/checkpoints/resnet18-f37072fd.pth torch/hub/checkpoints/
echo 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  torch/hub/checkpoints/resnet18-f37072fd.pth' | sha256sum -c -
sha256sum train_weighted.py trainer.diff > GENERATED.sha256
files=(run-weighted.sh prepare_trainer.py phase_sampler.py verify_sampler.py plan.json starts.i32 GENERATED.sha256 torch/hub/checkpoints/resnet18-f37072fd.pth)
sha256sum "${files[@]}" >> SHA256SUMS
tar -cf p5w.tar SHA256SUMS "${files[@]}" -C .. physical-ai26-course-project/datasets/local/cup_p5a_hybrid_r1
sha256sum p5w.tar > p5w.tar.sha256
