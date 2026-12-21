#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case "$1" in
  smoke)
    run=p5a_r1_smoke
    steps=20
    save=20
    log_freq=5
    ;;
  train)
    run=cup_p5a_hybrid_r1
    steps=56170
    save=11234
    log_freq=500
    ;;
  *) echo 'Usage: bash run-act-vm.sh smoke|train' >&2; exit 2 ;;
esac
sha256sum --check --quiet SHA256SUMS
export TORCH_HOME="$PWD/torch"
cd physical-ai26-course-project
source "${ACT_ENV:-$PWD/.act}/bin/activate"
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
test -x "$VIRTUAL_ENV/bin/lerobot-train"
python - <<'CHECK'
import json
d = json.load(open('datasets/local/cup_p5a_hybrid_r1/meta/info.json'))
assert (d['total_episodes'],d['total_frames'],d['fps']) == (50,48781,60)
CHECK
out="outputs/train/$run"
log="../$run-train.log"
if [[ -e "$out" || -e "$log" ]]; then
  echo "Existing run: $run. Check the log before retrying." >&2
  exit 1
fi
python - <<'PY'
import torch, torchcodec
from importlib.metadata import version
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, version("lerobot"))
assert torch.__version__ == "2.7.0+cu128" and version("lerobot") == "0.4.4"
PY
mkdir -p outputs/train
command_args=("$VIRTUAL_ENV/bin/lerobot-train" --dataset.repo_id=local/cup_p5a_hybrid_r1
  --dataset.root=datasets/local/cup_p5a_hybrid_r1
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 --dataset.image_transforms.enable=false
  --policy.push_to_hub=false --wandb.enable=false --seed=123 --batch_size=4 --num_workers=4
  --steps="$steps" --save_freq="$save" --log_freq="$log_freq" --output_dir="$out" --job_name="$run")
set -C
printf '%q ' "${command_args[@]}" > "$log"
echo >> "$log"
nvidia-smi >> "$log"
python -m pip list --format=freeze >> "$log"
PYTHONUNBUFFERED=1 "${command_args[@]}" 2>&1 | tee -a "$log"
grep -q 'End of training' "$log"
for ((step=save; step<=steps; step+=save)); do
  printf -v id '%06d' "$step"
  checkpoint="$out/checkpoints/$id"
  for file in pretrained_model/{model.safetensors,train_config.json,config.json,policy_preprocessor.json,policy_postprocessor.json} training_state/{training_step.json,rng_state.safetensors,optimizer_state.safetensors,optimizer_param_groups.json}; do
    test -s "$checkpoint/$file" || { echo "Missing $checkpoint/$file"; exit 1; }
  done
  test "$(find "$checkpoint/pretrained_model" -type f | wc -l)" -eq 7
  python -c 'import json,sys; assert json.load(open(sys.argv[1]))["step"]==int(sys.argv[2])' "$checkpoint/training_state/training_step.json" "$step"
done
test "$out/checkpoints/last" -ef "$checkpoint"
cd ..
find "physical-ai26-course-project/$out" "$run-train.log" -type f -print0 | sort -z | xargs -0 sha256sum > "$run.sha256"
sha256sum --quiet -c "$run.sha256"
grep -E "/$id/pretrained_model/|^.{64}  $run-train.log$" "$run.sha256" > "$run-final.sha256"
test "$(wc -l < "$run-final.sha256")" -eq 8
echo "Completed $run / $steps steps. Verify $run.sha256 after download."
