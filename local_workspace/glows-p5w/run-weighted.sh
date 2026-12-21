#!/usr/bin/env bash
# P5-W single GPU. check and dry-run perform no training.
set -eo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  check|dry-run|train) run=cup_p5w_r1; steps=56170; save=11234; freq=500 ;;
  smoke) run=p5w_smoke; steps=20; save=20; freq=5 ;;
  *) echo 'Usage: bash run-weighted.sh check|dry-run|smoke|train' >&2; exit 2 ;;
esac
sha256sum --check --quiet SHA256SUMS
if [[ -n "${ACT_ENV:-}" ]]; then
  source "$ACT_ENV/bin/activate"
fi
python -c 'import sys; assert sys.version_info[:2]==(3,11),sys.version'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  export PYTHONPATH="$VIRTUAL_ENV/lib/python3.11/site-packages:$PYTHONPATH"
fi
export TORCH_HOME="$PWD/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python prepare_trainer.py
sha256sum --check --quiet GENERATED.sha256
cd physical-ai26-course-project
out="outputs/train/$run"
log="../$run-train.log"
args=(python -u ../train_weighted.py --dataset.repo_id=local/cup_p5a_hybrid_r1
  --dataset.root=datasets/local/cup_p5a_hybrid_r1
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 --dataset.image_transforms.enable=false
  --policy.push_to_hub=false --wandb.enable=false --seed=123 --batch_size=4 --num_workers=4
  --steps="$steps" --save_freq="$save" --log_freq="$freq" --output_dir="$out" --job_name="$run")
if [[ $1 == dry-run ]]; then
  printf '%q ' "${args[@]}"
  echo
  exit 0
fi
if [[ $1 == check ]]; then
  python ../train_weighted.py --help >/dev/null
  python ../verify_sampler.py
  exit 0
fi
if [[ -e "$out" || -e "$log" || -e "../$run.sha256" || -e "../$run-final.sha256" ]]; then
  echo "Existing run: $run. Inspect before retrying." >&2
  exit 1
fi
if [[ $1 == train ]]; then
  (cd .. && sha256sum --quiet -c p5w_smoke.sha256)
  grep -q 'P5W verified starts=80 ' ../p5w_smoke-train.log
fi
python - <<'PY'
import torch, torchvision, torchcodec
from importlib.metadata import version
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert torch.__version__=='2.7.0+cu128' and version('lerobot')=='0.4.4'
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__, version('torchcodec'))
PY
mkdir -p outputs/train
set -C
printf '%q ' "${args[@]}" > "$log"
echo >> "$log"
sha256sum ../starts.i32 ../plan.json ../phase_sampler.py ../train_weighted.py >> "$log"
nvidia-smi >> "$log"
python -m pip list --format=freeze >> "$log"
"${args[@]}" 2>&1 | tee -a "$log"
grep -q 'End of training' "$log"
grep -q "P5W verified starts=$((4*steps)) " "$log"
python - "$log" "$steps" "$freq" <<'PY'
import math, re, sys
loss=[float(x) for x in re.findall(r'epch:[\d.]+ loss:(\S+)',open(sys.argv[1]).read())]
assert len(loss)==int(sys.argv[2])//int(sys.argv[3]) and all(map(math.isfinite,loss))
PY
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
