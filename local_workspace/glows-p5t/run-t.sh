#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case ${1:-} in
  smoke) run=p5t_smoke; end=56190; save=56190; freq=5 ;;
  train|dry-run|check) run=cup_p5t_r1; end=224680; save=56170; freq=500 ;;
  *) echo 'Use dry-run | check | smoke | train'; exit 2 ;;
esac
sha256sum -c --quiet SHA256SUMS
if [[ -n ${ACT_ENV:-} ]]; then source "$ACT_ENV/bin/activate"; fi
if [[ -n ${VIRTUAL_ENV:-} ]]; then export PYTHONPATH="$VIRTUAL_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"; fi
export TORCH_HOME="$PWD/torch" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd physical-ai26-course-project
out=outputs/train/$run
log=../$run-train.log
args=(--config_path=outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model/train_config.json
      --resume=true --output_dir="$out" --job_name="$run" --steps="$end" --save_freq="$save" --log_freq="$freq")
if [[ $1 == dry-run || $1 == check ]]; then
  printf '%q ' python -u ../resume.py fit "${args[@]}"; echo
  mode=config
  if [[ $1 == check ]]; then mode=check; fi
  python -u ../resume.py "$mode" "${args[@]}"
  python -u ../resume.py config "${args[0]}" --resume=true --output_dir=outputs/train/p5t_smoke --job_name=p5t_smoke --steps=56190 --save_freq=56190 --log_freq=5
  exit 0
fi
for file in "$out" "$log" "../$run.sha256"; do
  if [[ -e $file || -L $file ]]; then echo "STOP existing $file"; exit 1; fi
done
if [[ $1 == train ]]; then
  (cd .. && sha256sum -c --quiet p5t_smoke.sha256)
  grep -q 'RESTORE PASS step=56170' ../p5t_smoke-train.log
fi
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
set -C
printf '%q ' python -u ../resume.py fit "${args[@]}" > "$log"
echo >> "$log"
nvidia-smi >> "$log"
python -u ../resume.py fit "${args[@]}" 2>&1 | tee -a "$log"
cd ..
sha256sum -c --quiet SHA256SUMS
python verify-t.py "$run"
find "physical-ai26-course-project/$out" "$run-train.log" -type f -print0 | sort -z | xargs -0 sha256sum > "$run.sha256"
sha256sum -c --quiet "$run.sha256"
echo "Completed $run at $end. Verify $run.sha256 after download."
