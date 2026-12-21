"""Read-only P5-C4 backup and paired baseline inference checks."""

import json, math, re, subprocess
from pathlib import Path
import torch
from safetensors.torch import load_file
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

if not __debug__:
    raise RuntimeError("assertions required")
ws = Path(__file__).resolve().parents[1]
project = ws / "physical-ai26-course-project"
base = ws / "glows-results/p5c"
run = "cup_p5c_recovery"
saved = base / project.name / "outputs/train" / run / "checkpoints"
steps = list(range(11234, 56171, 11234))
assert sorted(x.name for x in saved.iterdir()) == [f"{s:06d}" for s in steps] + ["last"]
assert (saved / "last").is_symlink() and (saved / "last").samefile(saved / "056170")
for suffix, n, root in [
    ("", 56, saved),
    ("-final", 8, saved / "056170/pretrained_model"),
]:
    manifest = base / (run + suffix + ".sha256")
    lines = manifest.read_text().splitlines()
    paths = {str(f.relative_to(base)) for f in root.rglob("*") if f.is_file()} | {
        run + "-train.log"
    }
    assert len(paths) == len(lines) == n and paths == {s[66:] for s in lines}
    subprocess.run(["sha256sum", "--quiet", "-c", manifest.name], cwd=base, check=True)
    print("SHA256 PASS", n)
log = (base / (run + "-train.log")).read_text()
assert (
    "End of training" in log
    and list(map(int, re.findall(r"Checkpoint policy after step (\d+)", log))) == steps
)
loss = list(map(float, re.findall(r"epch:[\d.]+ loss:(\S+)", log)))
assert len(loss) == 112 and all(map(math.isfinite, loss))
print(
    "Loss count, first, last, last 10 mean",
    len(loss),
    loss[0],
    loss[-1],
    sum(loss[-10:]) / 10,
)
torch.set_num_threads(4)
for step in steps:
    c = saved / f"{step:06d}"
    p, t = c / "pretrained_model", c / "training_state"
    assert len(list(p.iterdir())) == 7 and len(list(t.iterdir())) == 4
    assert json.loads((t / "training_step.json").read_text())["step"] == step
    assert json.loads((t / "optimizer_param_groups.json").read_text())
    assert "torch_cuda_rng_state" in load_file(t / "rng_state.safetensors")
    opt = load_file(t / "optimizer_state.safetensors")
    assert (
        len(opt) == 459
        and [v.item() for k, v in opt.items() if k.endswith("/step")] == [step] * 153
    )
    assert all(torch.isfinite(v).all() for v in opt.values())
    del opt
    for f in p.glob("*.safetensors"):
        tensors = load_file(f)
        assert tensors and all(torch.isfinite(v).all() for v in tensors.values())
        del tensors
    print(step, "training state + weights PASS")
assert torch.cuda.is_available()
print("CUDA", torch.cuda.get_device_name(0), torch.__version__)
ds = LeRobotDataset(
    "local/" + run, root=project / "datasets/local" / run, video_backend="torchcodec"
)
assert len(ds) == 45400
samples = []
for ep in (0, 5, 25, 49):
    meta = ds.meta.episodes[ep]
    for i in (meta["dataset_from_index"], meta["dataset_to_index"] - 1):
        item = ds[i]
        samples.append(
            {
                **{
                    k: v.unsqueeze(0)
                    for k, v in item.items()
                    if k.startswith("observation.")
                },
                "task": [item["task"]],
            }
        )
dev = {"device_processor": {"device": "cuda"}}
for name, c in [(run, saved / f"{s:06d}") for s in steps] + [
    ("cup_v5_eval", project / "outputs/train/cup_v5_eval/checkpoints/056170")
]:
    p = c / "pretrained_model"
    d = json.loads((p / "train_config.json").read_text())
    assert (
        d["job_name"] == name
        and not d["resume"]
        and d["dataset"]["repo_id"] == "local/" + name
    )
    assert not d["dataset"]["image_transforms"]["enable"]
    assert (
        d["seed"],
        d["batch_size"],
        d["num_workers"],
        d["steps"],
        d["save_freq"],
    ) == (123, 4, 4, 56170, 11234)
    model = (
        get_policy_class("act")
        .from_pretrained(p, local_files_only=True, strict=True)
        .cuda()
        .eval()
    )
    cfg = model.config
    assert (
        cfg.chunk_size == cfg.n_action_steps == 100
        and cfg.temporal_ensemble_coeff is None
    )
    assert cfg.optimizer_lr == cfg.optimizer_lr_backbone == 1e-5
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=p, preprocessor_overrides=dev, postprocessor_overrides=dev
    )
    with torch.inference_mode():
        for x in samples:
            y = post(model.predict_action_chunk(pre(dict(x))))
            assert y.shape == (1, 100, 8) and torch.isfinite(y).all()
    print(name, c.name, "CUDA inference PASS", len(samples), tuple(y.shape))
    del model
print("C4 FULL PASS")
