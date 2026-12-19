"""Rebuild the machine-readable experiment records from local logs.

Reads only: dataset meta, recording diagnostics, training configs and logs,
rollout logs. Writes CSV files next to this script. Nothing else is touched.

Usage (from anywhere): python3 -I ~/桌面/phyai_team/experiment_records/build_records.py
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent                      # workspace ~/桌面/phyai_team
if not (WS / "physical-ai26-course-project").is_dir():   # copy inside local_workspace
    WS = Path.home() / "桌面" / "phyai_team"
REPO = WS / "physical-ai26-course-project"

# Recording runs that produced a dataset. Settings not stored in the
# diagnostics header (state machine for cup_a / cup_auto_01) are noted here.
DATASETS = [
    # name, diag file, record log, state machine, note
    ("cup_auto_01", None, "record-auto.log", "official", "smoke only; save rule sm"),
    ("cup_auto_02", None, None, "official", "duplicate trajectory of cup_auto_01"),
    ("cup_manual_01", None, None, "keyboard teleop", "41.8 s demo, excluded from experiments"),
    ("cup_a", "cup_a.jsonl", "record-cup_a.log", "official", "default collection ranges"),
    ("cup_v3_pilot", "cup_v3_pilot.jsonl", "record-cup_v3_pilot.log", "v3", "default collection ranges"),
    ("cup_v3_wide", "cup_v3_wide.jsonl", "record-cup_v3_wide.log", "v3", "eval-size range but default centre (offset)"),
    ("cup_v3_eval", "cup_v3_eval.jsonl", "record-cup_v3_eval.log", "v3", "eval ranges and centres"),
    ("cup_v5_eval", "cup_v5_eval.jsonl", "record-cup_v5_eval.log", "v5", "eval ranges and centres; current baseline"),
]

# Rollouts: file stem -> (label, horizon, diagnostics file, terminal log, note)
ROLLOUTS = {
    "20261215-152459": ("smoke", None, None, "smoke-rollout.log", "interrupted, empty log"),
    "20261215-160020": ("smoke", 100, None, "smoke-rollout-gui.log", "100-step smoke model"),
    "20261215-210751": ("v3_pilot", 100, None, "cup_v3_pilot-rollout-h100.log", ""),
    "20261215-211315": ("v3_pilot", 20, None, "cup_v3_pilot-rollout-h20.log", ""),
    "20261216-005320": ("v3_eval", 100, None, None, "terminal log overwritten by 012319 run"),
    "20261216-005723": ("v3_eval", 20, None, None, "terminal log overwritten by 012729 run"),
    "20261216-012319": ("v3_eval", 100, None, "cup_v3_eval-rollout-h100.log", "repeat of 005320"),
    "20261216-012729": ("v3_eval", 20, None, "cup_v3_eval-rollout-h20.log", "repeat of 005723"),
    "20261216-013546": ("v3_eval", 100, "cup_v3_eval-rollout-diag-h100.jsonl", "cup_v3_eval-diag-h100.log", "diagnostic wrapper"),
    "20261216-013951": ("v3_eval", 20, "cup_v3_eval-rollout-diag-h20.jsonl", "cup_v3_eval-diag-h20.log", "diagnostic wrapper"),
    "20261216-132513": ("v3_eval@023452", 100, "cup_v3_eval-rollout-diag-023452-h100.jsonl", "cup_v3_eval-diag-023452-h100.log", "checkpoint swap"),
    "20261216-132935": ("v3_eval@046904", 100, "cup_v3_eval-rollout-diag-046904-h100.jsonl", "cup_v3_eval-diag-046904-h100.log", "checkpoint swap"),
    "20261216-162030": ("v5_eval", 100, "cup_v5_eval-rollout-diag-h100.jsonl", "cup_v5_eval-diag-h100.log", ""),
    "20261216-162454": ("v5_eval", 20, "cup_v5_eval-rollout-diag-h20.jsonl", "cup_v5_eval-diag-h20.log", ""),
    "20261216-163325": ("v5_eval", 50, "cup_v5_eval-rollout-diag-h50.jsonl", "cup_v5_eval-diag-h50.log", ""),
    "20261216-163812": ("v5_eval TE", 1, "cup_v5_eval-rollout-diag-te.jsonl", "cup_v5_eval-diag-te.log", "temporal ensembling coeff 0.01"),
    "20261219-150547": ("v5_eval@056170", 100, "p1-b1-056170-diag.jsonl", "p1-b1-056170-rollout.log", "P1 checkpoint comparison, batch b1, copy in outputs/v5_ckpt_dev/b1/056170"),
    "20261219-151020": ("v5_eval@011234", 100, "p1-b1-011234-diag.jsonl", "p1-b1-011234-rollout.log", "P1 checkpoint comparison, batch b1, copy in outputs/v5_ckpt_dev/b1/011234"),
    "20261219-151420": ("v5_eval@022468", 100, "p1-b1-022468-diag.jsonl", "p1-b1-022468-rollout.log", "P1 checkpoint comparison, batch b1, copy in outputs/v5_ckpt_dev/b1/022468"),
    "20261219-151821": ("v5_eval@033702", 100, "p1-b1-033702-diag.jsonl", "p1-b1-033702-rollout.log", "P1 checkpoint comparison, batch b1, copy in outputs/v5_ckpt_dev/b1/033702"),
    "20261219-152217": ("v5_eval@044936", 100, "p1-b1-044936-diag.jsonl", "p1-b1-044936-rollout.log", "P1 checkpoint comparison, batch b1, copy in outputs/v5_ckpt_dev/b1/044936"),
    "20261219-160025": ("v5_eval@044936 b2", 100, "p1-b2-044936-diag.jsonl", "p1-b2-044936-rollout.log", "P1-B paired replication, seed 20261219, copy in outputs/v5_ckpt_dev/b2/044936"),
    "20261219-161957": ("v5_eval@056170 b2", 100, "p1-b2-056170-diag.jsonl", "p1-b2-056170-rollout.log", "P1-B paired replication, seed 20261219, copy in outputs/v5_ckpt_dev/b2/056170"),
}

TRAIN_RUNS = [
    ("cup_smoke", "smoke-train.log"),
    ("cup_v3_pilot", "cup_v3_pilot-train.log"),
    ("cup_v3_eval", "cup_v3_eval-train.log"),
    ("cup_v5_eval", "cup_v5_eval-train.log"),
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name, header, rows):
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


def datasets():
    rows = []
    for name, diag, log, sm, note in DATASETS:
        info = json.load(open(REPO / "datasets/local" / name / "meta/info.json"))
        seed = attempts = saved = cup_range = light_range = labels = ""
        if diag:
            d = read_jsonl(WS / "diagnostics" / diag)
            h, att = d[0], d[1:]
            seed, attempts = h.get("seed", ""), len(att)
            saved = sum(1 for a in att if a.get("saved_this"))
            cup_range = h.get("cup_range", "default")
            light_range = h.get("light_range", "default")
            counts = {}
            for a in att:
                counts[a.get("label")] = counts.get(a.get("label"), 0) + 1
            labels = ";".join(f"{k}={v}" for k, v in sorted(counts.items()))
        elif log and (WS / log).exists():
            m = re.search(r"Environment seed\s*:\s*(\d+)", (WS / log).read_text(errors="ignore"))
            seed = m.group(1) if m else ""
        rows.append([name, sm, seed, cup_range, light_range, attempts, saved,
                     info["total_episodes"], info["total_frames"], info["fps"],
                     labels, f"diagnostics/{diag}" if diag else "", log or "", note])
    write_csv("datasets.csv",
              ["dataset", "state_machine", "collect_seed", "cup_range", "light_range",
               "attempts", "saved_by_diag", "episodes", "frames", "fps",
               "attempt_labels", "diagnostics", "record_log", "note"], rows)


def training():
    rows = []
    (HERE / "loss").mkdir(exist_ok=True)
    pat = re.compile(r"step:(\S+) smpl:\S+ ep:\S+ epch:([0-9.]+) .*?loss:([0-9.]+)")
    for run, log in TRAIN_RUNS:
        tdir = REPO / "outputs/train" / run
        cfg = json.load(open(tdir / "checkpoints/last/pretrained_model/train_config.json"))
        p = cfg["policy"]
        ckpts = sorted(x.name for x in (tdir / "checkpoints").iterdir() if x.name != "last")
        pts = []
        for line in (WS / log).read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                s = m.group(1)
                mult = 1000 if s.endswith("K") else 1
                pts.append((float(s.rstrip("K")) * mult, float(m.group(2)), float(m.group(3))))
        with open(HERE / "loss" / f"{run}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step_as_logged", "epoch", "loss"])
            w.writerows(pts)
        rows.append([run, cfg["dataset"]["repo_id"], p["type"], cfg["seed"], cfg["batch_size"],
                     cfg["steps"], p.get("chunk_size"), p.get("n_action_steps"),
                     p.get("optimizer_lr"), p.get("kl_weight"), p.get("use_vae"),
                     cfg["dataset"].get("image_transforms", {}).get("enable"),
                     "+".join(p["input_features"].keys()),
                     pts[0][2] if pts else "", pts[-1][1] if pts else "", pts[-1][2] if pts else "",
                     " ".join(ckpts), log])
    write_csv("training_runs.csv",
              ["run", "dataset", "policy", "train_seed", "batch_size", "steps", "chunk_size",
               "n_action_steps", "lr", "kl_weight", "use_vae", "image_aug", "inputs",
               "first_logged_loss", "final_epoch", "final_logged_loss", "checkpoints", "train_log"], rows)


def rollouts():
    rows, eps = [], []
    for f in sorted((REPO / "outputs/rollout").glob("*.jsonl")):
        label, h, diag, log, note = ROLLOUTS.get(f.stem, ("?", None, None, None, "not catalogued"))
        lines = read_jsonl(f)
        head = lines[0] if lines else {}
        ep = [x for x in lines if x.get("type") == "episode"]
        succ = sum(1 for x in ep if x.get("status") == "succeeded")
        rows.append([f.stem, label, head.get("checkpoint", ""), h if h is not None else "",
                     head.get("seed", ""), head.get("episode_length_s", ""), head.get("num_envs", ""),
                     len(ep), succ, f"diagnostics/{diag}" if diag else "", log or "", note])
        for x in ep:
            fac = x.get("factors", {})
            b = fac.get("object_position", {}).get("blue_cup", ["", "", ""])
            pk = fac.get("object_position", {}).get("pink_cup", ["", "", ""])
            li = fac.get("lighting", {}).get("rect_light", ["", ""])
            eps.append([f.stem, label, h if h is not None else "", x.get("episode"), x.get("status"),
                        b[0], b[1], pk[0], pk[1], li[0], li[1], x.get("instruction", "")])
    write_csv("rollouts.csv",
              ["rollout", "label", "checkpoint", "action_horizon", "eval_seed", "episode_s",
               "num_envs", "episodes", "succeeded", "diagnostics", "terminal_log", "note"], rows)
    write_csv("rollout_episodes.csv",
              ["rollout", "label", "action_horizon", "episode", "status", "blue_x", "blue_y",
               "pink_x", "pink_y", "light_intensity", "light_color_temp", "instruction"], eps)


if __name__ == "__main__":
    datasets()
    training()
    rollouts()
