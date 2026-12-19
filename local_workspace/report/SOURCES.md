# Sources of the numbers in report_draft.md

All paths are relative to the workspace root (`~/桌面/phyai_team`). Every figure can be rebuilt offline (no simulator,
no GPU) with `physical-ai26-course-project/.venv/bin/python experiment_records/<script>`.

| Report item | Source | Rebuild |
|---|---|---|
| Fig. 1, dataset example (V5 ep 0, key frames 0/390/617/844/950) | `datasets/local/cup_v5_eval` via LeRobotDataset | `plot_dataset_example.py [repo] [episode]` → `figures/dataset_example_cup_v5_eval_ep0.{png,json}` |
| Fig. 2, official viewer | `lerobot-dataset-viz --repo-id local/cup_v5_eval --root datasets/local/cup_v5_eval --episode-index 0 --num-workers 0` (needs `.venv/bin` on PATH for the `rerun` binary), window captured with `xwd` | log `cup_v5_eval-viz-ep0.log` → `figures/viz_cup_v5_eval_ep0_rerun.png` |
| Table 2–4, dataset counts | `experiment_records/datasets.csv`, `PROJECT_HANDOFF.md` §0.2, §7 | — |
| Table 3, V7 series | `PROJECT_HANDOFF.md` §0.3, `diagnostics/v7*_seed505.jsonl` | — |
| Fig. 3, coverage; pair counts | `stores/<name>/dataset.ttl`, `my_specs/object_pose.ttl` (course `lattice_index`) | `plot_coverage.py` → `figures/coverage_datasets.{png,svg,csv,json}` |
| Fig. 4, carry V5 vs V7.8-C2 | `diagnostics/cup_v5_eval.jsonl` (attempts 1–3), `diagnostics/v78_seed505.jsonl` | `plot_v5_v78_carry.py` → `figures/carry_v5_vs_v78.{png,svg,json}` |
| Fig. 5, loss curves | `cup_v3_eval-train.log`, `cup_v5_eval-train.log`, `train_config.json` of the last checkpoints | `plot_v3_v5_loss.py` → `figures/cup_v3_eval_loss.*`, `figures/cup_v3_v5_loss_overlay.*` (V5 alone: `plot_v5_loss.py`) |
| Table 5–6, ACT settings | `physical-ai26-course-project/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model/train_config.json` | — |
| Table 8, short tests | `experiment_records/rollouts.csv`, `rollout_episodes.csv`, `diagnostics/cup_v*_eval-rollout-diag-*.jsonl`, handoff §1 | — |
| §4.5 compare | `cup_v5_eval-compare-{h100,h20,h50,te}.log`, `figures/v5_compare/` (E48) | — |
| Table 7, checkpoints (P1, E50) | `physical-ai26-course-project/outputs/v5_ckpt_dev/b1/<ckpt>/` (official JSONL, diag, log, shots); workspace copies `diagnostics/p1-b1-<ckpt>-diag.jsonl`, `p1-b1-<ckpt>-{rollout,compare}.log`, `experiment_records/p1_b1_summary.json` | `python3 -I offline-checks/p1_ckpt_summary.py b1`; runs: `bash run-p1-ckpt.sh b1 <ckpt>` (needs the simulator) |
| Fig. 6, rollout frames | `outputs/v5_ckpt_dev/b1/044936/shots/` (xwd captures, every 4 s) | `plot_p1_rollout_frames.py` → `figures/p1_rollout_frames_044936.png` |
| §§4.3, 4.6–4.7, Table 9, Figs. 7–8 (P1.5, E51 revised) | E50 run dirs + `diagnostics/cup_v5_eval.jsonl`; front-camera pose from `eval/cup_stacking_eval.py` | `physical-ai26-course-project/.venv/bin/python -I offline-checks/p15_descent.py b1` → `experiment_records/p15_{episodes,demos}.csv`, `p15_summary.json`; figures `plot_p15_descent.py` → `figures/p15_descent_examples.png`, `figures/p15_along_after_align.png` |
| Table 7b (P1-B, E52) | `outputs/v5_ckpt_dev/b2/{044936,056170}/` (official `20261219-160025.jsonl`, `20261219-161957.jsonl`, diag, logs, shots); workspace copies `diagnostics/p1-b2-*-diag.jsonl`, `p1-b2-*-{rollout,compare}.log` | runs: `bash run-p1b.sh` (simulator); analysis `physical-ai26-course-project/.venv/bin/python -I offline-checks/p15_descent.py b2` → `experiment_records/b2/` (`paired`, `by_ckpt`) |
| Wilson intervals | z = 1.96: 0/5 → 0–43.4 %, 1/5 → 3.6–62.4 % | — |

Notes
- Fig. 4 uses the pre-command `sm_log` on a common axis per start; the save rule's own values (post-step monitor,
  each run's own direction) are 0.596 / 0.339 / 0.017 mm for V7.8-C2 and are the ones quoted in Table 3.
- `cup_v3_eval` and `cup_v5_eval` have identical initial cup positions (same collection seed 505); the coverage
  counts in Fig. 3 are therefore identical.

### Event analysis and planned replication

- `p15_summary.json` records `totals`, `by_ckpt`, `paired`, `chunks` and individual `rows`. The ten aligned failures
  use `exclusive == "aligned, failed"`. The offset fields are `hold.hand_rel_blue_change` (net) and
  `hold.peak_rel_xy_mm` (maximum excursion relative to lift). `D_uncertain` and `D_timing_unstable` differ.
- The command analysis uses complete [b−10, b+9] windows during the hold. Loss timing uses all first X events
  with a previous refresh. The two windows are reported together. The signed command in `trace_full` is rounded.
  The raw-command event in `cup_diag.py` defines R. The last control step has no position sample.
- P1-B is a [planned development comparison](../PROJECT_HANDOFF.md#p1-b2) within this project. No P1-B
  outcomes are included. Its offline outputs belong under `experiment_records/b2/`.
