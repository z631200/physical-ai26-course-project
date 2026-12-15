# Cup Stacking · Entry Level

Use the provided state machine to collect LeRobot v3 demonstrations for
`HCIS-CupStacking-SingleArm-v0`. Train ACT using the front and wrist cameras
and joint state. Evaluate with the unchanged `eval/cup_stacking_eval.py`.

## Experiment plan

| Run | Collection attempts | Collection seed | ACT steps | Evaluation episodes |
|---|---:|---:|---:|---:|
| cup_smoke | 3 | 101 | 100 | 2 |
| cup_a | 50 | 202 | 5,000 | 50 |
| cup_b | 50 | 202 | 5,000 | 50 |

These are starting budgets. Keep the training seed (123), batch size (start at
4), action chunk and execution horizon (100), and evaluation seed (42) fixed
between A and B. Use one environment and a 20-second timeout. Log successful
demonstrations separately from attempts.

## Position coverage

[The position spec](../my_specs/object_pose.ttl) divides each cup's public
20 cm × 20 cm start area into nine cells. Two saved examples per cell test
repeated sampling with a small collection budget. Both cups must start in
covered cells for a rollout to count as covered. Report empty groups as N/A.

Use default collection settings for A. Compare failures with underrepresented
cells, then adjust only the collection position ranges for B if supported by
the evidence. Keep separate datasets, stores and checkpoints. Check that the
initial factors match by episode in the two rollout logs before comparing
success rates. Report differences in saved dataset size and other limitations.

Follow [setup](getting_started.md) and [ACT training](lerobot_training.md).
From the general environment, set HF_USER, RUN and LOG to the dataset owner,
run name and rollout JSONL path. Run ingest and verify before training, then
compare after evaluation. Archive results before repeating ingest or verify.

```bash
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/$RUN"
uv run python scripts/store.py verify --store "stores/$RUN" --spec my_specs/object_pose.ttl
uv run python scripts/store.py compare --store "stores/$RUN" --spec my_specs/object_pose.ttl --rollout-log "$LOG"
```

No training or evaluation results have been collected yet.
