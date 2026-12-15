#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ./activate-act.sh
export HF_HUB_OFFLINE=1
name="${1:-cup_auto_01}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
python - "$name" <<'PY'
import sys,json,torch
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
repo='local/'+sys.argv[1]
root=Path('datasets')/repo
meta=json.loads((root/'meta/info.json').read_text())
print(repo,meta['codebase_version'],meta['total_episodes'],'episodes,',meta['total_frames'],'frames,',meta['fps'],'fps')
if not meta['total_episodes']: raise SystemExit('尚未保存任何成功回合。')
ds=LeRobotDataset(repo, root=root)
assert ds.num_frames==meta['total_frames'] and ds.fps==60
for i in (0,ds.num_frames//2,ds.num_frames-1):
    x=ds[i]
    for k,n in [('action',8),('observation.state',9),('object_position.blue_cup',3),('object_position.pink_cup',3),('lighting.rect_light',2)]:
        assert x[k].numel()==n and torch.isfinite(x[k]).all(),k
    for cam in ('front','wrist'):
        y=x['observation.images.'+cam]
        assert tuple(y.shape)==(3,480,640) and float(y.std())>0
    print(i,'front + wrist OK, state/action OK, task:',x['task'])
PY
if [[ "${2:-}" == view ]]; then
    lerobot-dataset-viz --repo-id "local/$name" --root "datasets/local/$name" --episode-index 0 --num-workers 0
fi
