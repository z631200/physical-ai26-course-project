"""P5-A3 read-only: decode every frame of both camera videos and compare with meta (per-episode ranges).
usage: physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_video_count.py <dataset root> <out.json>"""
import json
import sys
from pathlib import Path

import av
import pyarrow.parquet as pq

root, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((root / 'meta/info.json').read_text())
eps = pq.read_table(root / 'meta/episodes').to_pylist()
res = dict(root=str(root), total_frames=info['total_frames'], cameras={})
ok = True
for cam in ('observation.images.front', 'observation.images.wrist'):
    files = sorted((root / 'videos' / cam).rglob('*.mp4'))
    n, shapes, bad = 0, set(), 0
    for f in files:
        with av.open(str(f)) as c:
            for fr in c.decode(video=0):
                shapes.add((fr.height, fr.width))
                n += 1
    want = sum(e['length'] for e in eps)
    span = [(e[f'videos/{cam}/from_timestamp'], e[f'videos/{cam}/to_timestamp'], e['length']) for e in eps]
    ts_ok = all(abs((b - a) * info['fps'] - L) < 0.5 for a, b, L in span)
    res['cameras'][cam] = dict(files=len(files), decoded=n, expected=want, shapes=sorted(shapes), timestamps_match_lengths=ts_ok)
    ok &= n == want == info['total_frames'] and shapes == {(480, 640)} and ts_ok
res['status'] = 'PASS' if ok else 'FAIL'
with out.open('x') as fh:
    json.dump(res, fh, indent=2)
    fh.write('\n')
print(json.dumps(res))
sys.exit(0 if ok else 1)
