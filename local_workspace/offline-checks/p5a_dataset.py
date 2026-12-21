"""Read existing LeRobot v3 outputs only. The first saved frame follows step six."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CAMS = ('observation.images.front', 'observation.images.wrist')
POS = ('object_position.blue_cup', 'object_position.pink_cup')
LIGHT = 'lighting.rect_light'


def check(valid, message):
    if not valid:
        raise ValueError(message)


def video_samples(root, info, meta):
    """Decode sequentially, including all file boundaries. Return sample evidence per episode."""
    import av
    samples = []
    for cam in CAMS:
        files = {}
        for ep in meta:
            prefix = f'videos/{cam}/'
            path = root / info['video_path'].format(video_key=cam, chunk_index=ep[prefix+'chunk_index'],
                                                    file_index=ep[prefix+'file_index'])
            start, targets = files.setdefault(path, (0, {}))
            n = ep['length']
            for k, j in [('from_timestamp', start), ('to_timestamp', start+n)]:
                check(abs(ep[prefix+k]*60-j) < .5, f'{cam} {k} episode {ep["episode_index"]}')
            for frame in (0, n//2, n-1):
                targets[start+frame] = (ep['episode_index'], frame)
            files[path] = start+n, targets
        for path, (expected, targets) in files.items():
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                check((stream.width, stream.height, stream.average_rate) == (640, 480, 60), str(path))
                stream.thread_type = 'AUTO'
                count = 0
                for frame in container.decode(stream):
                    if count in targets:
                        ep, idx = targets[count]
                        check(frame.pts is not None and abs(float(frame.time)*60-count) < .5, f'video time {path}')
                        rgb = frame.to_ndarray(format='rgb24')
                        check(rgb.shape == (480,640,3) and np.ptp(rgb) > 0, f'blank/frame shape {cam} {ep} {idx}')
                        samples.append(dict(camera=cam, episode=ep, frame=idx, rgb_mean=rgb.mean((0,1)).round(2).tolist()))
                    count += 1
                check(count == expected, f'{path} frames {count} != {expected}')
    check(len(samples) == 6*len(meta), 'video sample count')
    return samples


def verify_stats(root, arrays):
    stats = json.loads((root/'meta/stats.json').read_text())
    json.dumps(stats, allow_nan=False)
    errors = {}
    for cam in CAMS:
        s = stats[cam]
        check(s['count'][0] > 0 and all(np.asarray(s[k]).size == 3 and
              np.all((0 <= np.asarray(s[k])) & (np.asarray(s[k]) <= 1)) for k in ('min','max','mean','std')),
              f'{cam} stats')
    boundaries = np.flatnonzero(np.diff(arrays['episode_index'])) + 1
    for key in ('observation.state', 'action', *POS, LIGHT):
        x = arrays[key].astype(np.float32)
        # Reproduce LeRobot's float32 per-episode mean-of-squares and weighted merge.
        groups = np.split(x, boundaries)
        weights = list(map(len, groups))
        means = np.array([g.mean(0) for g in groups])
        variances = np.maximum(0, np.array([(g**2).mean(0) for g in groups]) - means**2)
        mean = np.average(means, axis=0, weights=weights)
        std = np.sqrt(np.average(variances+(means-mean)**2, axis=0, weights=weights))
        check(stats[key]['count'] == [len(x)], f'{key} count')
        for field, expected in [('mean',mean), ('std',std), ('min',x.min(0)), ('max',x.max(0))]:
            actual = np.asarray(stats[key][field])
            check(actual.shape == expected.shape, f'{key} {field} shape')
            error = float(np.max(np.abs(actual - expected)))
            errors[key+'/'+field] = error
            tol = 1e-6 * max(1., float(np.max(np.abs(expected))))
            check(error <= tol, f'{key} {field} error {error} > {tol}')
    return errors


def inspect_data(root: Path, saved, videos=False):
    info = json.loads((root/'meta/info.json').read_text())
    lengths = [r['steps']-5 for r in saved]
    total = sum(lengths)
    check(info['codebase_version'] == 'v3.0' and info['fps'] == 60, 'version/fps')
    check(len(saved) == info['total_episodes'] and total == info['total_frames'], 'info totals')
    for k, size in [('action',8), ('observation.state',9), (LIGHT,2), *[(c,3) for c in POS]]:
        f = info['features'][k]
        check(f['shape'] == [size] and f['dtype'] == 'float32', f'{k} schema')
    for cam in CAMS:
        f = info['features'][cam]
        check(f['dtype'] == 'video' and f['shape'] == [480,640,3] and f['video_info']['video.fps'] == 60,
              f'{cam} schema')
    tasks = {r['task_index']:r['__index_level_0__'] for r in pq.read_table(root/'meta/tasks.parquet').to_pylist()}
    check(len(tasks) == info['total_tasks'], 'task count')
    meta = pq.read_table(root/'meta/episodes').to_pylist()
    meta.sort(key=lambda r:r['episode_index'])
    check([r['episode_index'] for r in meta] == list(range(len(saved))), 'episode metadata')
    table = pq.read_table(root/'data').sort_by([('index','ascending')])
    x = {k:np.asarray(table[k].to_pylist()) for k in table.column_names}
    check(all(np.isfinite(col).all() for col in x.values()), 'nonfinite parquet')
    check(np.array_equal(x['index'],np.arange(total)), 'frame index sequence')
    for k in ('action','observation.state',LIGHT,*POS):
        check(x[k].shape == (total,*info['features'][k]['shape']), f'{k} actual shape')
    first = []
    pos = 0
    for i, (ep,n,r) in enumerate(zip(meta,lengths,saved)):
        sl = slice(pos,pos+n)
        check((ep['length'],ep['dataset_from_index'],ep['dataset_to_index']) == (n,pos,pos+n), f'episode {i} span')
        check(np.all(x['episode_index'][sl] == i) and np.array_equal(x['frame_index'][sl],np.arange(n)),
              f'episode {i} index')
        check(np.max(np.abs(x['timestamp'][sl]-np.arange(n)/60)) < 1e-4, f'episode {i} timestamps')
        tid = x['task_index'][pos]
        check(np.all(x['task_index'][sl] == tid) and ep['tasks'] == [tasks[tid]], f'episode {i} task')
        check(np.all(x[LIGHT][sl] == x[LIGHT][pos]), f'episode {i} light changes')
        grip = [-1 if 2 <= row[1] <= 5 else 1 for row in r['sm_log'][5:]]
        check(np.array_equal(x['action'][sl,7],grip), f'episode {i} saved gripper')
        xyz = np.concatenate([x[k][pos] for k in POS])
        check(np.allclose(xyz,r['sm_log'][6][8:14],atol=5.1e-6,rtol=0), f'episode {i} first frame vs diag')
        first.append(dict(episode=i, frames=n, blue=xyz[:3].tolist(), pink=xyz[3:].tolist(),
                          light=x[LIGHT][pos].tolist(), task=tasks[tid]))
        pos += n
    return dict(root=str(root), frames=total, episodes=first, stats_errors=verify_stats(root,x),
                video_samples=video_samples(root,info,meta) if videos else [])
