"""Build the paired C1 dataset in isolation. All indices except start are zero-based."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_trial import (  # noqa: E402
    WS,
    DS,
    V5,
    CAMS,
    GROUPS,
    baseline,
    match_pair,
    check_motion,
    require,
    inspect_data,
    prefixes,
)

PICKS = tuple(range(1, 47, 5))
FORMAL = 'cup_p5c_recovery'
RAW = 'cup_p5c_ten'
TRIAL = WS / 'p5c/trials/r2'
C3 = WS / 'p5c/formal_r1'
C2 = WS / 'experiment_records/p5/c2'


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


class Source:
    def __init__(self, root, records):
        self.root = root
        self.records = records
        self.info = json.loads((root / 'meta/info.json').read_text())
        self.episodes = pq.read_table(root / 'meta/episodes').sort_by([('episode_index', 'ascending')])
        self.meta = self.episodes.to_pylist()
        self.data = pq.read_table(root / 'data').sort_by([('index', 'ascending')])
        self.tasks = pq.read_table(root / 'meta/tasks.parquet')
        self.names = {t['__index_level_0__']: t['task_index'] for t in self.tasks.to_pylist()}
        require(len(self.meta) == len(records), 'missing episodes')

    def clip(self, j, cam):
        e = self.meta[j]
        k = 'videos/' + cam + '/'
        path = self.root / self.info['video_path'].format(
            video_key=cam, chunk_index=e[k + 'chunk_index'], file_index=e[k + 'file_index']
        )
        return path, round(e[k + 'from_timestamp'] * 60), e['length']


def validate_mapping(rows):
    require(len(rows) == 50, 'missing episode')
    for i, row in enumerate(rows):
        require(row['episode_index'] == i and row['start'] == i + 1, 'order or duplicate')
        require(row['shift_mm'] == {0: 25, 5: 40}.get(i % 10, 0), 'wrong assignment')
    require(len({(x['source'], x['source_episode']) for x in rows}) == 50, 'duplicate source')


def plan(formal):
    base, vd = baseline()
    v = Source(DS / V5, base)
    pairs = [(v, i) for i in range(50)]
    vb = prefixes(v.root)
    groups = [(C3, RAW, PICKS)] if formal else [(TRIAL / g, 'p5c_trial_' + g, ids) for g, ids in GROUPS.items()]
    for folder, name, ids in groups:
        root = folder / 'datasets/local' / name
        with (folder / 'diag.jsonl').open() as f:
            header = json.loads(next(f))
            batch = list(map(json.loads, f))
        require(
            header['mode'] == ('formal' if formal else 'trial')
            and header['seed'] == 505
            and header['sm'] == 'p5c'
            and tuple(header['picks']) == ids == tuple(r['attempt'] for r in batch)
            and Path(header['dataset']) == root.resolve()
            and root == root.resolve(),
            'source provenance',
        )
        require([r['saved_total'] for r in batch] == list(range(1, len(ids) + 1)), 'exports')
        if formal:
            require('C1 FINALIZED ' + str(root) in (folder / 'sim.log').read_text(), 'incomplete formal run')
            require(not any(p.is_symlink() for p in root.rglob('*')), 'linked inputs')
        src = Source(root, batch)
        require(src.info['features'] == v.info['features'], 'different features')
        data = inspect_data(root, batch, videos=True)
        x = prefixes(root)
        for j, r in enumerate(batch):
            i = r['attempt'] - 1
            match_pair(r, base[i], data['episodes'][j], vd['episodes'][i])
            check_motion(r, base[i])
            n = sum(r['phase_steps'][:4]) - 5
            require(np.array_equal(vb[i][:n], x[j][:n]), f'prefix {i + 1}')
            pairs[i] = (src, j)
    rows = []
    pos = 0
    for i, (s, j) in enumerate(pairs):
        e = s.meta[j]
        r = s.records[j]
        require(r['attempt'] == i + 1 and (s is v) == (i % 5 != 0), 'index drift')
        require(e['length'] == r['steps'] - 5 and e['tasks'] == v.meta[i]['tasks'], 'length/task')
        f = vd['episodes'][i]
        rows.append(
            dict(
                episode_index=i,
                start=i + 1,
                shift_mm=r.get('shift_mm', 0),
                source=str(s.root.relative_to(WS)),
                source_episode=j,
                source_from=e['dataset_from_index'],
                source_to=e['dataset_to_index'],
                output_from=pos,
                output_to=pos + e['length'],
                blue=f['blue'],
                pink=f['pink'],
                light=f['light'],
                task=f['task'],
            )
        )
        pos += e['length']
    validate_mapping(rows)
    require(formal or pos == 45400, 'test length')
    return v, pairs, rows


def output_video(root, cam, idx):
    return root / 'videos' / cam / 'chunk-000' / f'file-{idx:03d}.mp4'


def remux(path, clips):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        out = stack.enter_context(av.open(str(path), 'w', format='mp4'))
        streams = {}
        count = 0
        for src, first, n in clips:
            if src not in streams:
                inp = stack.enter_context(av.open(str(src)))
                vin = inp.streams.video[0]
                if not streams:
                    vout = out.add_stream_from_template(vin, opaque=True)
                    vout.time_base = vin.time_base
                require(vin.average_rate == 60 and vin.codec_context.name in ('av1', 'libdav1d'), 'AV1/60')
                streams[src] = inp.demux(vin)
            written = 0
            for packet in streams[src]:
                if packet.pts is None:
                    continue
                frame = packet.pts * packet.time_base * 60
                if frame < first:
                    continue
                require(
                    frame == first + written and packet.pts == packet.dts and (written or packet.is_keyframe),
                    'unsafe video cut',
                )
                tick = count / (60 * packet.time_base)
                require(int(tick) == tick, 'time base')
                packet.pts = packet.dts = int(tick)
                packet.stream = vout
                out.mux(packet)
                count += 1
                written += 1
                if written == n:
                    break
            require(written == n, 'short clip')


def build(out, v, pairs, rows):
    from lerobot.datasets.compute_stats import compute_episode_stats, aggregate_stats

    out.mkdir(parents=True)
    for folder in ('meta/episodes/chunk-000', 'data/chunk-000'):
        (out / folder).mkdir(parents=True)
    parts = []
    meta = []
    stats = []
    for i, (s, j) in enumerate(pairs):
        e = s.meta[j].copy()
        n = e['length']
        pos = rows[i]['output_from']
        t = s.data.slice(e['dataset_from_index'], n)
        task = v.names[e['tasks'][0]]
        for key, values in [
            ('episode_index', np.full(n, i)),
            ('task_index', np.full(n, task)),
            ('index', np.arange(pos, pos + n)),
        ]:
            field = t.schema.field(key)
            t = t.set_column(t.schema.get_field_index(key), field, pa.array(values, type=field.type))
        parts.append(t)
        e.update(episode_index=i, dataset_from_index=pos, dataset_to_index=pos + n)
        e['data/chunk_index'] = e['data/file_index'] = 0
        arrays = {k: np.asarray(t[k].to_pylist(), dtype=v.info['features'][k]['dtype']) for k in t.column_names}
        st = compute_episode_stats(arrays, v.info['features'])
        for cam in CAMS:
            k = 'videos/' + cam + '/'
            start = pos - rows[i // 10 * 10]['output_from']
            e[k + 'chunk_index'] = 0
            e[k + 'file_index'] = i // 10
            e[k + 'from_timestamp'] = start / 60
            e[k + 'to_timestamp'] = (start + n) / 60
            # Retain recorder image measurements, which precede lossy AV1 encoding.
            prefix = 'stats/' + cam + '/'
            st[cam] = {a[len(prefix) :]: np.asarray(b) for a, b in e.items() if a.startswith(prefix)}
        for key, fields in st.items():
            for field, value in fields.items():
                e[f'stats/{key}/{field}'] = value.tolist()
        stats.append(st)
        meta.append(e)
    total = rows[-1]['output_to']
    dump(out / 'meta/info.json', dict(v.info, total_frames=total))
    dump(
        out / 'meta/stats.json',
        {k: {f: x.tolist() for f, x in val.items()} for k, val in aggregate_stats(stats).items()},
    )
    pq.write_table(v.tasks, out / 'meta/tasks.parquet')
    pq.write_table(pa.concat_tables(parts), out / 'data/chunk-000/file-000.parquet')
    pq.write_table(
        pa.Table.from_pylist(meta, schema=v.episodes.schema), out / 'meta/episodes/chunk-000/file-000.parquet'
    )
    for cam in CAMS:
        for idx in range(5):
            remux(output_video(out, cam, idx), [s.clip(j, cam) for s, j in pairs[idx * 10 : idx * 10 + 10]])
    print('BUILT', out, total, flush=True)


def write_plan(dest, rows):
    with (dest / 'sources.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equal_pixels(a, b, label):
    require(np.array_equal(a, b), 'pixel mismatch ' + label)


def camera_check(out, pairs, cam):
    count = 0
    with ExitStack() as stack:
        decoders = {}

        def frame(path, idx):
            if path not in decoders:
                container = stack.enter_context(av.open(str(path)))
                video = container.streams.video[0]
                video.thread_count = 3
                video.thread_type = 'AUTO'
                require((video.width, video.height, video.average_rate) == (640, 480, 60), 'video shape')
                decoders[path] = enumerate(container.decode(video))
            for k, f in decoders[path]:
                if k < idx:
                    continue
                require(
                    k == idx and f.pts * f.time_base * 60 == idx and f.format.name == 'yuv420p',
                    f'{path} frame {idx}',
                )
                return f.to_ndarray()
            raise ValueError(f'short file {path}')

        for i, (s, j) in enumerate(pairs):
            src, first, n = s.clip(j, cam)
            dst, offset, m = out.clip(i, cam)
            require(n == m and dst == output_video(out.root, cam, i // 10), 'span')
            for step in range(n):
                equal_pixels(frame(src, first + step), frame(dst, offset + step), f'{cam} ep {i} frame {step}')
            count += n
            if i % 10 == 9:
                require(next(decoders[dst], None) is None, 'extra frames')
                print('PIXELS PASS', cam, i + 1, count, flush=True)
    return count


def audit(out, v, pairs, rows):
    from concurrent.futures import ThreadPoolExecutor

    records = [s.records[j] for s, j in pairs]
    obj = Source(out, records)
    result = inspect_data(out, records)
    require(
        obj.info == dict(v.info, total_frames=rows[-1]['output_to']) and obj.tasks.equals(v.tasks), 'info/tasks'
    )
    for i, (s, j) in enumerate(pairs):
        row = rows[i]
        a = s.data.slice(row['source_from'], row['source_to'] - row['source_from'])
        b = obj.data.slice(row['output_from'], len(a))
        require(
            a.drop(['index', 'episode_index', 'task_index']).equals(
                b.drop(['index', 'episode_index', 'task_index'])
            ),
            f'columns {i}',
        )
        require(
            obj.meta[i]['tasks'] == s.meta[j]['tasks'] and result['episodes'][i]['task'] == row['task'], 'task'
        )
        require(
            obj.meta[i]['dataset_from_index'] == row['output_from']
            and obj.meta[i]['dataset_to_index'] == row['output_to'],
            'span',
        )
    with ThreadPoolExecutor(2) as pool:
        counts = list(pool.map(lambda c: camera_check(obj, pairs, c), CAMS))
    require(counts == [len(obj.data)] * 2, 'pixel counts')
    return dict(
        frames=len(obj.data),
        episodes=50,
        pixel_matches=dict(zip(CAMS, counts)),
        stats_errors=result['stats_errors'],
    )


def access(out, rows):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig

    torch.set_num_threads(2)
    ds = LeRobotDataset(
        'local/' + out.name,
        root=out,
        video_backend='torchcodec',
        delta_timestamps={'action': [i / 60 for i in range(100)]},
    )
    features = dataset_to_policy_features(ds.features)
    require(set(features) == {'action', 'observation.state', *CAMS}, 'policy inputs')
    cfg = ACTConfig(
        device='cpu',
        input_features={k: v for k, v in features.items() if k != 'action'},
        output_features={'action': features['action']},
    )
    pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
    indices = []
    for r in rows:
        a, b = r['output_from'], r['output_to']
        indices.extend((r, k) for k in (a, (a + b) // 2, b - 1))
    np.random.default_rng(505).shuffle(indices)
    for r, k in indices:
        sample = ds[k]
        require(
            sample['episode_index'].item() == r['episode_index']
            and sample['task'] == r['task']
            and sample['frame_index'].item() == k - r['output_from'],
            'random access',
        )
        mask = sample['action_is_pad']
        require(torch.equal(mask, torch.arange(100) >= r['output_to'] - k), 'episode padding')
        raw = sample['action'].clone()
        batch = pre(torch.utils.data.default_collate([sample]))
        require(all(torch.isfinite(batch[key]).all() for key in features), 'nonfinite')
        require(
            batch['action'].shape == (1, 100, 8)
            and batch['observation.state'].shape == (1, 9)
            and all(batch[c].shape == (1, 3, 480, 640) and sample[c].max() > sample[c].min() for c in CAMS),
            'preprocess',
        )
        torch.testing.assert_close(post(batch['action']).reshape(100, 8), raw, atol=1e-5, rtol=1e-5)
    print('ACT ACCESS PASS', len(indices), flush=True)
    return len(indices)


def negatives(rows, out):
    import copy

    rejected = []

    def reject(name, fn, *args):
        try:
            fn(*args)
        except ValueError:
            rejected.append(name)
            return
        raise RuntimeError('accepted ' + name)

    reject('missing', validate_mapping, rows[:-1])
    reject('order', validate_mapping, [rows[1], rows[0], *rows[2:]])
    bad = copy.deepcopy(rows)
    bad[2]['source_episode'] = bad[1]['source_episode']
    reject('duplicate', validate_mapping, bad)
    with av.open(str(output_video(out, CAMS[0], 0))) as con:
        frames = con.decode(video=0)
        a = next(frames).to_ndarray()
        b = next(f.to_ndarray() for f in frames if not np.array_equal(f.to_ndarray(), a))
        reject('shifted image', equal_pixels, a, b, 'shift')
    return rejected


def execute(dest, formal):
    import subprocess
    import hashlib
    import record_formal

    require(record_formal.PICKS == PICKS == GROUPS['probe'] + GROUPS['rest'], 'recorder picks')

    def integrity():
        files = [C2 / 'v5.sha256', C2.parent / 'c1/E69.sha256']
        if not formal:
            files.append(C2.parent / 'c1/datasets.sha256')
        subprocess.run(['sha256sum', '-c', '--quiet', *files], cwd=WS, check=True)

    integrity()
    require(not dest.exists() and not dest.is_symlink(), 'use fresh directory')
    final = DS / FORMAL
    if formal:
        require(dest == C3 / 'merge' and not final.exists() and not final.is_symlink(), 'formal output exists')
    dest.mkdir(parents=True)
    v, pairs, rows = plan(formal)
    write_plan(dest, rows)
    out = dest / (FORMAL if formal else 'c2_offline_only')
    print('PLAN PASS', dest, flush=True)
    build(out, v, pairs, rows)
    result = audit(out, v, pairs, rows)
    result['negative_tests'] = negatives(rows, out)
    result['act_samples'] = access(out, rows)
    result['mode'] = 'formal' if formal else 'offline'
    result['source_frames'] = {
        k: sum(r['output_to'] - r['output_from'] for r in rows if r['source'] == k)
        for k in sorted({r['source'] for r in rows})
    }
    integrity()
    if formal:
        require(not final.exists() and not final.is_symlink(), 'target appeared')
        out.rename(final)
        out = final
    with (dest / 'dataset.sha256').open('x') as f:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                with path.open('rb') as fd:
                    print(
                        hashlib.file_digest(fd, 'sha256').hexdigest(),
                        str(path.relative_to(WS)),
                        sep='  ',
                        file=f,
                    )
    result['status'] = 'PASS'
    dump(dest / 'PASS.json', result)
    print('PASS', result, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['offline', 'formal'])
    ap.add_argument('--run', default='c2')
    args = ap.parse_args()
    if not args.run.isalnum():
        ap.error('use a new alphanumeric run id')
    execute(C3 / 'merge' if args.mode == 'formal' else WS / 'p5c/scratch' / args.run, args.mode == 'formal')
