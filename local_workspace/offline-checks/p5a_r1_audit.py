"""Read-only comparison of the two seed-505 pilot runs with V5. Print JSON to stdout."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5a_check import baseline, read_batch, metrics, require, reference
from p5a_dataset import inspect_data


def table(root):
    columns = ['episode_index', 'index', 'action', 'observation.state']
    data = pq.read_table(root/'data', columns=columns).sort_by([('index', 'ascending')])
    return {k: np.asarray(data[k].to_pylist()) for k in columns}


def prefix(table, episode, n, field):
    return table[field][table['episode_index'] == episode][:n-5]


def main():
    _, old = read_batch('p5a_trial', 10, 'p5a')
    h, new = read_batch('p5a_trial_r1', 10, 'p5a')
    require(h['p5a'] == reference(True), 'wrong revision')
    v5, ds = baseline()
    root = Path(h['dataset'])
    audit = inspect_data(root, [r for r in new if r['saved_this']], videos=True)
    base_table, trial_table = table(Path(ds['root'])), table(root)
    rows = []
    for v, before, r in zip(v5, old, new):
        idx = r['attempt'] - 1
        n = sum(v['phase_steps'][:4])
        changes = r['tail_releases']
        stop = n + changes[0]['carry_step'] - 1 if changes else r['steps']
        match = all(before[k][:stop] == r[k][:stop] for k in ('ik_log', 'sm_log', 'sm_post_log'))
        if not changes:
            match &= r['steps'] == before['steps']
        checks = {}
        if r['saved_this']:
            for k in ('action', 'observation.state'):
                a = prefix(trial_table, r['saved_total']-1, n, k)
                b = prefix(base_table, idx, n, k)
                checks[k] = np.array_equal(a, b)
        flags = lambda rec: [x[0] for x in rec['along_log'] if 'infeasible' in x[6]]
        rows.append(dict(attempt=idx+1, v5=metrics(v), original=metrics(before), revised=metrics(r),
                         prefix_steps=n, prefix_equal=checks, unchanged_steps=stop, unchanged_match=match,
                         releases=changes, held=r['along']['held_frozen'], reached=r['reach_steps'][4],
                         settle=r['moves']['carry']['settle'], cmd_violated=r['cmd_check']['cmd_violated'],
                         step_over=r['along']['n_step_over'], prior_infeasible=flags(before), infeasible=flags(r),
                         max_hand_mm=r['moves']['carry']['overshoot']['max_hand_mm']))
    summary = {}
    for key in ('carry_peak_mm','before_place_mm','after_place_mm','steps','lift_step'):
        summary[key] = {name: statistics.median(x[name][key] for x in rows)
                        for name in ('v5','original','revised') if all(x[name][key] is not None for x in rows)}
    json.dump(dict(root=str(root), frames=audit['frames'], medians=summary, episodes=rows,
                   video_samples=audit['video_samples']), sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == '__main__':
    main()
