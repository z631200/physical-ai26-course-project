"""P2-3 (handoff §3.2 step 3): pick the 50 formal V7.8-C2 ACT demonstrations from the pre-registered batches.

usage (workspace root): python3 -I offline-checks/p2_collect_select.py [--count]
Batches, in this order (pre-registered by the user, 2026-12-19):
  b505  main batch,      seed 505, 50 attempts   -> datasets/local/cup_v78_c2_act_b505
  b707  supplement A,    seed 707, 20 attempts   (only if b505 gives < 50)
  b808  supplement B,    seed 808, 10 attempts   (only if still < 50)
A demonstration qualifies when the recorder saved it (--export-mode act decision). Walking batches and attempts in
order, an attempt whose start (blue and pink root XY rounded to 1 mm) equals an already selected start is a
duplicate and is skipped; the first 50 remaining are selected. Episode index within a batch dataset = order of the
saved attempts in that batch. Nothing is read from the LeRobot data here; p2_collect_merge.py checks it.

--count prints only the number of qualifying unique demonstrations so far (used by run-p2-collect.sh).
Otherwise writes experiment_records/p2_collect_selection.json.
"""
import json
import os
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BATCHES = [('b505', 505, 50, 'main'), ('b707', 707, 20, 'supplement A'), ('b808', 808, 10, 'supplement B')]
TARGET = 50
NAME = 'cup_v78_c2_act'


def start_key(rec):
    p = rec['phases'][0]
    return tuple(round(v * 1000) for v in (p['blue'][0], p['blue'][1], p['pink'][0], p['pink'][1]))


def load(batch):
    path = os.path.join(WS, 'diagnostics', f'{NAME}_{batch}.jsonl')
    if not os.path.exists(path):
        return None, []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[0], [r for r in rows if r.get('type') == 'attempt']


def select():
    chosen, seen, batches = [], set(), []
    for batch, seed, n, role in BATCHES:
        head, att = load(batch)
        if head is None:
            batches.append(dict(batch=batch, seed=seed, planned=n, role=role, ran=False))
            continue
        ep = 0
        info = dict(batch=batch, seed=seed, planned=n, role=role, ran=True, attempts=len(att),
                    official_success=sum(r.get('label') == 'success' for r in att),
                    saved=sum(bool(r.get('saved_this')) for r in att), duplicates=[], selected=[], surplus=[])
        if head.get('seed') != seed or head.get('export_mode') != 'act':
            raise SystemExit(f'{batch}: header seed {head.get("seed")} / export_mode {head.get("export_mode")}')
        for r in att:
            if not r.get('saved_this'):
                continue
            key = start_key(r)
            item = dict(batch=batch, attempt=r['attempt'], batch_episode=ep, steps=r['steps'], start=key)
            ep += 1
            if key in seen:
                info['duplicates'].append(item)
            elif len(chosen) < TARGET:
                seen.add(key)
                chosen.append(item)
                info['selected'].append(r['attempt'])
            else:
                info['surplus'].append(r['attempt'])
        batches.append(info)
    return chosen, batches


def main():
    chosen, batches = select()
    if '--count' in sys.argv:
        print(len(chosen))
        return
    for i, c in enumerate(chosen):
        c['final_episode'] = i
    out = os.path.join(WS, 'experiment_records', 'p2_collect_selection.json')
    with open(out, 'w') as f:
        json.dump(dict(target=TARGET, selected=len(chosen), complete=len(chosen) == TARGET, batches=batches,
                       episodes=chosen), f, indent=1)
    for b in batches:
        print({k: (v if not isinstance(v, list) else len(v)) for k, v in b.items()})
    print(f'selected {len(chosen)}/{TARGET} -> {out}')


if __name__ == '__main__':
    main()
