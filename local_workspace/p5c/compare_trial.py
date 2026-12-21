"""Compare post-step recovery measurements to E69 without using any trial frames for C3."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge import C3, TRIAL, GROUPS, PICKS, WS, check_motion, require  # noqa: E402


def read_records(folder):
    with (folder / 'diag.jsonl').open() as f:
        head = json.loads(next(f))
        records = list(map(json.loads, f))
    return head, records


def main():
    if sys.argv[1:] == ['--self-test']:
        rows = [r for group in GROUPS for r in read_records(TRIAL / group)[1]]
    elif sys.argv[1:] == ['--formal']:
        header, rows = read_records(C3)
        require(header['mode'] == 'formal', 'wrong recording')
    else:
        raise SystemExit('Choose --self-test or --formal')
    require(tuple(r['attempt'] for r in rows) == PICKS, 'formal start order')
    with (WS / 'diagnostics/cup_v5_eval.jsonl').open() as f:
        next(f)
        base = list(map(json.loads, f))
    old = {
        r['start']: r for g in GROUPS for r in json.loads((TRIAL / g / 'PASS.json').read_text())['measurements']
    }
    results = []
    for r in rows:
        i = r['attempt']
        current = check_motion(r, base[i - 1])
        diff = {
            k: current[k] - old[i][k]
            for k in (
                'steps',
                'peak_mm',
                'lateral_peak_step_mm',
                'before_place_mm',
                'before_release_mm',
                'grip_drift_mm',
            )
        }
        if sys.argv[1] == '--self-test':
            require(not any(diff.values()), 'self comparison')
        results.append(dict(measured=current, delta_vs_E69=diff))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
