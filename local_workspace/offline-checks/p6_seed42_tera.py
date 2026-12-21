"""Cross-team supplement: V5-150 168510 (seed 42, local) vs tera0406's two ACT models (seed 42, Glows.ai).

  physical-ai26-course-project/.venv/bin/python offline-checks/p6_seed42_tera.py [--verify]

Inputs (read only):
  outputs/p6/seed42-tera/v150/            our run (run-p6-eval.sh --stage seed42-tera)
  outputs/p6/seed42-tera/tera0406/*.jsonl official logs extracted byte-exactly from the teammate's diff
                                           (git blob ids must match the diff's index lines)
Writes experiment_records/p6/seed42-tera/{episodes.csv,summary.json}; --verify recomputes and compares bytes.
Scenes are compared on parsed JSON values without rounding: both cup start positions (x, y, z), rect_light
[intensity, colour temperature], instruction; headers on robot_base, fixed_objects, task, evaluator hash, seed,
num_envs, episode length. Only models whose 50 scenes all match get the paired test (both exploratory).
"""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_check import mcnemar
from p15_descent import wilson95

WS = Path(__file__).resolve().parents[1]
REPO = WS/'physical-ai26-course-project'
ROOT = REPO/'outputs/p6/seed42-tera'
OUT = WS/'experiment_records/p6/seed42-tera'
EVAL_SHA = '5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf'
SOURCE = WS/'glows-results/p6/physical-ai26-course-project/outputs/train/cup_v5_p6_150/checkpoints/168510/pretrained_model'
ATTACHMENT = '/home/cheng/.codex/attachments/84fa6c08-beba-4ee9-a85f-3a297be10ee9/貼上的文字.txt'
TEAM = {  # name: (file, checkpoint in header, historical score, git blob prefix from the diff, diff lines)
    'widepos': ('rollout_widepos.jsonl', 'outputs/train/act-cupstack-widepos/checkpoints/last/pretrained_model',
                47, '3489adf', '2893-2943'),
    'widepos_aug': ('rollout_widepos-aug.jsonl',
                    'outputs/train/act-cupstack-widepos-aug/checkpoints/last/pretrained_model', 49, 'd75b6ab',
                    '2575-2625'),
}
LABEL = dict(v150='V5-150 168510', widepos='tera0406 act-cupstack-widepos',
             widepos_aug='tera0406 act-cupstack-widepos-aug')
N, SEED = 50, 42


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    head, eps = rows[0], rows[1:]
    assert head['type'] == 'header' and all(e['type'] == 'episode' for e in eps), path
    assert [e['episode'] for e in eps] == list(range(N)), path
    assert head['eval_sha256'] == EVAL_SHA and head['seed'] == SEED and head['num_envs'] == 1, head
    assert head['episode_length_s'] == 20 and head['task'] == 'Public-CupStacking-Eval-v0', head
    assert {e['status'] for e in eps} <= {'succeeded', 'failed'}, path
    return head, eps


def our_run():
    run = ROOT/'v150'
    head, eps = read(run/'official.jsonl')
    assert head['checkpoint'] == str(run/'pretrained_model'), head['checkpoint']
    claimed = Path((run/'official_path.txt').read_text().strip())
    assert claimed.parent == REPO/'outputs/rollout'
    assert claimed.read_bytes() == (run/'official.jsonl').read_bytes() == (run/claimed.name).read_bytes()
    assert (run/'exit_code').read_text().strip() == '0'
    assert (run/'source_sha256.txt').read_bytes() == (run/'sha256_before.txt').read_bytes()
    subprocess.run(['sha256sum', '-c', '--quiet', run/'source_sha256.txt'], cwd=SOURCE, check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', run/'sha256_after.txt'], cwd=run/'pretrained_model', check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'cup_v5_p6_150-candidate.sha256'], cwd=WS/'glows-results/p6',
                   check=True)
    manifest = {Path(f).name: h for h, f in (line.split(None, 1) for line in
                (WS/'glows-results/p6/cup_v5_p6_150-candidate.sha256').read_text().splitlines())
                if '/168510/pretrained_model/' in f}
    ours = {f: h for h, f in (line.split(None, 1) for line in (run/'source_sha256.txt').read_text().splitlines())}
    assert ours == manifest and len(ours) == 7
    changed = {f for f, h in (line.split()[::-1] for line in (run/'sha256_after.txt').read_text().splitlines())
               if ours[f] != h}
    assert changed <= {'config.json'}, changed
    cfg = json.loads((run/'pretrained_model/config.json').read_text())
    assert cfg['chunk_size'] == cfg['n_action_steps'] == 100 and cfg.get('temporal_ensemble_coeff') is None
    evaluator = dict(line.split()[::-1] for line in (run/'evaluator_sha256.txt').read_text().splitlines())
    assert evaluator[str(REPO/'eval/cup_stacking_eval.py')] == EVAL_SHA
    command = (run/'command.txt').read_text().strip()
    for flag in ('--seed=42', '--num_envs=1', '--eval_rounds=50', '--policy_action_horizon=100',
                 '--episode_length_s=20', '--task=eval/cup_stacking_eval.py'):
        assert flag in command.split(), flag
    info = dict(label=LABEL['v150'], official=str(run/'official.jsonl'), original_name=claimed.name,
                claimed_path=str(claimed), sha256=hashlib.sha256(claimed.read_bytes()).hexdigest(),
                checkpoint=head['checkpoint'], weights_source=str(SOURCE.relative_to(WS)),
                weights_manifest='glows-results/p6/cup_v5_p6_150-candidate.sha256',
                model_sha256=ours['model.safetensors'], command=command, gpu='local RTX 5070 Ti',
                compare=compare_summary(run))
    return head, eps, info


def compare_summary(run):
    comp, = json.loads((run/'compare/compare.json').read_text())['comparisons']
    assert not comp['errors'] and not comp['aborted'] and comp['seed'] == SEED and comp['runs'] == N
    return dict(store=comp['store'], in_coverage=f"{comp['successes_in_distribution']}/{comp['runs_in_distribution']}",
                outside=f"{comp['successes']-comp['successes_in_distribution']}/{comp['runs']-comp['runs_in_distribution']}")


def team_run(name):
    fn, ckpt, history, blob, lines = TEAM[name]
    path = ROOT/'tera0406'/fn
    assert subprocess.run(['git', 'hash-object', path], capture_output=True, text=True,
                          check=True).stdout.startswith(blob), (path, blob)
    head, eps = read(path)
    assert head['checkpoint'] == ckpt, head['checkpoint']
    s = sum(e['status'] == 'succeeded' for e in eps)
    assert s == history, (name, s, history)
    return head, eps, dict(label=LABEL[name], official=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           git_blob_prefix=blob, checkpoint=ckpt, historical_score=f'{history}/{N}',
                           recomputed_score=f'{s}/{N}', extracted_from=f'{ATTACHMENT} lines {lines}',
                           gpu='Glows.ai (per their rollout_*.txt logs)')


FIELDS = {'blue_cup_xyz': lambda e: e['factors']['object_position']['blue_cup'],
          'pink_cup_xyz': lambda e: e['factors']['object_position']['pink_cup'],
          'light_intensity': lambda e: e['factors']['lighting']['rect_light'][0],
          'light_color_temperature': lambda e: e['factors']['lighting']['rect_light'][1],
          'instruction': lambda e: e['instruction']}


def scene_check(ours, theirs, h_ours, h_theirs):
    assert set(ours[0]['factors']) == set(theirs[0]['factors']) == {'object_position', 'lighting'}
    header = {k: dict(match=h_ours[k] == h_theirs[k], ours=h_ours[k], theirs=h_theirs[k])
              for k in ('robot_base', 'fixed_objects', 'task', 'eval_sha256', 'seed', 'num_envs', 'episode_length_s')}
    diffs, match = [], []
    for a, b in zip(ours, theirs, strict=True):
        assert a['episode'] == b['episode']
        bad = [dict(episode=a['episode'], field=k, v150=f(a), teammate=f(b)) for k, f in FIELDS.items() if f(a) != f(b)]
        bad += [dict(episode=a['episode'], field='factors (other)', v150=a['factors'], teammate=b['factors'])
                for _ in [0] if not bad and a['factors'] != b['factors']]
        diffs += bad
        match.append(not bad)
    return dict(matched_episodes=sum(match), of=N, header=header, header_all_match=all(v['match'] for v in header.values()),
                differences=diffs), match


def cells(a, b):
    c = dict(both=0, only_v150=0, only_teammate=0, neither=0)
    for x, y in zip(a, b):
        c[{(1, 1): 'both', (1, 0): 'only_v150', (0, 1): 'only_teammate', (0, 0): 'neither'}[(x, y)]] += 1
    p = mcnemar(c['only_v150'], c['only_teammate'])
    return dict(matched=N, **c, difference_pp=100*(c['only_v150']-c['only_teammate'])/N,
                mcnemar_two_sided_exact=p, mcnemar_bonferroni_2=None if p is None else min(1.0, 2*p),
                multiple_comparison_correction='none on mcnemar_two_sided_exact; Bonferroni x2 shown for reference')


def rate(ok):
    s = sum(ok)
    return dict(successes=s, n=N, rate=s/N, wilson95=wilson95(s, N))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    h0, e0, info0 = our_run()
    ok = {'v150': [int(e['status'] == 'succeeded') for e in e0]}
    result = dict(role='Cross-team supplementary experiment (exploratory). The P6 primary result remains '
                       'V5-150 45/50 at seed 20261230.',
                  seed=SEED, episodes=N, success_rule='official first-success (status field of the official JSONL)',
                  models={'v150': dict(info0, **rate(ok['v150']))}, scene_checks={}, comparisons={})
    match = {}
    for name in TEAM:
        h, e, info = team_run(name)
        ok[name] = [int(x['status'] == 'succeeded') for x in e]
        result['models'][name] = dict(info, **rate(ok[name]))
        check, match[name] = scene_check(e0, e, h0, h)
        result['scene_checks'][name] = check
        if check['matched_episodes'] == N and check['header_all_match']:
            result['comparisons'][f'v150_vs_{name}'] = dict(role='exploratory', **cells(ok['v150'], ok[name]))
        else:
            result['comparisons'][f'v150_vs_{name}'] = 'not tested: scenes or header differ'
    for k, v in result['models'].items():
        print(k, f"{v['successes']}/{N}", [round(100*x, 1) for x in v['wilson95']])
    for k, v in result['scene_checks'].items():
        print(k, 'scenes', v['matched_episodes'], '/', N, 'header', v['header_all_match'], v['differences'][:3])
    for k, v in result['comparisons'].items():
        print(k, v)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['episode', 'v150', 'widepos', 'widepos_aug', 'scene_match_widepos', 'scene_match_widepos_aug',
                'v150_vs_widepos', 'v150_vs_widepos_aug', 'blue_cup_xyz', 'pink_cup_xyz', 'light_intensity',
                'light_color_temperature', 'instruction'])
    side = {(1, 1): 'both', (1, 0): 'only V5-150', (0, 1): 'only teammate', (0, 0): 'neither'}
    st = lambda x: 'success' if x else 'failure'
    for i, e in enumerate(e0):
        w.writerow([i, st(ok['v150'][i]), st(ok['widepos'][i]), st(ok['widepos_aug'][i]),
                    match['widepos'][i], match['widepos_aug'][i],
                    side[(ok['v150'][i], ok['widepos'][i])], side[(ok['v150'][i], ok['widepos_aug'][i])],
                    *(json.dumps(f(e)) if k.endswith('xyz') else repr(f(e)) if k.startswith('light') else f(e)
                      for k, f in FIELDS.items())])
    files = {'episodes.csv': buf.getvalue().encode(),
             'summary.json': (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()}
    for fn, data in files.items():
        if args.verify:
            assert (OUT/fn).read_bytes() == data, fn
        else:
            assert not (OUT/fn).exists(), f'{OUT/fn} exists; use --verify'
            (OUT/fn).write_bytes(data)
    print('PASS', 'verified' if args.verify else 'written', OUT)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    main()
