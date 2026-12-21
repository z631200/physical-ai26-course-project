"""Audit P5-T, preserving the boundary between development and confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5_check import WS, REPO, p3c, p15, training, pair_id, paired
from p5w_analysis import approach, summarise, verify_images

OUT = WS/'experiment_records/p5/continuation'
ROOT = REPO/'outputs/p5'
STEPS = dict(v5='056170', t10='112340', t15='168510', t20='224680')
STORE = 'cup_v5_eval'


def scenes(episodes):
    return [json.dumps([e['factors'],e['instruction']],sort_keys=True) for e in episodes]


def checked_run(stage, name, counts):
    folder = ROOT/stage/name
    cfg = dict(dir=str(folder),official='official.jsonl',suffix=f'/p5/{stage}/{name}/pretrained_model')
    _, eps, diag, checks = p3c.validate(name,cfg)
    assert not checks['attach_failed'] and checks['diag_episode_lines']==p3c.N
    assert checks['config']==dict(n_action_steps=100,chunk_size=100,temporal_ensemble_coeff=None)
    assert set(checks['changed_in_working_copy']) <= {'config.json'}
    source = folder/'source_sha256.txt'
    assert source.read_bytes()==(folder/'sha256_before.txt').read_bytes()
    assert source.read_bytes()==(ROOT/'t-dev'/name/'source_sha256.txt').read_bytes()
    orig = REPO/'outputs/train/cup_v5_eval' if name=='v5' else WS/'glows-results/p5t/physical-ai26-course-project/outputs/train/cup_p5t_r1'
    for manifest, cwd in [(source,orig/'checkpoints'/STEPS[name]/'pretrained_model'),
                          (folder/'evaluator_sha256.txt',WS),(folder/'sha256_after.txt',folder/'pretrained_model')]:
        subprocess.run(['sha256sum','-c','--quiet',manifest],cwd=cwd,check=True)
    comp, = json.loads((folder/'compare/compare.json').read_text())['comparisons']
    assert comp['store']=='stores/'+STORE and comp['seed']==p3c.SEED and comp['runs']==p3c.N
    assert not comp['errors'] and not comp['aborted'] and comp['spec']=='object_pose'
    assert comp['successes']==sum(e['status']=='succeeded' for e in eps)
    filename = comp['rollout']+'.jsonl'
    assert (folder/filename).read_bytes()==(folder/'official.jsonl').read_bytes()==(REPO/'outputs/rollout'/filename).read_bytes()
    rows=[]
    for track, attempt in zip(p3c.tracks(name,eps,diag,filename),diag,strict=True):
        row = p3c.analyse(track)
        assert row['status']=='succeeded' or row['steps']==1200
        key = pair_id(track['factors']['object_position'])
        row.update(approach(attempt),in_distribution=comp['axes'][0]['run_covered'][str(row['ep'])],
                   train_pair_own=counts[key] if key else None,pair_seen_own=bool(counts[key]) if key else None)
        rows.append(row)
    stats = summarise(rows)
    stats.update(frames=verify_images(folder/'shots',rows),official=comp['rollout'],step=STEPS[name])
    print(name,stats['overall'],stats['events'],stats['classes'])
    return rows,stats,scenes(eps)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['t-dev','t-formal'])
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('enable assertions')
    selection=json.loads((OUT/'selection.json').read_text())
    scores=selection['successes']
    for model in STEPS:
        log=ROOT/'t-dev'/model/'official.jsonl'
        assert hashlib.sha256(log.read_bytes()).hexdigest()==selection['official_sha256'][model]
        assert sum(e.get('status')=='succeeded' for e in p15.jl(log))==scores[model]
    selected=max(('t10','t15','t20'),key=scores.get)
    assert selected==selection['selected']=='t10'
    dev=args.stage=='t-dev'
    p3c.SEED,p3c.N=(20261225,20) if dev else (20261226,50)
    assert p3c.SEED==selection['dev_seed' if dev else 'formal_seed']
    names=list(STEPS) if dev else ['v5',selected]
    result=dict(stage=args.stage,seed=p3c.SEED,selected=selected,models={},comparisons={})
    counts=training(STORE)
    rows=[]
    ref=None
    for name in names:
        group,stats,conditions=checked_run(args.stage,name,counts)
        if ref is None:
            ref=conditions
        assert ref==conditions and len(set(conditions))==p3c.N
        rows.extend(group)
        result['models'][name]=stats
    if not dev:
        dev_scenes=scenes([e for e in p15.jl(ROOT/'t-dev/v5/official.jsonl') if e['type']=='episode'])
        assert set(ref).isdisjoint(dev_scenes)
        result['development_overlap']=0
    for name in names[1:]:
        cells=paired(rows,name,'v5',range(p3c.N))
        assert cells['matched']==p3c.N
        both=[i for i in range(p3c.N) if all(next(r['lift'] for r in rows if r['ep']==i and r['model']==m) for m in ('v5',name))]
        result['comparisons'][name]=dict(success=cells,
            lift=paired([dict(r,status='succeeded' if r['lift'] else 'failed') for r in rows],name,'v5',range(p3c.N)),
            both_lifted_success=paired(rows,name,'v5',both))
        print(name,cells)
    dest=OUT/args.stage
    with tempfile.TemporaryDirectory() as tmp:
        csv=Path(tmp)/'episodes.csv'
        p15.write_rows(str(csv),rows)
        files={'episodes.csv':csv.read_bytes(),'summary.json':(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()}
        if not args.verify:
            dest.mkdir(exist_ok=False)
        for fn,data in files.items():
            if args.verify:
                assert (dest/fn).read_bytes()==data
            else:
                (dest/fn).write_bytes(data)
    print('PASS',args.stage,len(rows),'rows',p3c.N,'matched scenarios')

if __name__=='__main__':
    main()
