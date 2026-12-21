"""Extend the frozen E65 index with P5-T, keeping screening separate from confirmation."""
import csv
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_p5w
from build_p5w import records

def main():
    for stage,event in [('t-dev','E67'),('t-formal','E68')]:
        summary=json.loads((records.HERE/'p5/continuation'/stage/'summary.json').read_text())
        for name,stats in summary['models'].items():
            f=stats['official']
            run=records.REPO/'outputs/p5'/stage/name
            assert (records.REPO/f'outputs/rollout/{f}.jsonl').read_bytes()==(run/'official.jsonl').read_bytes()
            folder=run.relative_to(records.WS)
            records.ROLLOUTS[f]=(f"{name}@{stats['step']} P5-{stage}",100,'../'+str(folder/'diag.jsonl'),
                                str(folder/'rollout.log'),f"{event} P5-{stage}, seed {summary['seed']}")
    name='cup_p5t_r1'
    folder=records.WS/'glows-results/p5t'
    ck=folder/'physical-ai26-course-project/outputs/train'/name/'checkpoints'
    cfg=json.loads((ck/'last/pretrained_model/train_config.json').read_text())
    p=cfg['policy']
    log=folder/f'{name}-train.log'
    pts=re.findall(r'step:(\S+) smpl:\S+ ep:\S+ epch:([0-9.]+) .*?loss:([0-9.]+)',log.read_text())
    assert len(pts)==337 and cfg['steps']==224680 and cfg['resume']
    build_p5w.main()
    with (records.HERE/'loss'/f'{name}.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['step_as_logged','epoch','loss','global_step'])
        for i,(s,epoch,loss) in enumerate(pts):
            writer.writerow([float(s.rstrip('K'))*(1000 if s.endswith('K') else 1),epoch,loss,56500+i*500])
    with (records.HERE/'training_runs.csv').open('a',newline='') as fp:
        csv.writer(fp).writerow([name,cfg['dataset']['repo_id'],p['type'],cfg['seed'],cfg['batch_size'],cfg['steps'],
            p['chunk_size'],p['n_action_steps'],p['optimizer_lr'],p['kl_weight'],p['use_vae'],
            cfg['dataset']['image_transforms']['enable'],'+'.join(p['input_features']),pts[0][2],pts[-1][1],pts[-1][2],
            '112340 168510 224680',str(log.relative_to(records.WS))])

if __name__=='__main__':
    main()
