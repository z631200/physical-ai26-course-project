"""Rebuild the catalogue through E65, keeping the A6 build_records.py snapshot intact."""
import csv
import re
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_records as records

def main():
    summary = json.loads((records.HERE/'p5/analysis_w/summary.json').read_text())
    for name, label in [('v5','v5_eval'),('hybrid','p5a_hybrid_r1'),('weighted','p5w_r1')]:
        run = summary['models'][name]['official']
        directory = records.REPO/'outputs/p5/w'/name
        assert (records.REPO/f'outputs/rollout/{run}.jsonl').read_bytes()==(directory/'official.jsonl').read_bytes()
        diag = '../'+str((directory/'diag.jsonl').relative_to(records.WS))
        log = str((directory/'rollout.log').relative_to(records.WS))
        records.ROLLOUTS[run] = (label+'@056170 P5-W',100,diag,log,
            f"P5-W matched evaluation (E65), seed {summary['seed']}, outputs/p5/w/{name}")
    records.training()
    table = records.HERE/'training_runs.csv'
    with table.open() as fp:
        header, *rows = csv.reader(fp)
    for name, sub in [('cup_p5a_hybrid_r1','p5a'),('cup_p5w_r1','p5w')]:
        folder = records.WS/'glows-results'/sub
        checkpoints = folder/'physical-ai26-course-project/outputs/train'/name/'checkpoints'
        cfg = json.loads((checkpoints/'last/pretrained_model/train_config.json').read_text())
        policy = cfg['policy']
        log = folder/f'{name}-train.log'
        pts = re.findall(r'step:(\S+) smpl:\S+ ep:\S+ epch:([0-9.]+) .*?loss:([0-9.]+)', log.read_text())
        assert len(pts)==112
        with (records.HERE/'loss'/f'{name}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step_as_logged','epoch','loss'])
            for step,epoch,loss in pts:
                writer.writerow([float(step.rstrip('K'))*(1000 if step.endswith('K') else 1),epoch,loss])
        rows.append([name,cfg['dataset']['repo_id'],policy['type'],cfg['seed'],cfg['batch_size'],cfg['steps'],
                     policy['chunk_size'],policy['n_action_steps'],policy['optimizer_lr'],policy['kl_weight'],
                     policy['use_vae'],cfg['dataset']['image_transforms']['enable'],'+'.join(policy['input_features']),
                     pts[0][2],pts[-1][1],pts[-1][2],' '.join(sorted(x.name for x in checkpoints.glob('[0-9]*'))),
                     str(log.relative_to(records.WS))])
    records.write_csv(table.name,header,rows)
    records.rollouts()
    table = records.HERE/'rollouts.csv'
    with table.open() as fp:
        header, *rows = csv.reader(fp)
    for row in rows:
        row[9] = row[9].removeprefix('diagnostics/../')
    records.write_csv(table.name,header,rows)

if __name__=='__main__':
    main()
