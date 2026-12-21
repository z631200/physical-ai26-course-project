"""Pick a few P6 rollout frames (rule fixed in advance) and label them with model, episode, step and result.

  python offline-checks/p6_shots.py          # V5 + T15  -> experiment_records/p6/eval/figures/
  python offline-checks/p6_shots.py three    # + V5-150  -> experiment_records/p6/eval-v150/figures/

Rule (P6_EVAL_PLAN): first the lowest-numbered scene where the main pair disagrees (V5 vs T15; in "three" the
primary V5-150 vs V5, shown for all three models), then for each model the lowest-numbered success and
failure. For each pick: the saved frame nearest the gripper close step (step 601 if it never closed) and the
last saved frame. Reads episodes.csv and outputs/p6/eval/<model>/shots.
"""
import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw

WS = Path(__file__).resolve().parents[1]
RUNS = WS/'physical-ai26-course-project/outputs/p6/eval'
THREE = sys.argv[1:] == ['three']
assert THREE or not sys.argv[1:], 'usage: p6_shots.py [three]'
OUT = WS/'experiment_records/p6'/('eval-v150' if THREE else 'eval')
NAMES = dict(v5='V5 056170', t15='T15 168510', v150='V5-150 168510') if THREE else dict(v5='V5 056170', t15='T15 168510')
MAIN = ('v150', 'v5') if THREE else ('v5', 't15')

rows = list(csv.DictReader(open(OUT/'episodes.csv')))
by = {(r['model'], int(r['ep'])): r for r in rows}
ok = {k: r['status'] == 'succeeded' for k, r in by.items()}
picks = []
differ = sorted(e for e in range(50) if ok[(MAIN[0], e)] != ok[(MAIN[1], e)])
if differ:
    picks += [(m, differ[0]) for m in NAMES]
for m in NAMES:
    for want in (True, False):
        eps = [e for e in range(50) if ok[(m, e)] == want]
        if eps and (m, eps[0]) not in picks:
            picks.append((m, eps[0]))


def frames(model, ep):
    shots = sorted((RUNS/model/'shots').glob(f'ep{ep:02d}_*.jpg'))
    ticks = [int(p.stem.split('_')[1]) for p in shots]
    close = by[(model, ep)]['close_step']
    target = int(float(close)) if close not in ('', 'None') else 601
    near = min(range(len(ticks)), key=lambda i: abs(ticks[i]-target))
    return [(ticks[i], shots[i]) for i in sorted({near, len(ticks)-1})]


(OUT/'figures').mkdir(exist_ok=True)
rule = (f'first scene where {NAMES[MAIN[0]]} and {NAMES[MAIN[1]]} disagree (all three models shown)' if THREE
        else 'first disagreeing scene')
lines = ['# P6 rollout frames (front | wrist)', '', f'Rule: {rule}, then lowest-numbered success and failure per model.', '']
for model, ep in picks:
    r = by[(model, ep)]
    result = 'success' if ok[(model, ep)] else 'failure (timeout)'
    tiles = []
    for tick, path in frames(model, ep):
        im = Image.open(path).convert('RGB')
        d = ImageDraw.Draw(im)
        text = f'{NAMES[model]} | episode {ep} | step {tick} | official: {result}'
        d.rectangle([0, 0, 8+7*len(text), 22], fill=(0, 0, 0))
        d.text((6, 5), text, fill=(255, 255, 255))
        tiles.append(im)
    sheet = Image.new('RGB', (tiles[0].width, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height
    name = f'{model}_ep{ep:02d}_{"success" if ok[(model, ep)] else "failure"}.png'
    sheet.save(OUT/'figures'/name)
    lines.append(f'- [{name}](figures/{name}): {NAMES[model]}, episode {ep}, {result}, {r["steps"]} steps, '
                 f'frames at steps {", ".join(str(t) for t, _ in frames(model, ep))}')
(OUT/'figures/README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
