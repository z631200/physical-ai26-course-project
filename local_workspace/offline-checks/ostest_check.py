"""Check overshoot test recordings: start positions vs a reference run, timing, overshoot reached, wrist frames."""
import sys, json, numpy as np
sys.path.insert(0, '/home/cheng/桌面/phyai_team/offline-checks')
from fk import hand_world
from PIL import Image, ImageDraw, ImageFont
from lerobot.datasets.lerobot_dataset import LeRobotDataset
name, root, diag, ref = sys.argv[1:5]
ds = LeRobotDataset(f'local/{name}', root=root)
hf = ds.hf_dataset.with_format('numpy'); S = np.stack(hf['observation.state'])
R = [x for x in (json.loads(l) for l in open(diag)) if x.get('type') == 'attempt']
REF = [x for x in (json.loads(l) for l in open(ref)) if x.get('type') == 'attempt']
try: font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20)
except Exception: font = ImageFont.load_default()
img = lambda t: Image.fromarray((t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((320, 240))
for i, r in enumerate(R):
    q = REF[i]
    same = np.allclose(r['start']['blue'], q['start']['blue'], atol=1e-4) and np.allclose(r['start']['pink'], q['start']['pink'], atol=1e-4)
    fr = ds.meta.episodes[i]['dataset_from_index']; n = ds.meta.episodes[i]['length']
    st = {p['phase']: p['step'] - 5 for p in r['phases']}
    turn = st[5] + r['overshoot_turn_step']
    hx = lambda k: hand_world(S[fr + k])[0]
    align_x = hx(st[6])
    xs = [hx(k) for k in range(st[5], st[6])]
    print(f"ep{i}: start same as ref {same} | steps {r['steps']} (ref {q['steps']}) | label {r['label']} flags {r['flags']} | "
          f"end offset mm {[round(1000*v,1) for v in r['end']['offset']]} | pink moved {1000*r['pink_moved']:.1f} mm")
    print(f"     phase steps {r['phase_steps']} (ref {q['phase_steps']})")
    print(f"     overshoot set {1000*r['overshoot_dx']:.1f} mm | hand x at turn - at align start {1000*(hx(turn)-align_x):+.1f} mm | "
          f"max hand x in carry - align start {1000*(max(xs)-align_x):+.1f} mm | return took {st[6]-turn} frames")
    marks = [('越過點', turn), ('回正中', (turn + st[6]) // 2), ('對位開始', st[6])]
    W = Image.new('RGB', (2 * 320 + 130, len(marks) * 240), 'white'); d = ImageDraw.Draw(W)
    for j, (nm, k) in enumerate(marks):
        it = ds[fr + k]
        W.paste(img(it['observation.images.front']), (130, j * 240)); W.paste(img(it['observation.images.wrist']), (450, j * 240))
        d.text((6, j * 240 + 90), f'{nm}\nframe {k}', fill='black', font=font)
    out = f'/home/cheng/桌面/phyai_team/diagnostics/{name}-ep{i}-overshoot.png'; W.save(out); print('    ', out)
