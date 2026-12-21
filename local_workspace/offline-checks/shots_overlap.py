"""Flag simulator screenshots in which another window covers part of the simulator window (read-only).

usage: python -I offline-checks/shots_overlap.py <template.jpg> <shots dir> [<out.json>]
xwd -id copies the screen area of the window, so a window stacked above it (or shown before the simulator
draws) is captured too. A shot is clean only if five static simulator UI regions (menu bar, left toolbar,
Content panel, Stage panel, IsaacLab panel; 1280x800 layout) match a clean template within a mean absolute
difference of 12 grey levels. Flagged shots are kept but must not be published.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REGIONS = dict(menu=(0, 20, 0, 300), toolbar=(25, 300, 0, 40), content=(570, 770, 0, 270),
               stage=(20, 400, 900, 1280), isaaclab=(400, 520, 900, 1280))
tpl = np.asarray(Image.open(sys.argv[1]).convert('L'), dtype=np.int16)
d = Path(sys.argv[2])
rows = []
for f in sorted(d.glob('*.jpg')):
    im = np.asarray(Image.open(f).convert('L'), dtype=np.int16)
    if im.shape != tpl.shape:
        rows.append((f.name, ['size']))
        continue
    bad = [k for k, (y0, y1, x0, x1) in REGIONS.items()
           if np.abs(im[y0:y1, x0:x1] - tpl[y0:y1, x0:x1]).mean() > 12]
    rows.append((f.name, bad))
flag = [(n, b) for n, b in rows if b]
out = dict(dir=str(d), template=sys.argv[1], shots=len(rows), clean=len(rows) - len(flag), flagged=len(flag),
           rule='mean |diff| > 12 in any static UI region', flagged_files={n: b for n, b in flag})
print(json.dumps({k: v for k, v in out.items() if k != 'flagged_files'}))
print('first/last flagged:', flag[:2], flag[-2:])
if len(sys.argv) > 3:
    p = Path(sys.argv[3])
    if p.exists():
        raise SystemExit(f'refusing to overwrite {p}')
    p.write_text(json.dumps(out, indent=1) + '\n')
