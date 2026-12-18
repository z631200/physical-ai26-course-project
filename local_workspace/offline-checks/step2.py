import sys,json,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('local/cup_v3_eval',root='datasets/local/cup_v3_eval')
R=[json.loads(l) for l in open('/home/cheng/桌面/phyai_team/diagnostics/cup_v3_eval.jsonl')][1:]
try: font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
except Exception: font=ImageFont.load_default()
def img(t): return Image.fromarray((t.permute(1,2,0).numpy()*255).astype(np.uint8)).resize((320,240))
for ep in (0,15,27):
    r=R[ep]; fr=ds.meta.episodes[ep]['dataset_from_index']
    st={p['phase']:p['step']-5 for p in r['phases']}
    marks=[('提起開始',st[4]),('搬運開始',st[5]),('搬運中段',(st[5]+st[6])//2),('對位開始',st[6]),('落杯開始',st[7]),('鬆開前',st[8]-1)]
    W=Image.new('RGB',(2*320+150,len(marks)*240),'white'); d=ImageDraw.Draw(W)
    for i,(nm,k) in enumerate(marks):
        it=ds[fr+k]
        W.paste(img(it['observation.images.front']),(150,i*240)); W.paste(img(it['observation.images.wrist']),(470,i*240))
        d.text((6,i*240+90),f'{nm}\nframe {k}',fill='black',font=font)
    d.text((160,4),'front',fill='yellow',font=font); d.text((480,4),'wrist',fill='yellow',font=font)
    out=f'/home/cheng/桌面/phyai_team/diagnostics/offline-carry-ep{ep}.png'; W.save(out); print(out)
