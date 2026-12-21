"""Development data integrity only, no model selection."""
import sys
import subprocess
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
import p3c_check as check

check.SEED,check.N=int(sys.argv[1]),20
root=Path(check.REPO)/'outputs'
ref=None
for name in ('v5','t10','t15','t20'):
    d=root/'p5/t-dev'/name
    cfg=dict(dir=str(d),official='official.jsonl',suffix=f'/p5/t-dev/{name}/pretrained_model')
    _,episodes,diag,checks=check.validate(name,cfg)
    assert not checks['attach_failed'] and checks['diag_episode_lines']==20
    assert checks['config']==dict(n_action_steps=100,chunk_size=100,temporal_ensemble_coeff=None)
    assert set(checks['changed_in_working_copy']) <= {'config.json'}
    assert (d/'source_sha256.txt').read_bytes()==(d/'sha256_before.txt').read_bytes()
    subprocess.run(['sha256sum','-c','--quiet','evaluator_sha256.txt'],cwd=d,check=True)
    official,=d.glob('20*.jsonl')
    assert official.read_bytes()==(d/'official.jsonl').read_bytes()==(root/'rollout'/official.name).read_bytes()
    scenes=[(e['factors'],e['instruction']) for e in episodes]
    if ref is None:
        ref=scenes
    assert scenes==ref
    check.tracks(name,episodes,diag,cfg['official'])
    shots={d/'shots'/f"ep{a['attempt']:02d}_{i:04d}.jpg" for a in diag for i in range(1,a['steps'],100)}
    assert shots==set((d/'shots').glob('*.jpg'))
    for path in shots:
        with Image.open(path) as im:
            assert im.size==(1280,480)
            im.load()
    print(name,'PASS',len(episodes),'episodes',len(shots),'frames',official.name)
