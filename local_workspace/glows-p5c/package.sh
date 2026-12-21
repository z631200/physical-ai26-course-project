#!/usr/bin/env bash
# Package only the verified C3 release. Never start a trainer or contact a VM.
set -eo pipefail
cd "$(dirname "$0")/.."
src=p5c/formal_r1
m="$src/merge"
pkg=glows-p5c
test ! -e "$pkg/p5c.tar"
sha256sum -c --quiet "$src/raw.sha256" "$m/dataset.sha256" experiment_records/p5/c2/{E70,v5}.sha256
grep -q 'RESULT: coverage spec met' "$m/verify.log"
python3 -I - <<'PY'
import csv,json,pathlib
p=pathlib.Path('p5c/formal_r1/merge')
d=json.loads((p/'PASS.json').read_text())
assert d['status']=='PASS' and d['mode']=='formal' and d['episodes']==50
assert d['act_samples']==150 and list(d['pixel_matches'].values())==[d['frames']]*2
rows=list(csv.DictReader((p/'sources.csv').open()))
ds='physical-ai26-course-project/datasets/local/cup_p5c_recovery'
assert len(rows)==50 and d['frames']==json.loads(pathlib.Path(ds+'/meta/info.json').read_text())['total_frames']
assert all(x['source']==('p5c/formal_r1/datasets/local/cup_p5c_ten' if i%5==0 else
           'physical-ai26-course-project/datasets/local/cup_v5_eval') and int(x['episode_index'])==i for i,x in enumerate(rows))
files={line[66:] for line in (p/'dataset.sha256').read_text().splitlines()}
assert files=={str(x) for x in pathlib.Path(ds).rglob('*') if x.is_file()} and len(files)==15
template=pathlib.Path('glows-p5a/run-act-vm.sh').read_text()
assert template.count('48781')==1
script=template.replace('cup_p5a_hybrid_r1','cup_p5c_recovery').replace('p5a_r1_smoke','p5c_smoke').replace('48781',str(d['frames']))
assert 'p5a' not in script and '--steps=' in script and 'steps=56170' in script
pathlib.Path('glows-p5c/run-act-vm.sh').write_text(script)
PY
cp "$m/dataset.sha256" "$pkg/SHA256SUMS"
cd "$pkg"
bash -n run-act-vm.sh
weight=torch/hub/checkpoints/resnet18-f37072fd.pth
mkdir -p "$(dirname "$weight")"
cp "../glows-p5a/$weight" "$weight"
echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $weight" | sha256sum -c -
sha256sum run-act-vm.sh "$weight" >> SHA256SUMS
tar -cf p5c.tar SHA256SUMS run-act-vm.sh "$weight" -C .. physical-ai26-course-project/datasets/local/cup_p5c_recovery
sha256sum p5c.tar > p5c.tar.sha256
sha256sum -c p5c.tar.sha256
# Independently check every regular member without extracting the archive.
python3 -I - <<'PY'
import hashlib,tarfile,pathlib
manifest=pathlib.Path('SHA256SUMS').read_bytes()
expected={line[66:]:line[:64] for line in manifest.decode().splitlines()}
expected['SHA256SUMS']=hashlib.sha256(manifest).hexdigest()
with tarfile.open('p5c.tar') as t:
    for member in t:
        if member.isdir(): continue
        assert member.isfile()
        with t.extractfile(member) as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1048576),b''): h.update(block)
            assert h.hexdigest()==expected.pop(member.name)
assert not expected
print('C3 ARCHIVE PASS')
PY
