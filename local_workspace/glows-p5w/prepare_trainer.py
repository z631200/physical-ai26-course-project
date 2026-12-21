"""Generate a local LeRobot 0.4.4 trainer copy. Leave the installed package intact."""
from importlib.metadata import version, distribution
from pathlib import Path
import difflib
import hashlib

base = Path(__file__).resolve().parent
source = Path(distribution('lerobot').locate_file('lerobot/scripts/lerobot_train.py'))
original = source.read_text()
if version('lerobot')!='0.4.4' or hashlib.sha256(original.encode()).hexdigest()!='827a2b7e74341f1d89d5c508d62ce52592bb9cab0c74fe8a3de38e9f03886410':
    raise RuntimeError('Unexpected LeRobot trainer. Compare with the audited 0.4.4 source before proceeding.')
begin = original.index('    # create dataloader for offline training')
end = original.index('    dataloader = torch.utils.data.DataLoader(',begin)
modified = original[:begin]+'''    # P5-W modification: use the frozen per-episode phase quotas.
    from phase_sampler import PhaseSchedule
    sampler = PhaseSchedule(dataset, cfg, accelerator.num_processes, step)
    shuffle = False

'''+original[end:]
modified = modified.replace('        batch = next(dl_iter)\n','        batch = next(dl_iter)\n        sampler.observe(batch)\n')
if modified.count('sampler.observe(batch)')!=1:
    raise RuntimeError('Failed to attach sample audit')
compile(modified,'train_weighted.py','exec')
(base/'train_weighted.py').write_text(modified)
(base/'trainer.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),modified.splitlines(True),
                                                          'lerobot_train.py','train_weighted.py')))
print('Training adapter prepared',hashlib.sha256(modified.encode()).hexdigest())
