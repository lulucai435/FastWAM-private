"""Keep original language sampling budget when replaying canonical scenes."""
import hashlib,json
from pathlib import Path
BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')

def description_budget(task,condition,episode,paired,old_root=None):
    assert paired is not None, 'B-only replay requires canonical scene'
    root=BASE/'pairs/standard/robotwin' if old_root is None else Path(old_root)
    path=root/task/condition/f'{episode:04d}.json'
    if path.exists():
        assert json.loads(path.read_text())==paired, 'Old canonical scene changed'
        return 100
    return 20

def instruction(generate,np,task,condition,episode,paired,episode_info,instruction_type,old_root=None):
    budget=description_budget(task,condition,episode,paired,old_root)
    descriptions=generate(task,[episode_info],budget)
    sampled=np.random.choice(descriptions[0][instruction_type])
    assert paired['instruction']==sampled, 'Language sampling mismatch after restoring original candidate budget'
    return paired['instruction'],budget

def patch_sha():
    return hashlib.sha256((Path(__file__).parent/'MANIFEST.json').read_bytes()).hexdigest()
