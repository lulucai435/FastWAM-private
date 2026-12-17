import hashlib,json
from protocol import BASE,ROOT,AFFECTED

def instruction(generate,np,task,condition,episode,paired,episode_info,instruction_type):
    old=BASE/'pairs/standard/robotwin'/task/condition/f'{episode:04d}.json'
    budget=20
    if paired is not None and old.exists() and not (task in AFFECTED and condition=='demo_randomized'):
        assert json.loads(old.read_text())==paired,'Canonical origin mismatch'
        budget=100
    choices=generate(task,[episode_info],budget)
    sampled=np.random.choice(choices[0][instruction_type])
    if paired is not None:assert sampled==paired['instruction'],'Language sampling mismatch'
    return str(sampled),budget

def revision():return hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest()
