import ast
import subprocess
from submit import ROOT,read,write,sha

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
original=ROOT.parent/'global_dynamic_rollout_20261026_v1'
dependencies=[original/'MANIFEST.json',*[original/f'recovery_v{i}/MANIFEST.json' for i in (1,2,3)],ROOT.parent/'global_static25_75_rollout_20261027_v1/MANIFEST.json']
files=[*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),*ROOT.glob('jobs/*/plan.json'),*dependencies]
for p in files:
    if p.suffix=='.py':ast.parse(p.read_text())
    if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
write(ROOT/'MANIFEST.json',dict(files={str(p):sha(p) for p in files},dependency_manifests=list(map(str,dependencies))))
print('SEALED',len(files),'local files and dependency manifests')
