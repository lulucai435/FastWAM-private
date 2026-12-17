"""One bounded recovery attempt for each of three failed jobs; do not touch Global75."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent;AUDIT=ROOT.parent
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
assert not (ROOT/'MANIFEST.json').exists()
original=AUDIT/'global_dynamic_rollout_20261026_v1'
fixed=AUDIT/'global_static25_75_rollout_20261027_v1'
pilot=AUDIT/'control_feature_budget_20261027_v1'
manifests=[original/'MANIFEST.json',original/'recovery_v1/MANIFEST.json',original/'recovery_v2/MANIFEST.json',
    original/'recovery_v3/MANIFEST.json',fixed/'MANIFEST.json',pilot/'MANIFEST.json']
definitions=[('dustbin','pt-xnhexh6y',original/'recovery_v3/jobs/2/plan.json'),
    ('global25','pt-qdebbcqx',fixed/'jobs/0/plan.json'),('bsf','pt-5ouxl2an',pilot/'jobs/pilot/plan.json')]
for name,parent,source in definitions:
    p=read(source)
    p.update(name=f'fastwam-recovery-{name}-20261027-a1',parent_job=parent,
        authorization='继续补齐12任务及已同意的BSF试验；对失败作业修复后续跑',
        recovery='Reuse validated immutable episodes/stage receipts; unchanged resource configuration; one attempt, zero automatic retries')
    write(ROOT/'jobs'/name/'plan.json',p)
write(ROOT/'DIAGNOSIS.json',dict(
    jobs={'pt-xnhexh6y':dict(state='FAILED',cause='Native failed expert grasp indexed as nonempty in dustbin scene admission',completed_rollouts=880),
          'pt-qdebbcqx':dict(state='FAILED',cause='Worker Deleted, no Python exception or exit marker; platform cause not provided',completed_rollouts=20),
          'pt-5ouxl2an':dict(state='FAILED',cause='Worker Deleted after CUDA preflight; no Python exception or exit marker; platform cause not provided'),
          'pt-rd31os81':dict(state='RUNNING',action='Leave running; no duplicate',completed_rollouts_at_check=25)},
    manifests=[str(p) for p in manifests],scope='3bounded retries; existingGlobal75 untouched'))
pins={str(p):sha(p) for p in manifests}
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('jobs/*/plan.json')]:
    if p.suffix=='.py':ast.parse(p.read_text())
    pins[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=pins,dependency_manifests=[str(p) for p in manifests]))
print('THREE_RECOVERIES_PREPARED')
