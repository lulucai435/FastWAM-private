"""Frozen overlay: preserve old rows and model, repair only scene admission."""
import ast
import hashlib
import json
from pathlib import Path

RECOVERY=Path(__file__).resolve().parent
ROOT=RECOVERY.parent
def edit(text,old,new,n=1):
    assert text.count(old)==n,(old,text.count(old));return text.replace(old,new)
def save(name,text):
    p=RECOVERY/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
    if p.suffix=='.py':ast.parse(text)
def main():
    assert not (RECOVERY/'MANIFEST.json').exists()
    source=(ROOT/'run_common.py').read_text()
    source=edit(source,'ROOT=Path(__file__).resolve().parent','RECOVERY=Path(__file__).resolve().parent\nROOT=RECOVERY.parent')
    source=edit(source,"def verify():\n    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p", "def verify():\n    for manifest in (ROOT/'MANIFEST.json',RECOVERY/'MANIFEST.json'):\n        for p,h in read(manifest)['files'].items():assert sha(p)==h,p")
    source=edit(source,"    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')", "    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')\n    if 'recovery_manifest_sha256' in r:\n        assert r['recovery_manifest_sha256']==sha(RECOVERY/'MANIFEST.json')")
    save('run_common.py',source)
    source=(ROOT/'sr_adapter.py').read_text()
    source=edit(source,'from run_common import ROOT,DYNAMIC,BASE,','from run_common import ROOT,RECOVERY,DYNAMIC,BASE,')
    source=edit(source,"write(episode_path(task,method,i),dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),", "write(episode_path(task,method,i),dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json'),")
    source=edit(source,"write(p,dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),episode_id=index,", "write(p,dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),admission_recovery_sha256=sha(RECOVERY/'MANIFEST.json'),episode_id=index,")
    save('sr_adapter.py',source)
    source=(ROOT/'robotwin_root/script/eval_policy.py').read_text()
    old='''                args["render_freq"] = render_freq
                raise

        if (not expert_check)'''
    new='''                args["render_freq"] = render_freq
                from admission import expected_expert_rejection, record_rejection
                if expected_expert_rejection(e):
                    record_rejection(task_name, now_id, now_seed - 1, e)
                    print('EXPERT_SCENE_REJECTED', now_seed - 1, repr(e), flush=True)
                    continue
                raise

        if (not expert_check)'''
    source=edit(source,old,new);save('robotwin_root/script/eval_policy.py',source)
    sim=RECOVERY/'robotwin_root'
    for name in ('assets','envs','description','policy','task_config'):
        p=sim/name
        if not p.exists():p.symlink_to(ROOT/'robotwin_root'/name,target_is_directory=True)
    for old in (ROOT/'robotwin_root/script').iterdir():
        if old.is_file() and old.name!='eval_policy.py':
            p=sim/'script'/old.name
            if not p.exists():p.symlink_to(old)
    source=(ROOT/'run_shard.py').read_text()
    source=edit(source,"job=ROOT/'jobs'/str(shard)","job=RECOVERY/'jobs'/str(shard)")
    source=edit(source,"cwd=ROOT/'robotwin_root'","cwd=RECOVERY/'robotwin_root'")
    source=edit(source,"str(ROOT/'analyze.py')","str(RECOVERY/'analyze.py')",2)
    source=edit(source,"write(ROOT/'jobs'/str(shard)/'FAILURE.json'","write(RECOVERY/'jobs'/str(shard)/'FAILURE.json'")
    # Local report remains beside original outputs, so the final merger sees all four shards.
    save('run_shard.py',source)
    source=(ROOT/'analyze.py').read_text()
    source=edit(source,"frozen_selector_sha256=sha(DYNAMIC/'selector/SELECTOR.json'),", "frozen_selector_sha256=sha(DYNAMIC/'selector/SELECTOR.json'),\n        recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json'),\n        admission_amendment='Known None grasp pose in expert-only admission is logged and skipped; all actual policy failures retained',")
    save('analyze.py',source)
    source=(ROOT/'worker.sh').read_text()
    source=edit(source,'ROLLOUT_ROOT=/data/code/FastWAM/audit_runs/global_dynamic_rollout_20261026_v1',f'ROLLOUT_ROOT={RECOVERY}')
    save('worker.sh',source)
    source=(ROOT/'submit.py').read_text()
    source=edit(source,'from run_common import ROOT,read,write,verify','from run_common import RECOVERY as ROOT,read,write,verify')
    source=edit(source,"    verify();out=ROOT/'jobs'/str(shard);p=read(out/'plan.json')", "    verify();out=ROOT/'jobs'/str(shard);p=read(out/'plan.json')\n    parent=json.loads(call(['acp','jobs','describe',p['parent_job'],'--workspace-name',p['workspace']]))\n    assert parent['state']=='FAILED','Parent must be terminal; no duplicate active workers'")
    source=edit(source,"choices=range(4)","choices=(0,2,3)")
    save('submit.py',source)
    source=(ROOT/'status.py').read_text()
    source=edit(source,'from run_common import ROOT,read,write','from run_common import RECOVERY as ROOT,read,write')
    source=edit(source,'for i in range(4):','for i in (0,2,3):')
    save('status.py',source)
    parents={0:'pt-cwsz31z1',2:'pt-9sybsxxn',3:'pt-p8i46ss2'}
    for shard,jid in parents.items():
        plan=json.loads((ROOT/'jobs'/str(shard)/'plan.json').read_text())
        plan.update(name=f'fastwam-global-rollout-recovery-s{shard}-20261026-v1',parent_job=jid,
            command=f'timeout --signal=TERM --kill-after=60s 43200 bash {RECOVERY}/worker.sh {shard}',
            scope=plan['scope']+'; resume verified episodes; repair expert-only null grasp pose rejection')
        p=RECOVERY/'jobs'/str(shard)/'plan.json';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
    print('RECOVERY_OVERLAY_BUILT')

if __name__=='__main__':main()
