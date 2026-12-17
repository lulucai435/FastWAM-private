"""Freeze the complete v2 harness and prepare an inspectable one-GPU request."""
from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path
from run import verify_frozen,sha,selected_snapshot_heads

HERE=Path(__file__).resolve().parent
V1=HERE.parent/'action_video_heads_20260926_v1'

def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
 inp=HERE/'INPUTS.json';assert not inp.exists(),'INPUTS already frozen'
 shutil.copyfile(V1/'results_v1/INPUTS.json',inp)
 assert inp.read_bytes()==(V1/'results_v1/INPUTS.json').read_bytes()
 frozen=HERE/'frozen_v2';assert not frozen.exists(),'Frozen harness already exists'
 frozen.mkdir()
 names=['REQUEST.md','PROTOCOL.md','INPUTS.json','observer.py','run.py','independent_review.py',
        'analyze.py','report.py','completion_audit.py','test_observer.py','run.sh']
 for name in names:shutil.copyfile(HERE/name,frozen/name)
 rows=[dict(path=n,sha256=sha(frozen/n)) for n in sorted(names)]
 save(frozen/'MANIFEST.json',dict(files=rows,content_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()))
 # Verify the exact frozen entrypoint sees all 108 v1 inputs and source hashes.
 import subprocess,sys
 subprocess.run([sys.executable,'-c',"from run import verify_frozen; print(len(verify_frozen()['states']))"],
  env=__import__('os').environ|{'PYTHONPATH':str(frozen)},check=True)
 old=json.loads((V1/'SUBMISSION_PLAN.json').read_text())
 plan={k:old[k] for k in ('profile','workspace','pool','spec','workers','gpus','quota','priority','image','mounts')}
 plan.update(dict(authorized=False,display_name='fastwam-action-head-interaction-0927-v2',
  command=f'bash {frozen}/run.sh',output=str(HERE/'results_v2'),timeout_seconds=14400,
  kill_grace_seconds=30,retries=0,training_steps=0,environment_steps=0,states=108,
  noise_probes=36,diagnostic_calls=144,plain_probe_reference_calls=36,steps_per_action=10,
  head_pairs=720,raw_qkv_snapshots=144,harness_manifest_sha256=sha(frozen/'MANIFEST.json'),
  reference_resource_job='pt-u1xqij30',hardware_runtime_verify=True,
  create_argv=[old['create_argv'][0],'--profile',old['profile'],'acp','jobs','create',
   '--workspace-name',old['workspace'],'--aec2-name',old['pool'],'--job-name',
   'fastwam-action-head-interaction-0927-v2','--container-image-url',old['image'],
   '--training-framework','pytorch','--worker-spec',old['spec'],'--worker-nodes','1',
   '--priority',old['priority'],'--quota-type','spot','--retry-times','0',
   '--storage-mount',','.join(f"{m['id']}{m['subdir']}:{m['mount_path']}" for m in old['mounts']),
   '--command',f'bash {frozen}/run.sh']))
 save(HERE/'SUBMISSION_PLAN.json',plan)
 print('Frozen',len(rows),'files, 108 states, harness SHA',plan['harness_manifest_sha256'])
if __name__=='__main__':main()
