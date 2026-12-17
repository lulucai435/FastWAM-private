"""Freeze the worker-startup correction after pt-z8rztyll failed before preflight."""
from __future__ import annotations
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
 assert (HERE/'JOB_FAILED.json').exists()
 assert not (HERE/'results_v2').exists()
 frozen=HERE/'frozen_v2_fix1';assert not frozen.exists()
 names=[r['path'] for r in json.loads((HERE/'frozen_v2/MANIFEST.json').read_text())['files']]
 frozen.mkdir()
 for name in names:shutil.copyfile(HERE/name,frozen/name)
 rows=[dict(path=name,sha256=sha(frozen/name)) for name in sorted(names)]
 save(frozen/'MANIFEST.json',dict(files=rows,
  content_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()))
 subprocess.run([sys.executable,'-c',"from run import verify_frozen; print(len(verify_frozen()['states']))"],
  env=os.environ|{'PYTHONPATH':str(frozen)},check=True)
 old=json.loads((HERE/'SUBMISSION_PLAN.json').read_text());assert old['authorized']
 plan=old.copy();plan['display_name']='fastwam-action-head-interaction-0927-v2-fix1'
 plan['command']=f'bash {frozen}/run.sh';plan['harness_manifest_sha256']=sha(frozen/'MANIFEST.json')
 plan['previous_failed_job']='pt-z8rztyll'
 plan['startup_correction']='Use existing project .venv Python if uv CLI is absent on worker; no new environment or experiment change.'
 plan['authorization']='User approved v2 experiment; this is a manual correction of a startup failure before any audit/preflight. Same GPU, Spot quota, four-hour cap, zero automatic retries, output and scientific protocol.'
 args=list(plan['create_argv'])
 args[args.index('--job-name')+1]=plan['display_name']
 args[args.index('--command')+1]=plan['command']
 plan['create_argv']=args
 save(HERE/'SUBMISSION_PLAN_fix1.json',plan)
 print('Frozen fix1:',len(rows),'files, SHA256',plan['harness_manifest_sha256'])
if __name__=='__main__':main()
