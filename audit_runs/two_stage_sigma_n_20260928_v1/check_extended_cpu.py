"""Record all CPU-only checks. This file cannot submit a job or load model weights."""
import os
from pathlib import Path
import subprocess
import sys
from io_utils import read,save,sha,validate_plan

ROOT=Path(__file__).resolve().parent


def main():
    plan=validate_plan(ROOT/'prepared_v1/RUN_PLAN.json')
    assert not plan['gpu_authorized']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',
        TWO_STAGE_SOURCE=plan['source'],PRIOR_COMPUTE_TEST_SOURCE=plan['source'],
        PRIOR_COMPUTE_TEST_PARENT=str(ROOT.parent/'one_pass_future_kv_20260924_v1/source_v1'))
    commands=[[sys.executable,'-m','unittest','discover','-s',str(ROOT),'-p','test_*.py'],
        [sys.executable,str(ROOT.parent/'prior_guided_compute_20260927_v1/frozen_v1/test_model_prior.py')],
        ['bash','-n',str(ROOT/'run_a.sh')]]
    rows=[]
    for command in commands:
        result=subprocess.run(command,env=env,capture_output=True,text=True,timeout=120)
        rows.append(dict(command=command,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
        print(result.stdout+result.stderr,flush=True)
    save(ROOT/'CPU_EXTENDED_CHECKS.json',dict(passed=all(r['returncode']==0 for r in rows),
        tests=rows,gpu_used=False,model_weights_loaded=False,synthetic_results_only=True,
        scientific_audit_complete=False,
        source_files={p.name:sha(p) for p in sorted(ROOT.glob('*.py'))},
        prepared_plan_sha256=sha(ROOT/'prepared_v1/RUN_PLAN.json')))
    assert all(r['returncode']==0 for r in rows)
    print('EXTENDED_CPU_CHECKS_PASSED',flush=True)


if __name__=='__main__':
    main()
