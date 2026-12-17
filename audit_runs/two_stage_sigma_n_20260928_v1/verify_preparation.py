"""CPU-only preparation check and actual pinned-scheduler example traces."""
import os
from pathlib import Path
import subprocess
import sys
import torch
from io_utils import read,save,sha,validate_plan
from test_sampler import Scheduler

ROOT=Path(__file__).resolve().parent


def main():
    prepared=ROOT/'prepared_v1'
    plan=validate_plan(prepared/'RUN_PLAN.json')
    assert not plan['gpu_authorized']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',
        TWO_STAGE_SOURCE=plan['source'],PRIOR_COMPUTE_TEST_SOURCE=plan['source'],
        PRIOR_COMPUTE_TEST_PARENT=str(ROOT.parent/'one_pass_future_kv_20260924_v1/source_v1'))
    commands=[[sys.executable,'-m','unittest','discover','-s',str(prepared),'-p','test_*.py'],
        [sys.executable,str(ROOT.parent/'prior_guided_compute_20260927_v1/frozen_v1/test_model_prior.py')],
        ['bash','-n',str(prepared/'run_a.sh')]]
    results=[]
    for command in commands:
        r=subprocess.run(command,env=env,capture_output=True,text=True,timeout=120)
        results.append(dict(command=command,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
        print(r.stdout+r.stderr,flush=True)
    assert all(r['returncode']==0 for r in results)
    scheduler=Scheduler()
    examples=[]
    for sigma in (1.,.4):
        for n in (2,4,10):
            t,d=scheduler.build_inference_schedule(n,torch.device('cpu'),torch.bfloat16,
                shift_override=5.,start_sigma=sigma)
            examples.append(dict(start_sigma=sigma,N=n,timesteps=t.float().tolist(),
                sigmas_from_quantized_t=(t.float()/1000).tolist(),deltas=d.float().tolist(),
                ideal_terminal_sigma=0.,note='Actual pinned constructor on CPU, BF16; GPU trace still pending'))
    save(ROOT/'CPU_PREFLIGHT.json',dict(passed=True,phase='A',gpu_used=False,model_weights_loaded=False,
        tests=results,examples=examples,plan_sha256=sha(prepared/'RUN_PLAN.json'),
        source_manifest_sha256=sha(Path(plan['source'])/'SOURCE_MANIFEST.json')))
    print('PHASE_A_CPU_PREFLIGHT_PASSED',flush=True)


if __name__=='__main__':
    main()
