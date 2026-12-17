import argparse
import csv
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from experiment import ROOT,read,dump,verify,checked,seal


def profile_report(attempt):
    rows=[];gpu=set()
    for name in ('global50','video_cg','video_cg_textcache'):
        p=attempt/name;checked(p);meta=read(p/'runtime_config.json');gpu.add(meta['gpu_inventory'])
        with (p/'wall.csv').open() as f:wall=list(csv.DictReader(f))
        with (p/'coarse.csv').open() as f:coarse=list(csv.DictReader(f))
        assert len(wall)==180 and len(coarse)==72
        latency=np.mean([np.median([float(r['wall_ms']) for r in wall if r['state_id']==s]) for s in {r['state_id'] for r in wall}])
        rows.append(dict(method=name,wall_ms=float(latency),coarse={k:float(np.mean([float(r[k]) for r in coarse])) for k in coarse[0] if k not in ('repeat','state_id')}))
    assert len(gpu)==1
    dump(attempt/'summary.json',rows)
    lines=['# Video-side profiling with action Global50','',
        'Normal wall and instrumented coarse spans are separate passes. Text caching is a separate exact-computation control.',
        '| Method | Model wall ms | VAE ms* | Text ms* | Video prepare ms* | Video prefill ms* | Action ms* |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        c=r['coarse'];lines.append(f"| {r['method']} | {r['wall_ms']:.3f} | {c['image_vae_ms']:.3f} | {c['text_ms']:.3f} | {c['video_prepare_ms']:.3f} | {c['video_prefill_ms']:.3f} | {c['action_global50_ms']:.3f} |")
    lines+=['','* Separate instrumented event pass; do not add these columns to uninstrumented wall.','No SR measured; see numerical checks for compilation deviation.']
    (attempt/'REPORT.md').write_text('\n'.join(lines)+'\n')
    seal(attempt,['summary.json','REPORT.md','stages.json'],status='complete',kind='profile')


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['profile','reuse','predict'],required=True);p.add_argument('--attempt',required=True)
    a=p.parse_args();verify();out=ROOT/'jobs'/a.kind/'attempts'/a.attempt;out.mkdir(parents=True,exist_ok=False)
    stages=[]
    def stage(script,*args):
        cmd=[sys.executable,'-u',str(ROOT/script),*map(str,args)]
        t=datetime.now(timezone.utc).isoformat();print('STAGE',cmd,flush=True)
        rc=subprocess.call(cmd)
        stages.append(dict(command=cmd,start=t,end=datetime.now(timezone.utc).isoformat(),returncode=rc))
        dump(out/'stages.json',stages);assert rc==0,(script,rc)
    try:
        if a.kind=='profile':
            for method in ('global50','video_cg','video_cg_textcache'):
                stage('profile_video.py','--attempt',out,'--method',method)
            profile_report(out)
        else:
            stage('sequence_data.py','--out',out/'inputs')
            stage('run_sequences.py','--attempt',out,'--kind',a.kind)
            checked(out/'results');seal(out,['stages.json','results/COMPLETE.json'],status='complete',kind=a.kind)
        (ROOT/'jobs'/a.kind/'STATE.md').write_text(f'COMPLETE / PASS execution. Results: {out}. No SR measured.\n')
        print('COMPLETE',a.kind,out,flush=True)
    except BaseException as e:
        dump(out/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
        (ROOT/'jobs'/a.kind/'STATE.md').write_text(f'FAILED: {out}/FAILURE.json\n');raise


if __name__=='__main__':main()
