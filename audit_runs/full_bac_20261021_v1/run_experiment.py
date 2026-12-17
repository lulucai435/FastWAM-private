"""Finite sequential GPU experiment. Each timed method gets a fresh process."""
import argparse
import csv
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from common import ROOT,verify,read,dump,checked,finish,summary


def report(attempt):
    checked(attempt/'calibration');checked(attempt/'selection')
    selection=read(attempt/'selection/selection.json')
    methods=['eager_full']+['compile_graph_'+n for n in selection['test_methods']]
    rows=[];inventories=set()
    for name in methods:
        folder=attempt/'benchmarks'/name;receipt=checked(folder)
        assert receipt['wall_samples']==180 and receipt['action_samples']==72
        config=read(folder/'runtime_config.json');inventories.add(config['gpu_inventory'])
        errors=[r for r in read(folder/'numerical_checks.json') if r['check']=='paired_full_eager']
        assert len(errors)==36 and len({r['state_id'] for r in errors})==36
        def latency(filename,key):
            with (folder/filename).open() as f:data=list(csv.DictReader(f))
            # Median repeats per state, then average the 36 states.
            groups={sid:[float(r[key]) for r in data if r['state_id']==sid] for sid in {r['state_id'] for r in data}}
            return float(np.mean([np.median(v) for v in groups.values()]))
        rows.append(dict(method=name,wall_ms=latency('latency.csv','wall_ms'),
            action_ms=latency('action_latency.csv','action_ms'),**summary(errors)))
    assert len(inventories)==1
    full=next(r for r in rows if r['method']=='compile_graph_full')
    whole=next(r for r in rows if r['method']=='compile_graph_whole50')
    bac=next(r for r in rows if r['method']=='compile_graph_'+selection['chosen'])
    interpretation=dict(bac_wall_reduction_vs_full=1-bac['wall_ms']/full['wall_ms'],
        bac_wall_reduction_vs_whole50=1-bac['wall_ms']/whole['wall_ms'],
        test_mean_and_p90_no_worse_than_whole50=bac['mean_rmse']<=whole['mean_rmse'] and bac['p90_rmse']<=whole['p90_rmse'],
        sr_measured=False,original_dp_t_reproduction=False)
    dump(attempt/'results.json',dict(rows=rows,selection=selection,interpretation=interpretation))
    lines=['# Full BAC mechanisms on FastWAM','',
      'Pinned official ACS + submodule residual caching + BUA top-5. Global calibration on 36 historical states.',
      'FastWAM port, not reproduction of original DP-T benchmark. No closed-loop SR. Test episodes differ; tasks are shared.',
      '',f"Selected: {selection['chosen']}; validation quality gate: {selection['quality_gate_passed']}.",
      '', '| Method | Model wall ms | Action ms | Mean action RMSE | P90 RMSE |',
      '|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['method']} | {r['wall_ms']:.4f} | {r['action_ms']:.4f} | {r['mean_rmse']:.7f} | {r['p90_rmse']:.7f} |")
    lines += ['',f"BAC model-wall reduction vs CG Full: {interpretation['bac_wall_reduction_vs_full']:.2%}.",
        f"BAC model-wall reduction vs CG whole50: {interpretation['bac_wall_reduction_vs_whole50']:.2%}.",
        f"Test mean AND P90 RMSE no worse than whole50: {interpretation['test_mean_and_p90_no_worse_than_whole50']}.",
        'All RMSE values reference native eager. Speed is measured, not inferred from cache fraction.',
        'Cannot infer SR preservation, superiority at matched SR, or unseen-task generalization.']
    (attempt/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(attempt,['results.json','REPORT.md','stages.json'],status='complete')


def main():
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);a=p.parse_args()
    verify();attempt=ROOT/'attempts'/a.attempt;attempt.mkdir(parents=True,exist_ok=False)
    dump(attempt/'STARTED.json',dict(time=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
    stages=[]
    def stage(script,*args):
        cmd=[sys.executable,'-u',str(ROOT/script),*map(str,args)]
        started=datetime.now(timezone.utc).isoformat()
        print('STAGE',cmd,flush=True)
        rc=subprocess.call(cmd)
        stages.append(dict(command=cmd,start=started,end=datetime.now(timezone.utc).isoformat(),returncode=rc))
        dump(attempt/'stages.json',stages)
        assert rc==0,(script,rc)
    try:
        stage('calibrate.py','--out',attempt/'calibration')
        stage('evaluate.py','--attempt',attempt)
        stage('benchmark.py','--attempt',attempt,'--mode','eager','--method','full')
        sel=read(attempt/'selection/selection.json')
        for method in sel['test_methods']:
            stage('benchmark.py','--attempt',attempt,'--mode','compile_graph','--method',method)
        report(attempt)
        (ROOT/'STATE.md').write_text(f'COMPLETE / PASS (execution checks). Results: {attempt}/REPORT.md. No SR measured.\n')
        print('EXPERIMENT_COMPLETE',attempt,flush=True)
    except BaseException as e:
        dump(attempt/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
        (ROOT/'STATE.md').write_text(f'FAILED: {attempt}/FAILURE.json. Do not infer resource reclamation without evidence.\n')
        raise


if __name__=='__main__':main()
