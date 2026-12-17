"""Small genuine same-RGB CPU check, distinct from the sealed GPU experiment."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import sys
from types import MethodType
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT.parent),str(OUT.parent.parent/'runtime_audit')]
from experiment import schedules, sha, read, rmse, ROOT, AUDIT, BAC, BANK, SWAPS, BASE, terminal_probe
from verify_branches import BACLoop, FastWAM, released_action_model
sys.path.insert(0,str(BASE))
from runtime import ActionLoop

@torch.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('captures',type=Path,nargs='*')
    p.add_argument('--gpu-cohort-dir',type=Path)
    p.add_argument('--primary-only',action='store_true')
    p.add_argument('--threads',type=int,default=4)
    options=p.parse_args()
    if options.gpu_cohort_dir and options.captures:
        p.error('select explicit captures or a frozen GPU-cohort directory')
    if options.gpu_cohort_dir:
        plan=read(ROOT/'PROTOCOL.json')['states']
        options.captures=[options.gpu_cohort_dir/f"{r['task']}_ep{r['episode_index']}_f{r['frame_index']}.pt" for r in plan]
    if not options.captures:
        p.error('no captures selected')
    torch.set_num_threads(options.threads)
    model,info=released_action_model()
    model._denoise_action_with_video_cache=MethodType(FastWAM._denoise_action_with_video_cache,model)
    bank=read(BAC/'SCHEDULES.json')['by_task']
    whole=np.asarray(read(BANK)['by_budget']['97']['mask'])
    swaps=read(SWAPS)
    for cap in options.captures:
        dest=OUT/f"{cap.stem}.json"
        if options.gpu_cohort_dir and dest.is_file():
            old=read(dest)
            assert old['schedule_protocol_sha256']==sha(ROOT/'PROTOCOL.json') and old['action_arrays_sha256']==sha(dest.with_suffix('.npz'))
            assert old['also_in_gpu_cohort'] and old['observation_sha256'] in {r['observation_sha256'] for r in plan}
            if old.get('threads') == options.threads and old.get('independent_cpu_native_equal'):
                continue
        timeout=time.monotonic()+600
        while not cap.is_file() and time.monotonic()<timeout:
            time.sleep(2)
        assert cap.is_file(), cap
        bat=torch.load(cap,map_location='cpu',weights_only=True)
        args=bat['args']
        state=bat['observation']
        key=cap.stem
        assert state['split']=='validation' and sha(Path(state['file']))==state['observation_sha256']
        assert key==f"{state['task']}_ep{state['episode_index']}_f{state['frame_index']}"
        protocol=read(ROOT/'PROTOCOL.json')
        task=state['task']
        cpu_plan=read(AUDIT/'weighted97_shared50_sr_20261129_v1/offline_check/COHORT.json')
        assert state in cpu_plan or state in protocol['states']
        training=read(AUDIT/'task_terminal97_all50_20261125_v1/inputs/calibration/INPUTS.json')
        assert not any(r['episode_index']==state['episode_index'] for r in training)
        masks=schedules(task,bank[task],swaps,whole)
        ref=ActionLoop(model)(*args)[0].float().cpu().numpy()
        allfresh=BACLoop(model)(*args)[0].float().cpu().numpy()
        assert np.array_equal(ref,allfresh)
        expected=AUDIT/'weighted97_shared50_sr_20261129_v1/offline_check'/f'{key}.npz'
        if not expected.is_file():
            expected=expected.parent/'heldout48'/expected.name
        equal_to_other=None
        native_reference_file=None
        if expected.is_file():
            with np.load(expected) as z:
                other=z['full300'].copy()
                equal_to_other=np.array_equal(ref,other)
            native_reference_file=sha(expected)
            comparison=dict(capture_path=str(cap),capture_sha256=sha(cap),observation_sha256=state['observation_sha256'],
                            ref_path=str(expected),ref_sha256=native_reference_file,threads=torch.get_num_threads(),
                            replay_vs_reference=rmse(ref,other),equal=bool(equal_to_other))
            if key=='adjust_bottle_ep18_f64' and options.threads==8:
                torch.set_num_threads(6)
                ref6=ActionLoop(model)(*args)[0].float().cpu().numpy()
                torch.set_num_threads(8)
                comparison.update(threads6_vs_ref=rmse(ref6,other),threads6_eq=bool(np.array_equal(ref6,other)))
            if not equal_to_other or key=='adjust_bottle_ep18_f64':
                (OUT/f"native_compare_{key}.json").write_text(json.dumps(comparison,indent=2)+'\n')
            assert equal_to_other, f"{key}: native output on captured inputs differs from independently saved native Full, {comparison}" 
        rows={}
        arrays={'native':ref}
        arms=('bac_post_bua','author_terminal','matched_plus_step2')
        if not options.primary_only or key=='adjust_bottle_ep18_f16':
            arms += ('move_all_to_terminal','matched_move_all_to_step2','move_l3_terminal','matched_move_l3_step2','shared97_branch','shared97_whole')
        for arm in arms:
            mask=masks[arm]
            loop=ActionLoop(model, mask) if arm=='shared97_whole' else BACLoop(model,mask)
            trac={'index':-1}
            val=terminal_probe(model,loop,args,trac)[0].float().cpu().numpy()
            arrays[arm]=val
            rows[arm]=dict(**rmse(val,ref),terminal_local_velocity_rmse8=trac['local_rmse8'])
            if arm in ('author_terminal','move_all_to_terminal','shared97_branch','shared97_whole'):
                assert trac['local_rmse8']==0.0
        np.savez_compressed(OUT/f'{key}.npz',**arrays)
        item=dict(backend='CPU, BF16 eager, released action expert and real video K/V, text, proprio and noise from native CPU FastWAM',
            threads=options.threads,native_reference_file_sha256=native_reference_file,capture_sha256=sha(cap),task=task,episode_index=state['episode_index'],frame_index=state['frame_index'],
            observation_sha256=state['observation_sha256'],also_in_gpu_cohort=state in protocol['states'],native_all_fresh_equal=True,independent_cpu_native_equal=bool(equal_to_other) if equal_to_other is not None else None,
            schedule_protocol_sha256=sha(ROOT/'PROTOCOL.json'),checkpoint_sha256=info['checkpoint_sha256'],
            action_arrays_sha256=sha(OUT/f'{key}.npz'),by_arm=rows)
        dest=OUT/f'{key}.json'
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(item,indent=2)+'\n')
        os.replace(tmp,dest)
        print('CPU_REAL',key,{k:round(v['rmse8'],6) for k,v in rows.items()},flush=True)

if __name__=='__main__':
    run()
