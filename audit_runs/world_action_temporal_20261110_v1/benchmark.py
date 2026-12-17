"""Eight preregistered consecutive pairs; fitted selector inside full-infer timing."""
import time
import hashlib
import numpy as np
import torch
from common import ROOT,read,write,sha,protocol,data_folder,bundle,read_episode
from model_io import load_model,inputs,counters
from legacy_runtime import adapt_infer
from temporal_router import Router
from video_policy import PrefillGraph,PromptCache

def main():
    bundle();out=ROOT/'benchmark';out.mkdir(exist_ok=True)
    model,meta=load_model(out)
    import torch._dynamo.config as dc
    dc.cache_size_limit=256;dc.accumulated_cache_size_limit=1024
    router=Router(model,'temporal');infer=adapt_infer(model,router)
    video=PrefillGraph(model.mot.prefill_video_cache_tensor);model.mot.prefill_video_cache_tensor=video
    model.encode_prompt=PromptCache(model.encode_prompt)
    cases=[]
    for task in protocol()['tasks']:
        for scene in protocol()['benchmark']['scene_ids']:
            folder=data_folder(task,scene);receipt=read(folder/'COMPLETE.json')
            teacher=read_episode(task,'teacher',scene)
            assert teacher['replans']>=2 and teacher['plans'][1]['history_valid']
            for f,digest in receipt['files'].items():assert sha(folder/f)==digest
            configs=[inputs(dict(file=str(folder/f'{i:04d}.inputs.npz'),observation_sha256=sha(folder/f'{i:04d}.inputs.npz'))) for i in (0,1)]
            for c in configs:
                router.proprio=c['proprio'].float().cpu().numpy();router.prompt=c['prompt'];router.warming=True
                try:infer(**c)
                finally:router.warming=False
            router.freeze();video.graph.allow_capture=False
            router.reset_episode(task,scene,read(ROOT/'pairs'/task/f'{scene:04d}.json')['scene_seed'])
            router.prompt=configs[0]['prompt'];router.proprio=configs[0]['proprio'].float().cpu().numpy()
            router.force_budget=165;previous=infer(**configs[0]);router.force_budget=97
            assert hashlib.sha256(previous['action'].float().numpy().tobytes()).hexdigest()==teacher['plans'][0]['action_sha256'],'Input replay differs from collected teacher'
            h=router.history;snapshot=[x.clone() for x in (h.k,h.v,h.residual,h.mask)];key=h.key
            measurements={False:[],True:[]};actions=[]
            for round_id in range(protocol()['benchmark']['rounds']):
                for enabled in ((False,True) if round_id%2==0 else (True,False)):
                    h.commit(key,*snapshot[:3],snapshot[3],0)
                    router.plan_index=1;router.disable_selector=not enabled;router.prompt=configs[1]['prompt']
                    before=counters();torch.cuda.synchronize();start=time.perf_counter()
                    if enabled:router.proprio=configs[1]['proprio'].float().cpu().numpy()
                    result=infer(**configs[1]);torch.cuda.synchronize()
                    measurements[enabled].append((time.perf_counter()-start)*1000)
                    assert before==counters(),'Unexpected timed compilation'
                    if enabled:assert router.last['history_valid'] and router.last['predicted_gain'] is not None
                    actions.append(result['action'].clone())
            assert all(torch.equal(actions[0],a) for a in actions),'Probe changed deployed actions'
            off=float(np.median(measurements[False]));on=float(np.median(measurements[True]))
            cases.append(dict(task=task,scene=scene,planning_index=1,baseline_ms=off,selector_ms=on,
                overhead_fraction=(on-off)/off,rounds=measurements,actions_exact=True,
                data_receipt_sha256=sha(folder/'COMPLETE.json')))
            print('BENCHMARK_CASE',task,scene,cases[-1]['overhead_fraction'],flush=True)
            router.disable_selector=False
    assert len(cases)==8
    overhead=float(np.mean([x['overhead_fraction'] for x in cases]))
    write(ROOT/'analysis/BENCHMARK.json',dict(passed=overhead<=protocol()['gate']['overhead_fraction_max'],
        mean_case_median_overhead_fraction=overhead,aggregation='mean of eight case median relative overheads',
        cases=cases,fit_sha256=sha(ROOT/'deployment/FIT.json'),manifest_sha256=sha(ROOT/'MANIFEST.json'),runtime=meta))

if __name__=='__main__':main()
