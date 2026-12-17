import argparse
import numpy as np
import torch
from common import ROOT,verify,finish,states,dump,summary,sha
from model_io import load_model,inputs,deviation
from legacy_runtime import adapt_infer
from bac_runtime import BACLoop,Collector
from bac_schedule import schedule


@torch.inference_mode()
def run(out):
    verify();out.mkdir(parents=True,exist_ok=False)
    model,meta=load_model(out)
    cosines,l1s,checks=[],[],[]
    for s in states('calibration'):
        kw=inputs(s)
        native=model.infer_action(**kw)['action']
        collector=Collector()
        loop=BACLoop(model,observer=collector)
        actual=adapt_infer(model,loop)(**kw)['action']
        d=deviation(actual,native)
        assert d['finite'] and torch.equal(actual,native),('fresh port differs',s['id'],d)
        cos,l1=collector.statistics()
        assert np.isfinite(cos).all() and np.isfinite(l1).all()
        cosines.append(cos);l1s.append(l1);checks.append(dict(state_id=s['id'],**d))
        # A second call must start with an empty cache, not carry prior chunk values.
        if len(checks)==1:
            changed=dict(kw,initial_noise=-kw['initial_noise'])
            expected=model.infer_action(**changed)['action']
            port=adapt_infer(model,BACLoop(model))
            assert torch.equal(port(**changed)['action'],expected)
            assert torch.equal(port(**kw)['action'],native)
        print('CALIBRATION',s['id'],flush=True)
        del collector,loop
    mean_cos=np.mean(cosines,axis=0,dtype=np.float64)
    mean_l1=np.mean(l1s,axis=0,dtype=np.float64)
    plans={}
    for count in (3,5,7):
        for k in (0,5):
            name=f'bac_m{count}_k{k}'
            plans[name]=schedule(mean_cos,mean_l1,count,k)
    dump(out/'schedules.json',plans)
    dump(out/'native_checks.json',checks)
    dump(out/'runtime_config.json',meta)
    np.savez(out/'statistics.npz',cosines=np.stack(cosines),l1=np.stack(l1s),
             ids=np.array([s['id'] for s in states('calibration')]))
    finish(out,['schedules.json','native_checks.json','runtime_config.json','CONFIG.yaml','statistics.npz'],
        calibration_ids=[s['id'] for s in states('calibration')],validation_read=False,test_read=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=__import__('pathlib').Path,required=True)
    run(p.parse_args().out)
