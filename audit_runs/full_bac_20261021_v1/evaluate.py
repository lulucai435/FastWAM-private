"""Validation-only candidate selection; no held-out actions read here."""
import argparse
import numpy as np
import torch
from common import verify,checked,finish,read,dump,states,summary,make_loop,sha
from model_io import load_model,inputs,deviation
from legacy_runtime import adapt_infer


@torch.inference_mode()
def run(attempt):
    verify();checked(attempt/'calibration')
    plans=read(attempt/'calibration/schedules.json')
    out=attempt/'selection';out.mkdir(exist_ok=False)
    model,meta=load_model(out)
    methods=['whole50']+sorted(plans)
    loops={name:make_loop(model,name,plans) for name in methods}
    infer=adapt_infer(model,loops['whole50'])
    errors={n:[] for n in methods};outputs={}
    for s in states('validation'):
        kw=inputs(s);ref=model.infer_action(**kw)['action']
        outputs[f"full_{s['id']}"]=ref.numpy()
        for name in methods:
            model._audit_runner=loops[name]
            action=infer(**kw)['action'];d=deviation(action,ref)
            assert d['finite']
            errors[name].append(dict(state_id=s['id'],task_index=s['task_index'],**d))
            outputs[f"{name}_{s['id']}"]=action.numpy()
        print('VALIDATION',s['id'],flush=True)
    stats={n:summary(rows) for n,rows in errors.items()}
    ref=stats['whole50']
    candidates=[n for n in plans if plans[n]['top_k']==5]
    eligible=[n for n in candidates if stats[n]['mean_rmse']<=ref['mean_rmse']
              and stats[n]['p90_rmse']<=ref['p90_rmse']]
    if eligible:
        chosen=min(eligible,key=lambda n:(-plans[n]['skipped_submodule_calls'],stats[n]['mean_rmse'],n))
    else:
        chosen=min(candidates,key=lambda n:(stats[n]['mean_rmse'],stats[n]['p90_rmse'],n))
    ablation=chosen.replace('_k5','_k0')
    selected=dict(chosen=chosen,ablation=ablation,eligible=eligible,
        quality_gate_passed=chosen in eligible,summary=stats,
        test_methods=['full','whole50',ablation,chosen],
        rule='Among k5 with validation mean AND p90 RMSE <= whole50, choose most skipped calls. If none, minimum mean RMSE diagnostic fallback; do not claim quality parity.',
        limitations='Global multi-task calibration; no SR; no cost equality inferred from call counts.',
        schedules_sha256=sha(attempt/'calibration/schedules.json'))
    dump(out/'selection.json',selected);dump(out/'errors.json',errors)
    dump(out/'runtime_config.json',meta);np.savez(out/'actions.npz',**outputs)
    finish(out,['selection.json','errors.json','runtime_config.json','CONFIG.yaml','actions.npz'],
           validation_ids=[s['id'] for s in states('validation')],test_read=False)
    print('SELECTED',chosen,'QUALITY_GATE',selected['quality_gate_passed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=__import__('pathlib').Path,required=True)
    run(p.parse_args().attempt)
