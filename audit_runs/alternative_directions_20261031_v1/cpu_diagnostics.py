"""Read-only structural checks; writes only this exploratory run's new results."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = REPO / 'audit_runs/action_residual_acs_20261019_v1'
CAL = BASE / 'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/features/calibration'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    pins = {}
    scheduler = BASE / 'source/src/fastwam/models/wan22/schedulers/scheduler_continuous.py'
    pins[str(scheduler)] = sha(scheduler)
    spec = importlib.util.spec_from_file_location('sealed_scheduler', scheduler)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.WanContinuousFlowMatchScheduler()
    schedules = {}
    for shift in (1., 3., 5.):
        schedules[str(shift)] = {}
        for dtype in (torch.float32, torch.bfloat16):
            t, d = model.build_inference_schedule(10, torch.device('cpu'), dtype, shift_override=shift)
            v = d.float().abs().numpy()
            schedules[str(shift)][str(dtype)] = dict(timesteps=t.float().tolist(), deltas=d.float().tolist(),
                last_to_first_delta=float(v[-1]/v[0]), last_fraction_abs_delta=float(v[-1]/v.sum()),
                last3_fraction_abs_delta=float(v[-3:].sum()/v.sum()))
    bank = REPO / 'audit_runs/cache_cliff_20261029_v1/SCHEDULES.json'
    pins[str(bank)] = sha(bank)
    arms = {}
    for a in json.loads(bank.read_text())['arms']:
        mask = np.asarray(a['mask'], dtype=bool)
        arms[a['name']] = dict(calls=int((~mask).sum()), fresh_by_step=(~mask).sum(1).tolist(),
            last_skipped_layers_zero_based=np.flatnonzero(mask[-1]).tolist())
    # Pick task indices before inspecting traces; one early calibration state each.
    pins[str(BASE / 'INPUTS.json')] = sha(BASE / 'INPUTS.json')
    records = json.loads((BASE / 'INPUTS.json').read_text())['states']
    chosen = [r for r in records if r['episode_rank']==0 and r['rollout_phase']=='early' and r['task_index'] in (0, 5, 10)]
    assert len(chosen) == 3
    roundtrips = []
    for r in chosen:
        folder = CAL / f"state_{r['id']:03d}"
        pins[str(folder/'COMPLETE.json')] = sha(folder/'COMPLETE.json')
        receipt = json.loads((folder/'COMPLETE.json').read_text())
        trace_path = folder/'trace.pt'
        digest = sha(trace_path)
        assert digest == receipt['files']['trace.pt']
        pins[str(trace_path)] = digest
        trace = torch.load(trace_path, map_location='cpu', weights_only=True)
        x, y = trace['input'], trace['output']
        assert x.dtype == y.dtype == torch.bfloat16
        native_delta = y-x
        assert torch.equal(native_delta, trace['residual'])
        bf = x+native_delta
        fp = (x.float()+(y.float()-x.float())).to(y.dtype)
        err_bf = bf.float()-y.float()
        err_fp = fp.float()-y.float()
        roundtrips.append(dict(state_id=r['id'], task_index=r['task_index'], shape=list(x.shape),
            bf16_changed_fraction=float((bf!=y).float().mean()),
            bf16_hidden_rmse=float(err_bf.square().mean().sqrt()),
            bf16_hidden_max_abs=float(err_bf.abs().max()),
            fp32_changed_fraction=float((fp!=y).float().mean()),
            fp32_hidden_rmse=float(err_fp.square().mean().sqrt()),
            fp32_hidden_max_abs=float(err_fp.abs().max())))
    label_root = REPO/'audit_runs/recompute_value_20261021_v1/attempts/value_1084f2a3-9c44-4509-9728-568c0446062d/labels'
    rows = []
    for folder in sorted(label_root.glob('state_*')):
        p = folder/'rows.json'
        if not p.exists(): continue
        pins[str(folder/'COMPLETE.json')] = sha(folder/'COMPLETE.json')
        digest = sha(p)
        assert digest == json.loads((folder/'COMPLETE.json').read_text())['files']['rows.json']
        pins[str(p)] = digest
        rows.extend(json.loads(p.read_text()))
    by_step = {}
    # Age=1 makes equal numbers of (state,layer) interventions per step.
    for step in (3, 6, 9):
        part = [r for r in rows if r['step']==step and r['age']==1]
        assert len(part)==72*6
        by_step[str(step)] = dict(n=len(part), mean_rmse=float(np.mean([r['rmse'] for r in part])),
            mean_null_rmse=float(np.mean([r['null_rmse'] for r in part])),
            mean_vs_null_rmse=float(np.mean([r['vs_null_rmse'] for r in part])),
            note='All32-action RMSE from historical single-intervention audit; not first8 cliff metric; not independent samples.')
    result = dict(scope='CPU-only read-only scheduler/mask/quantization audit; no model forward, training, rollout or speed test.',
        schedules=schedules, masks=arms, residual_roundtrip=roundtrips, historical_single_interventions_age1=by_step,
        limitations=['Delta weighting explains a possible amplification route, not causality or a complete error bound.',
            'Exact age-zero hidden reconstruction does not establish that FP32 stale residuals lower final action error or improve SR.',
            'These are old calibration/exploratory data, not independent confirmation or unseen-task results.'])
    (ROOT/'CPU_DIAGNOSTICS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'PROVENANCE.json').write_text(json.dumps(dict(source_files=pins,script_sha256=sha(__file__)),indent=2)+'\n')
    print(json.dumps(dict(sigma5=schedules['5.0'],roundtrips=roundtrips,interventions=by_step),indent=2))


if __name__=='__main__':
    main()
