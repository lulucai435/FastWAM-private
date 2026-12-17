"""Same-input BAC transfer diagnostics on held-out FastWAM observations."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent.parent
BAC = AUDIT / 'full_bac50_sr_20261125_v1'
ORIG = AUDIT / 'full_bac_20261021_v1'
BASE = AUDIT / 'action_residual_acs_20261019_v1'
INPUT = AUDIT / 'task_terminal97_all50_20261125_v1' / 'inputs'
BANK = AUDIT / 'acs50_joint_20261129_v1/bank/SCHEDULES.json'
SWAPS = AUDIT / 'bac75_failure_diagnosis_20261129_v1/paired_swaps.json'
ARMS = ('bac_post_bua', 'author_terminal', 'matched_plus_step2',
        'move_all_to_terminal', 'matched_move_all_to_step2',
        'move_l3_terminal', 'matched_move_l3_step2',
        'shared97_branch', 'shared97_whole')

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()

def write(p, value):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)

def schedules(task, entry, swaps, whole):
    post = np.asarray(entry['mask'], dtype=bool)
    m = {name: post.copy() for name in ARMS[:-2]}
    assert not post[0].any() and post[1].all() and digest(post.tolist()) == entry['mask_sha256']
    missing = np.flatnonzero(post[-1])
    assert len(missing) > 0
    m['author_terminal'][-1] = False
    m['matched_plus_step2'][1, missing] = False
    assert np.array_equal(m['author_terminal'].sum(0), m['matched_plus_step2'].sum(0))
    for branch in missing:
        donor = np.flatnonzero(~post[1:-1, branch])[0] + 1
        for destination, arm in ((9, 'move_all_to_terminal'), (1, 'matched_move_all_to_step2')):
            assert post[destination, branch]
            m[arm][donor, branch] = True
            m[arm][destination, branch] = False
    edits = swaps['by_task'][task]
    for change in edits['changes']:
        b = 6 + ['joint_attention','instruction_cross_attention','ffn'].index(change['branch'])
        t = change['drop_step'] - 1
        for destination, arm in ((9, 'move_l3_terminal'), (1, 'matched_move_l3_step2')):
            assert not post[t, b] and post[destination, b]
            m[arm][t, b] = True
            m[arm][destination, b] = False
    assert digest(m['move_l3_terminal'].tolist()) == edits['late_sha256']
    assert digest(m['matched_move_l3_step2'].tolist()) == edits['early_sha256']
    for arm in ARMS[3:7]:
        assert np.array_equal(m[arm].sum(0), post.sum(0)), (task, arm)
    m['shared97_whole'] = whole
    m['shared97_branch'] = np.repeat(whole, 3, axis=1)
    assert (~m['shared97_branch']).sum() == 291
    return m

def prepare():
    val = INPUT / 'validation'
    stamp = read(val / 'VERIFIED_old16.json')
    catalog = []
    for p in sorted(val.glob('*/INPUTS.json')):
        catalog.extend(read(p))
    assert len(catalog) == stamp['observations'] == 288
    calibration = {r['episode_index'] for r in read(INPUT / 'calibration/INPUTS.json')}
    assert not calibration.intersection(r['episode_index'] for r in catalog)
    states = []
    for task in sorted({r['task'] for r in catalog}):
        group = [r for r in catalog if r['task'] == task]
        ep = min(r['episode_index'] for r in group)
        chosen = sorted((r for r in group if r['episode_index'] == ep), key=lambda r:r['frame_index'])
        assert len(chosen) == 3 and all(r['split'] == 'validation' and sha(Path(r['file'])) == r['observation_sha256'] for r in chosen)
        states.extend(chosen)
    assert len(states) == 48 and len({r['task'] for r in states}) == 16
    source = read(BAC / 'SCHEDULES.json')['by_task']
    whole = np.asarray(read(BANK)['by_budget']['97']['mask'])
    swaps = read(SWAPS)
    counts = {}
    for task, entry in source.items():
        m = schedules(task, entry, swaps, whole)
        counts[task] = {name:{'calls':int((~mask).sum()),'digest':digest(mask.tolist())} for name,mask in m.items()}
    config = dict(states=states, tasks=16, episodes=16, observed_frames=48,
                  selection='First numerically indexed held-out episode per task in the verified 16-task pool; all three frozen frames; no SR labels.',
                  arms=list(ARMS), schedule_counts=counts, sources={str(p):sha(p) for p in (
                      BANK, SWAPS, BAC/'SCHEDULES.json', ORIG/'bac_runtime.py', val/'VERIFIED_old16.json',
                      BASE/'runtime.py', BASE/'legacy_runtime.py', BASE/'model_io.py', BASE/'protocol.py',
                      ORIG/'official_reference/BACInfer/core/diffusion_cache_wrapper.py')},
                  primary='RMSE of normalized first 8x14 action coordinates versus native Full on identical input and noise',
                  secondary='RMSE of masked vs native Full terminal velocity on each arm own preterminal latent; cannot measure accumulated error',
                  costing='Post-BUA same missing branch identities in terminal/step2 pair. Calls measure branch counts, not equal wall time.',
                  backend='Eager BF16; no denoising graph or simulation. Shared whole schedule uses 97 block calls, expanded branch schedule uses 291 branch calls.')
    out = ROOT/'PROTOCOL.json'
    if out.exists():
        assert read(out) == config
    else:
        write(out, config)
    print('FROZEN', len(states), 'observations', len(source), 'schedules', flush=True)

def terminal_probe(model, runner, args, trace):
    """Measure native terminal prediction at exactly the arm's own incoming latent."""
    row = runner.mask[-1]
    fn = runner.steps[row]
    def step(**kwargs):
        pred, cache = fn(**kwargs)
        if trace['index'] == 9:
            inp = {k:v for k,v in kwargs.items() if k != 'cache'}
            native = model._denoise_action_with_video_cache(**inp)
            trace['local_rmse8'] = float((pred[:, :8].float() - native[:, :8].float()).square().mean().sqrt())
        return pred, cache
    old = runner.steps.copy()
    def wrap(original):
        def call(**kwargs):
            trace['index'] += 1
            return original(**kwargs)
        return call
    runner.steps = {r:wrap(step if r == row else f) for r,f in old.items()}
    try:
        out = runner(*args)
    finally:
        runner.steps = old
    assert trace['index'] == 9 and 'local_rmse8' in trace
    return out

def rmse(a,b):
    d = (a-b).astype(np.float64)
    assert np.isfinite(d).all() and d.shape == (32,14)
    return {'rmse8':float(np.sqrt(np.mean(d[:8]**2))), 'rmse32':float(np.sqrt(np.mean(d**2)))}

def aggregate(config):
    rows = [read(p) for p in sorted((ROOT/'responses').glob('*.json'))]
    assert len(set((r['task'],r['episode_index'],r['frame_index']) for r in rows)) == len(rows)
    assert len(rows) <= len(config['states'])
    if not rows:
        return
    result = {}
    for arm in ARMS:
        x = np.array([r[arm]['rmse8'] for r in rows]); v = np.array([r[arm]['terminal_local_velocity_rmse8'] for r in rows])
        result[arm] = {'mean_rmse8':float(x.mean()),'median_rmse8':float(np.median(x)),
            'p90_rmse8':float(np.quantile(x,0.9)),'mean_terminal_local_velocity_rmse8':float(v.mean())}
    pairs = {}
    for a,b in [('author_terminal','bac_post_bua'), ('author_terminal','matched_plus_step2'),
                ('move_all_to_terminal','matched_move_all_to_step2'), ('move_l3_terminal','matched_move_l3_step2'),
                ('shared97_branch','shared97_whole')]:
        d = np.array([r[a]['rmse8']-r[b]['rmse8'] for r in rows])
        pairs[f'{a}_minus_{b}'] = {'improve':int((d<0).sum()),'tie':int((d==0).sum()),'worse':int((d>0).sum()),'mean_diff_rmse8':float(d.mean())}
    write(ROOT/'SUMMARY.json',dict(states=len(rows),planned=len(config['states']),tasks=len(set(r['task'] for r in rows)),
          complete=len(rows)==len(config['states']),by_arm=result,paired=pairs))

def run():
    import torch
    sys.path[:0] = [str(BASE), str(ORIG)]
    from bac_runtime import BACLoop
    from legacy_runtime import adapt_infer
    from model_io import inputs, load_model
    from runtime import ActionLoop
    config = read(ROOT/'PROTOCOL.json')
    for path, sealed in config['sources'].items():
        assert sha(Path(path)) == sealed, path
    runtime_dir = ROOT/'runtime'
    runtime_dir.mkdir(exist_ok=True)
    model, meta = load_model(runtime_dir)
    write(runtime_dir/'MODEL.json', meta)
    responses = ROOT/'responses'
    responses.mkdir(exist_ok=True)
    source = read(BAC/'SCHEDULES.json')['by_task']
    whole = np.asarray(read(BANK)['by_budget']['97']['mask'])
    swaps = read(SWAPS)
    ptr = {}
    native_runner = ActionLoop(model)
    def capture(*args):
        ptr['args'] = args
        return native_runner(*args)
    infer = adapt_infer(model, capture)
    with torch.inference_mode():
        for state in config['states']:
            task = state['task']
            name = f"{task}_{state['episode_index']}_{state['frame_index']}"
            receipt = responses/(name+'.json')
            if receipt.is_file():
                old = read(receipt)
                assert old['input_sha256']==state['observation_sha256'] and old['actions_sha256']==sha(receipt.with_suffix('.npz'))
                assert old['config_sha256']==sha(ROOT/'PROTOCOL.json')
                continue
            kw = inputs(state)
            # Full-path model call validates the native returned action AND the adapted capture runner.
            native = model.infer_action(**kw)['action']
            ref = infer(**kw)['action']
            assert torch.equal(native,ref), name
            args = ptr.pop('args')
            assert torch.equal(ref, BACLoop(model)(*args)[0].float().cpu()), 'no-skip BAC differs from native'
            masks = schedules(task, source[task], swaps, whole)
            row = {k:state[k] for k in ('task','episode_index','frame_index')}
            row.update(input_sha256=state['observation_sha256'],config_sha256=sha(ROOT/'PROTOCOL.json'),all_refresh_bit_equal=True)
            arrays = dict(native=ref.numpy())
            for arm in ARMS:
                mask = masks[arm]
                assert digest(mask.tolist()) == config['schedule_counts'][task][arm]['digest']
                runner = ActionLoop(model, mask) if arm=='shared97_whole' else BACLoop(model, mask)
                trace = {'index':-1}
                action = terminal_probe(model,runner,args,trace)[0].float().cpu().numpy()
                arrays[arm] = action
                row[arm] = dict(**rmse(action, arrays['native']), terminal_local_velocity_rmse8=trace['local_rmse8'])
                if arm in ('author_terminal','move_all_to_terminal','shared97_branch','shared97_whole'):
                    assert trace['local_rmse8'] == 0.0, (arm,trace)
            path = receipt.with_suffix('.npz')
            tmp = path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
            tmp.replace(path)
            row['actions_sha256'] = sha(path)
            write(receipt, row)
            aggregate(config)
            print('OBSERVED', name, 'baseline', row['bac_post_bua']['rmse8'], 'terminal', row['author_terminal']['rmse8'], flush=True)
    aggregate(config)
    assert read(ROOT/'SUMMARY.json')['complete']

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    if p.parse_args().prepare:
        prepare()
    else:
        run()
