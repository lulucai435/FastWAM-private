"""Resumable GPU collection; existing observations are exploratory, not fresh test."""
import argparse
import time
import numpy as np
import torch

from trial import (ROOT, PILOT, DYNAMIC, BUDGETS, read, dump, sha, checked,
                   seal, save_npz, records, state_dir, progress)
from functional_helpers import (PrefixObserver, decoder_directions,
                                central_response, quadratic_matrix, drift_features)


def array(t):
    return t.detach().float().cpu().numpy().copy()


class Capture:
    def __init__(self, model):
        self.model, self.args = model, None

    def __call__(self, *args):
        from runtime import ActionLoop
        self.args = args
        return ActionLoop(self.model)(*args)


def run(model, args, mask=None, observer=None):
    from runtime import ActionLoop
    loop = ActionLoop(model, mask=mask, observer=observer)
    try:
        return loop(*args)
    finally:
        # Release closure references after each finite-difference invocation.
        loop.steps.clear()
        loop.observer = None


def archived(group, row):
    import experiment as old
    folder = PILOT/'collected'/group/f'{row["id"]:05d}'
    assert old.ROOT == PILOT and old.checked(folder)
    assert read(folder/'COMPLETE.json')['input_sha256'] == row['observation_sha256']
    with np.load(folder/'arrays.npz', allow_pickle=False) as data:
        assert data['budgets'].tolist() == list(BUDGETS)
        return {k:data[k].copy() for k in ('actions', 'probe19', 'proprio', 'prefix')}


def calibration_rows():
    rows = [r for r in records('development') if r['split'] == 'train']
    selected = []
    for task in sorted({r['task_index'] for r in rows}):
        ss = sorted((r for r in rows if r['task_index']==task), key=lambda r:r['frame_index'])
        selected.append(ss[len(ss)//2])
    assert len(selected) == 12
    return selected


def setup_model(base):
    from model_io import load_model
    from video_policy import PromptCache
    from representations import load_rep
    model, meta = load_model(base)
    model.encode_prompt = PromptCache(model.encode_prompt)
    if not (base/'RUNTIME.json').exists():
        dump(base/'RUNTIME.json', dict(**meta, diagnostic_only=True, sr_measured=False,
             deployment_latency_measured=False))
    reps = {kind:load_rep('prefix_l2', kind, 'cuda') for kind in ('bsf','pca','sae')}
    return model, reps


def captured_input(model, row, native_gate=False):
    from model_io import inputs
    from runtime import adapt_infer
    kw = inputs(row)
    capture = Capture(model)
    full = adapt_infer(model, capture)(**kw)['action'].float().numpy().copy()
    if native_gate:
        native = model.infer_action(**kw)['action'].float().numpy()
        np.testing.assert_array_equal(full, native)
    return full, capture.args


def finish_calibration(base, rows):
    if checked(base):
        return
    qs, receipts, summaries = [], {}, []
    rms = None
    for row in rows:
        folder = base/f'{row["id"]:05d}'
        assert checked(folder)
        assert read(folder/'COMPLETE.json')['input_sha256'] == row['observation_sha256']
        receipts[str(folder/'COMPLETE.json')] = sha(folder/'COMPLETE.json')
        with np.load(folder/'arrays.npz') as data:
            qs.append(data['q'])
            if rms is None:
                rms = data['decoder_rms']
            else:
                np.testing.assert_array_equal(rms, data['decoder_rms'])
        summaries.append(read(folder/'STATE.json'))
    q = np.mean(qs, axis=0)
    assert np.linalg.eigvalsh(q).min() >= -1e-8 * max(1., np.linalg.norm(q))
    save_npz(base/'METRIC.npz', q=q, decoder_rms=rms, per_state_q=np.stack(qs))
    dump(base/'METRIC.json', dict(train_state_ids=[r['id'] for r in rows], test_used=False,
        mode='Uniform direction broadcast to all32 tokens at step1 layer2 (zero based), Full continuation',
        q_scope='Mean training Gram of finite-difference output derivatives; not a cached-suffix Jacobian or strict error bound',
        normalization='Unit channel-RMS decoder directions including representation scale; actual BF16 central projection',
        epsilon_hidden_rms=.01, scale_checks=[.005,.02], check_directions=[0,1,2],
        state_receipts=receipts, states=summaries))
    seal(base, ['METRIC.npz','METRIC.json','RUNTIME.json'])


@torch.inference_mode()
def calibrate():
    base = ROOT/'calibration'/'functional'
    if checked(base):
        return
    base.mkdir(parents=True, exist_ok=True)
    rows = calibration_rows()
    pending = [r for r in rows if not checked(base/f'{r["id"]:05d}')]
    if not pending:
        finish_calibration(base, rows)
        return
    model, reps = setup_model(base)
    directions, rms = decoder_directions(reps['bsf'])
    for row in pending:
        folder = base/f'{row["id"]:05d}'
        folder.mkdir(exist_ok=True)
        full, args = captured_input(model, row, native_gate=True)
        obs = PrefixObserver()
        observed = array(run(model, args, observer=obs))[0]
        np.testing.assert_array_equal(observed, full)
        old = archived('development', row)
        # Do not silently use reference actions from another execution path.
        old_exact = bool(np.array_equal(old['actions'][0], full))
        hidden = obs.entries[1,2][0]
        hidden_rms = float(hidden.float().square().mean().sqrt())
        assert hidden_rms > 0
        derivatives, all_meta = [], []
        for index in range(96):
            part = folder/f'direction_{index:03d}'
            part.mkdir(exist_ok=True)
            if checked(part):
                assert read(part/'COMPLETE.json')['input_sha256'] == row['observation_sha256']
                with np.load(part/'arrays.npz') as data:
                    derivatives.append(data['derivative'])
                all_meta.append(read(part/'DIRECTION.json'))
                continue
            u = directions[index].reshape(1,1,-1)
            responses = []
            steps = (.01,.005,.02) if index < 3 else (.01,)
            for fraction in steps:
                eps = fraction * hidden_rms
                outputs, actual = [], []
                for sign in (1,-1):
                    patch = PrefixObserver(patch=sign*eps*u)
                    value = run(model, args, observer=patch)
                    assert patch.patch_calls == 1
                    outputs.append(value[0,:8].float().clone())
                    actual.append(patch.actual_delta)
                derivative, detail = central_response(outputs[0], outputs[1], actual[0], actual[1], u)
                detail.update(fraction=fraction, planned_central_projection=2*eps,
                    projection_ratio=detail['actual_central_projection']/(2*eps),
                    derivative_norm=float(derivative.square().mean().sqrt()))
                responses.append((derivative.cpu().numpy(), detail))
            central = responses[0][0]
            for derivative, detail in responses[1:]:
                detail['relative_derivative_difference'] = float(np.linalg.norm(derivative-central)/max(np.linalg.norm(central),1e-12))
            detail = dict(direction=index, group=index//3, coordinate=index%3,
                          scales=[v[1] for v in responses])
            save_npz(part/'arrays.npz', derivative=central, decoder_rms=np.array(float(rms[index])))
            dump(part/'DIRECTION.json', detail)
            seal(part, ['arrays.npz','DIRECTION.json'], input_sha256=row['observation_sha256'])
            derivatives.append(central)
            all_meta.append(detail)
            progress('functional', stage='calibrate', state=row['id'], direction=index,
                     directions_total=96, calibration_states=len(rows))
        j = np.stack(derivatives)
        save_npz(folder/'arrays.npz', jacobian=j, q=quadratic_matrix(j), decoder_rms=array(rms))
        dump(folder/'STATE.json', dict(input=row, archived_full_exact=old_exact,
             hidden_rms=hidden_rms, directions=all_meta,
             direction_receipts={str(p/'COMPLETE.json'):sha(p/'COMPLETE.json') for p in folder.glob('direction_*')}))
        seal(folder, ['arrays.npz','STATE.json'], input_sha256=row['observation_sha256'])
        obs.entries.clear()
        del args, hidden, obs
    finish_calibration(base, rows)


@torch.inference_mode()
def collect(group):
    if group == 'test':
        assert checked(ROOT/'fit'/'functional'), 'Freeze functional selection before test'
    metric_folder = ROOT/'calibration'/'functional'
    assert checked(metric_folder)
    rows = records(group)
    base = ROOT/'collected'/'functional'/group
    base.mkdir(parents=True, exist_ok=True)
    pending = [r for r in rows if not checked(state_dir('functional',group,r['id']))]
    if not pending:
        finish_collection(base, rows, group)
        return
    model, reps = setup_model(base)
    directions, rms = decoder_directions(reps['bsf'])
    with np.load(metric_folder/'METRIC.npz') as data:
        np.testing.assert_array_equal(array(rms), data['decoder_rms'])
        q = torch.as_tensor(data['q'], dtype=torch.float32, device='cuda')
    plans = read(DYNAMIC/'SCHEDULES.json')['budgets']
    gated = set()
    force_fresh_episodes = set()
    for row in pending:
        out = state_dir('functional',group,row['id'])
        out.mkdir(exist_ok=True)
        reference, args = captured_input(model, row, native_gate=row['episode_index'] not in gated)
        observer = PrefixObserver()
        observed = array(run(model,args,observer=observer))[0]
        np.testing.assert_array_equal(observed,reference)
        old = archived(group,row)
        g50_observer = PrefixObserver()
        g50 = array(run(model,args,mask=plans['50']['mask'],observer=g50_observer))[0]
        for key in observer.entries:
            for a,b in zip(observer.entries[key],g50_observer.entries[key]):
                assert torch.equal(a,b), 'G50 changed common prefix'
        fresh = {0:reference,50:g50}
        reuse = (np.array_equal(reference,old['actions'][0]) and np.array_equal(g50,old['actions'][2])
                 and row['episode_index'] not in force_fresh_episodes)
        if row['episode_index'] not in gated:
            for budget in (25,75):
                gate_observer = PrefixObserver()
                fresh[budget] = array(run(model,args,plans[str(budget)]['mask'],gate_observer))[0]
                for key in observer.entries:
                    assert all(torch.equal(a,b) for a,b in zip(observer.entries[key],gate_observer.entries[key]))
                if not np.array_equal(fresh[budget],old['actions'][list(BUDGETS).index(budget)]):
                    reuse = False
                    force_fresh_episodes.add(row['episode_index'])
                gate_observer.entries.clear()
        if reuse:
            actions = old['actions']
        else:
            # Backend mismatch changes all labels coherently, never only Full.
            actions = []
            for budget in BUDGETS:
                if budget in fresh:
                    actions.append(fresh[budget])
                else:
                    ob = PrefixObserver()
                    value = array(run(model,args,plans[str(budget)]['mask'],ob))[0]
                    for key in observer.entries:
                        assert all(torch.equal(a,b) for a,b in zip(observer.entries[key],ob.entries[key]))
                    actions.append(value)
                    ob.entries.clear()
            actions = np.stack(actions)
        probe = observer.probe()
        # Repeated A-B-A catches cache state leaking across calls.
        gates = ['Full observer exact', 'G50 prefix exact', 'Full/G50 archived equality checked']
        if row['episode_index'] not in gated:
            np.testing.assert_array_equal(array(run(model,args))[0],reference)
            np.testing.assert_array_equal(array(run(model,args,plans['50']['mask']))[0],g50)
            gates.append('A-B-A cache replay exact')
            gates.append('G25/G75 archived equality and prefix checked for episode')
        torch.cuda.synchronize()
        start = time.perf_counter()
        hidden = torch.stack([observer.entries[t,2][0][0] for t in (0,1)])
        codes = {kind:rep.codes(hidden) for kind,rep in reps.items()}
        features = drift_features(probe, codes, rms, q)
        torch.cuda.synchronize()
        feature_ms = (time.perf_counter()-start)*1000
        reconstruction = {}
        for kind,rep in reps.items():
            reconstructed = rep.reconstruction(hidden)
            error = (reconstructed-hidden).square().mean((-1,-2))
            denom = (hidden-rep.mean).square().mean((-1,-2)).clamp_min(1e-12)
            reconstruction[kind] = array(torch.stack([error/denom,(codes[kind]!=0).float().sum(-1).mean(-1)],-1))
        arrays = dict(actions=actions,reference=reference,probe19=array(probe),
                      proprio=old['proprio'],budgets=np.array(BUDGETS),
                      diagnostic_feature_ms=np.array(feature_ms))
        arrays['feature_proprio'] = old['proprio'].reshape(-1)
        arrays.update({f'codes_{k}':array(v) for k,v in codes.items()})
        arrays.update({k:array(v) for k,v in features.items()})
        arrays.update({f'reconstruction_{k}':v for k,v in reconstruction.items()})
        assert all(np.isfinite(v).all() for v in arrays.values())
        save_npz(out/'arrays.npz',**arrays)
        dump(out/'STATE.json',dict(input=row,gates=gates,archived_labels_reused=bool(reuse),
             feature_scope='First two steps layer2 only; probe first two steps layers0..2; no future labels in features',
             token_metric_scope='qfull/qdiag use uniform pooled drift; qtoken_proxy ignores cross-token interactions',
             dictionary_shift='Dictionary fitted to step0; reconstruction_relative_mse and active coordinates reported for bothsteps',
             metric_sha256=sha(metric_folder/'COMPLETE.json')))
        seal(out,['arrays.npz','STATE.json'],input_sha256=row['observation_sha256'])
        progress('functional',stage='collect',group=group,state=row['id'],total=len(rows),task=row['task_index'])
        observer.entries.clear()
        g50_observer.entries.clear()
        gated.add(row['episode_index'])
        del args, hidden, codes, features, observer, g50_observer
    finish_collection(base,rows,group)


def finish_collection(base, rows, group):
    if checked(base):
        return
    receipts = {}
    for row in rows:
        folder = state_dir('functional',group,row['id'])
        assert checked(folder)
        assert read(folder/'COMPLETE.json')['input_sha256'] == row['observation_sha256']
        receipts[str(folder/'COMPLETE.json')] = sha(folder/'COMPLETE.json')
    dump(base/'COLLECTION.json',dict(states=len(rows),state_receipts=receipts))
    seal(base,['RUNTIME.json','COLLECTION.json'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['calibrate','development','test'])
    args = parser.parse_args()
    calibrate() if args.stage == 'calibrate' else collect(args.stage)
