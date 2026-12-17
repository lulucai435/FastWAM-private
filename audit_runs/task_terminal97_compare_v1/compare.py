"""Calibrate identical-constraint shared/task ACS masks and compare on held-out demonstrations."""
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
FRONTIER = AUDIT/'corrected_budget_frontier_20261108_v1/run_experiment.py'
REFERENCE = AUDIT/'full_trajectory_similarity_20261121_v1/SCHEDULES.json'
VERIFIED = AUDIT/'task_terminal97_all50_20261125_v1'


def load_runtime():
    spec = importlib.util.spec_from_file_location('frontier_runtime',FRONTIER)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.import_runtime()
    return runtime


def checked_rows(rt, split):
    # The original 500-episode buckets straddled official tasks. Retain only the
    # names from that pilot. Take both membership and decoded rows from the
    # replacement cohort, verified against native RoboTwin task instructions.
    tasks = sorted(rt.read(ROOT/'COHORT.json')['task_map'])
    manifests = [VERIFIED/'inputs'/split/task/'INPUTS.json' for task in tasks]
    if not all(path.is_file() for path in manifests):
        print('WAITING_FOR_CORRECTED_NATIVE_TASK_INPUTS',split,flush=True)
        while not all(path.is_file() for path in manifests):
            time.sleep(15)
    correct = rt.read(VERIFIED/'COHORT.json')
    rows = [row for path in manifests for row in rt.read(path)]
    expected = {(r['task'],r['episode_index'],f)
                for r in correct['episodes'] if r['split']==split and r['task'] in tasks for f in r['frames']}
    assert len(rows)==len(expected)
    assert {(r['task'],r['episode_index'],r['frame_index']) for r in rows}==expected
    assert all(row['split']==split and rt.sha(row['file'])==row['observation_sha256'] for row in rows)
    assert all(sum(r['task']==task for r in rows)==(24 if split=='calibration' else 18) for task in tasks)
    return rows


class ResidualCosine:
    def __init__(self, torch):
        self.torch = torch
        self.reset()

    def reset(self):
        self.residuals = [[] for _ in range(30)]
        self.count = 0

    def __call__(self,t,l,before,after,residual,skip):
        assert not skip and (t,l)==divmod(self.count,30)
        self.count += 1
        self.residuals[l].append(residual.detach().float().flatten())

    def finish(self):
        assert self.count==300
        torch = self.torch
        x = torch.stack([torch.stack(layer) for layer in self.residuals])
        norms = torch.linalg.vector_norm(x,dim=-1)
        x = x/norms.clamp_min(1e-8).unsqueeze(-1)
        sims = x@x.transpose(1,2)
        low = norms<1e-8
        sims = sims.masked_fill(low.unsqueeze(-1)|low.unsqueeze(1),0.)
        sims = sims.masked_fill(low.unsqueeze(-1)&low.unsqueeze(1),1.)
        result = sims.clamp(-1,1).cpu().numpy()
        self.reset()
        assert result.shape==(30,10,10) and np.isfinite(result).all()
        return result


def state_receipt(rt, where, row, data):
    if not where.is_file():
        return False
    receipt = rt.read(where)
    assert receipt['input_sha256']==row['observation_sha256']
    assert receipt['output_sha256']==rt.sha(data)
    return True


def calibration(rt, model, records):
    out = ROOT/'calibration'
    out.mkdir(exist_ok=True)
    obs = ResidualCosine(rt.torch)
    full = rt.ActionLoop(model,observer=obs)
    capture = rt.Capture(model)
    capture.loop = full
    infer = rt.adapt_infer(model,capture)
    grouped = defaultdict(lambda:defaultdict(list))
    for index, row in enumerate(records,1):
        key = f"ep{row['episode_index']:06d}_f{row['frame_index']:04d}"
        data, receipt = out/f'{key}.npz', out/f'{key}.json'
        if not state_receipt(rt,receipt,row,data):
            reference = rt.array(infer(**rt.stage(rt.load_cpu(row)))['action'])
            sims = obs.finish()
            if index==1:
                native = rt.array(rt.ActionLoop(model)(*capture.args))
                np.testing.assert_array_equal(reference,native)
                rt.dump(ROOT/'TRACE_VALIDATION.json',dict(observer_matches_native_action_exactly=True))
            rt.save_arrays(data,dict(cosine=sims))
            rt.dump(receipt,dict(input_sha256=row['observation_sha256'],output_sha256=rt.sha(data)))
            print('CALIBRATED',index,len(records),row['task'],key,flush=True)
        with np.load(data,allow_pickle=False) as values:
            grouped[row['task']][row['episode_index']].append(values['cosine'])
    assert (ROOT/'TRACE_VALIDATION.json').is_file()
    return {task:{ep:np.mean(values,axis=0,dtype=np.float64) for ep, values in episodes.items()}
            for task,episodes in grouped.items()}


def schedules(rt, grouped):
    sys.path.insert(0,str(AUDIT/'acs_allocation_20261101_v1'))
    from schedule_solver import solve_schedule
    path = ROOT/'SCHEDULES.json'
    if path.exists():
        results = rt.read(path)
        assert set(results['by_task'])==set(grouped)
        return results
    full_source = {s['name']:s['mask'] for s in rt.read(REFERENCE)['arms']}
    means = {task:np.mean(list(values.values()),axis=0) for task,values in grouped.items()}
    assert len(means)==16 and all(len(grouped[t])==8 for t in means)
    equal_tasks = sorted(means)[::2]
    equal_sample_episodes = {t:next(iter(grouped[t])) for t in equal_tasks}
    def solve(label, value):
        print('SOLVING',label,flush=True)
        return solve_schedule(value,total_calls=97,prefix_layers=3,require_step_coverage=True,
                              terminal_anchor=True,require_optimal=True,time_limit_seconds=300.)
    results = dict(by_task={t:solve(t,v) for t,v in means.items()},
                   shared_new=solve('shared_new',np.mean(list(means.values()),axis=0)),
                   shared_equal_sample=solve('shared_equal_sample',np.mean(
                       [grouped[t][ep] for t,ep in equal_sample_episodes.items()],axis=0)),
                   equal_sample_episodes=equal_sample_episodes,
                   shared_frozen=dict(mask=full_source['terminal_plain_b97']),
                   global165=dict(mask=full_source['global50']))
    rt.dump(path,results)
    return results


def validation(rt, model, records, specs):
    out = ROOT/'validation'
    out.mkdir(exist_ok=True)
    capture = rt.Capture(model)
    infer = rt.adapt_infer(model,capture)
    rows = []
    for index,r in enumerate(records,1):
        key = f"ep{r['episode_index']:06d}_f{r['frame_index']:04d}"
        metrics = out/f'{key}.json'
        if metrics.exists():
            result = rt.read(metrics)
            assert result['input_sha256']==r['observation_sha256']
            assert result['schedules_sha256']==rt.sha(ROOT/'SCHEDULES.json')
        else:
            reference = rt.array(infer(**rt.stage(rt.load_cpu(r)))['action'])
            errors = {}
            arms = {k:specs[k]['mask'] for k in ('shared_frozen','shared_new','shared_equal_sample','global165')}
            arms['task97'] = specs['by_task'][r['task']]['mask']
            for name,mask in arms.items():
                assert np.count_nonzero(~np.array(mask,dtype=bool))==(165 if name=='global165' else 97)
                action = rt.array(rt.ActionLoop(model,mask=mask,compiled=False)(*capture.args))
                errors[name] = rt.errors(action,reference)
            result = dict(task=r['task'],episode=r['episode_index'],frame=r['frame_index'],
                          input_sha256=r['observation_sha256'],errors=errors,schedules_sha256=rt.sha(ROOT/'SCHEDULES.json'))
            rt.dump(metrics,result)
            print('VALIDATED',index,len(records),r['task'],key,flush=True)
        rows.append(result)
    return rows


def report(rt, rows):
    by_task = {}
    for task in sorted({r['task'] for r in rows}):
        selected = [r for r in rows if r['task']==task]
        assert len(selected)==18
        by_task[task] = {arm:rt.distribution([r['errors'][arm]['rmse8'] for r in selected])
                         for arm in selected[0]['errors']}
    rt.dump(ROOT/'RESULTS.json',dict(states=len(rows),metric='normalized executed first 8 actions RMSE',by_task=by_task))
    arms = ('shared_frozen','shared_new','shared_equal_sample','task97','global165')
    lines = ['# 任务专属 terminal97 表离线比较','',
             '16 个任务、384 个标定状态和 288 个验证状态。指标是相对于同输入 Full300 的归一化前 8 个动作 RMSE。',
             '', '| 任务 | 冻结共享97 | 新共享97 | 等样本共享97 | 专属97 | global165 |',
             '|---|---:|---:|---:|---:|---:|']
    for task, values in by_task.items():
        lines.append(f"| {task} | " + ' | '.join(f"{values[a]['mean']:.5f}" for a in arms)+' |')
    means = [np.mean([x[a]['mean'] for x in by_task.values()]) for a in arms]
    lines.append('| 任务等权平均 | '+' | '.join(f'{m:.5f}' for m in means)+' |')
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


def main():
    rt = load_runtime()
    for path,digest in rt.read(ROOT/'MANIFEST.json')['files'].items():
        assert rt.sha(path)==digest,path
    runtime = ROOT/'runtime'
    runtime.mkdir(exist_ok=True)
    calib_rows = checked_rows(rt,'calibration')
    validation_rows = checked_rows(rt,'validation')
    assert {r['episode_index'] for r in calib_rows}.isdisjoint(r['episode_index'] for r in validation_rows)
    identity = dict(native_cohort_sha256=rt.sha(VERIFIED/'COHORT.json'),
                    splits={split:[[r['task'],r['episode_index'],r['frame_index'],r['observation_sha256']] for r in rows]
                            for split,rows in [('calibration',calib_rows),('validation',validation_rows)]})
    identity_path = ROOT/'EFFECTIVE_INPUTS.json'
    if identity_path.exists():
        assert rt.read(identity_path)==identity, 'The verified inputs changed'
    else:
        assert not (ROOT/'SCHEDULES.json').exists(), 'Old masks have no verified task provenance'
        rt.dump(identity_path,identity)
    model, metadata = rt.load_model(runtime)
    rt.dump(runtime/'RUNTIME.json',metadata)
    with rt.torch.inference_mode():
        similarity = calibration(rt,model,calib_rows)
        specs = schedules(rt,similarity)
        rows = validation(rt,model,validation_rows,specs)
    report(rt,rows)
    rt.dump(ROOT/'COMPLETE.json',dict(calibrated=len(calib_rows),validated=len(rows)))


if __name__=='__main__':
    main()
