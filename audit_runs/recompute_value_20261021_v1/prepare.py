import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
PREVIOUS=ROOT.parent/'world_read_diagnostic_20261020_v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')


def main():
    assert not (ROOT/'manifest.json').exists(),'Already sealed; do not mutate a running revision'
    states=json.loads((BASE/'INPUTS.json').read_text())['states']
    states=[s for s in states if s['episode_rank'] in (0,1)]
    for s in states:assert sha(Path(s['file']))==s['observation_sha256']
    dev=[0,1,3,4,6,7,9,10];held=[2,5,8,11]
    assert not set(dev)&set(held) and set(dev+held)==set(range(12))
    assert [sum(s['task_index'] in dev and s['episode_rank']==e for s in states) for e in (0,1)]==[24,24]
    assert sum(s['task_index'] in held for s in states)==24
    dump(ROOT/'inputs.json',dict(states=states))
    dump(ROOT/'config.json',dict(development_tasks=dev,heldout_tasks=held,
        layers=[4,9,14,19,24,29],steps=[3,6,9],ages=[1,2,4],
        train_states=24,validation_states=24,heldout_states=24,
        single_labels=3456,age_zero_controls=1296,combined_trajectories=144,
        primary_target='log(max(final action RMSE against native,1e-8))',
        residual_oracle_metrics=['cosine_loss','relative_L2','absolute_RMSE','norm_ratio'],
        groups=['A','B','C','C_shuffled','oracle_cosine','oracle_strong'],
        model='Equal-width random-feature ridge; 3 seeds, 64 nonlinear features plus intercept per seed',
        penalties=[.001,.01,.1,1.],seeds=[17,31,53],
        combined_policy='Sequential threshold decisions: exactly 3 of 6 candidate layers at each of steps 3/6/9; age 1; train-median thresholds',
        limitations=['Historical inputs: prior pilot contains all 12 tasks; not a pristine blind test',
          'Held-out means excluded from new predictor fitting and hyperparameter selection',
          'Main FastWAM checkpoint frozen; predictors are fitted, not training-free',
          'No Global50 comparison or reuse of its all-task fitted schedule',
          'No SR, optimized runtime or latency claim; combined policies skip only 9/300 whole-layer calls',
          'Negative results concern these features and probes, not impossibility of any world-aware method']))
    worker=(PREVIOUS/'worker.sh').read_text().replace(str(PREVIOUS),str(ROOT))
    worker=worker.replace('test_probe.py','test_experiment.py').replace('run_diagnostic.py','run_experiment.py')
    worker=worker.replace('AUDIT_ID="diagnostic_', 'AUDIT_ID="value_')
    (ROOT/'worker.sh').write_text(worker)
    plan=json.loads((PREVIOUS/'submission_plan.json').read_text())
    plan.update(name='fastwam-recompute-value-20261021-v1',command=f'timeout --signal=TERM --kill-after=60s 10800 bash {ROOT}/worker.sh',
                authorization='ok，做吧,你跑实验')
    dump(ROOT/'submission_plan.json',plan)
    files=['features.py','value_runtime.py','predictors.py','run_experiment.py','test_experiment.py',
           'prepare.py','submit.py','worker.sh','config.json','inputs.json','README.md','submission_plan.json','prior_pilot.json']
    names=['model_io.py','protocol.py','legacy_runtime.py','source_manifest.json','experiment_manifest.json',
           'BASE_EXECUTION_MANIFEST.json','INPUTS.json']
    dump(ROOT/'manifest.json',dict(files={n:sha(ROOT/n) for n in files},base_root=str(BASE),
         base_files={n:sha(BASE/n) for n in names}))
    print('SEALED',ROOT)


if __name__=='__main__':main()
