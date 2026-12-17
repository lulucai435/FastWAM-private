"""Prepare authorized two-lane exploratory experiment without submitting."""
from trial import *


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Already sealed'
    protocol = dict(
        objective='Test whether prefix control representations and function-weighted drift predict the value of extra action computation.',
        authorization='User: 提交啊',
        lanes=dict(readout='Frozen BSF/SAE/PCA prefix representations; token segments, semantic readouts and cross-layer disagreement; budget error/gain regression.',
                   functional='Train-only finite-difference action sensitivity in BSF decoder directions; observed first/second step layer3 feature drift; mean-Q and diagonal/unweighted controls.'),
        data=dict(source=str(PILOT), train_states=253, validation_states=142, test_states=142,
                  task_count=12, episode_offsets=dict(train=20, validation=240, test=400),
                  reused_test=True, scope='Exploratory reused data, not new blind validation or heldout tasks'),
        budgets=list(BUDGETS), calls=list(CALLS), primary_mean_call_targets=[192,232], diagnostic_target=165,
        reference='Same-input same-initial-noise eager BF16 Full, first8 normalized actions x14dimensions; model fidelity not GT error or success.',
        decision_prefix='Step1 all30 layers + step2 first3 layers. No later or Full reference outputs in online features.',
        selection='Representations already frozen on original train; new models fit train; validation chooses hyperparameters and penalty before test processing. Test has been previously explored.',
        functional_calibration='12 predetermined training states, one per task; all32 BSF groups x3coordinates; central +/-1% hiddenRMS perturbations, actual BF16 input projection recorded.',
        interpretation='Q is a local Full-suffix metric for uniform-token decoder-direction perturbations; pooled drift matches it, tokenwise quadratic is an approximation. Early drift is not identical to future caching error.',
        controls=['fixed Full/G25/G50/G75','probe19','proprio','PCA','SAE','BSF pooled and segmented','same budget histogram random permutation','offline oracle'],
        limitations=['No new closed-loop SR or deployed latency','No semantic labels for contact/successful grasp/recovery','No assumption that more computation lowers every state error','Full/G50 gain equals E50; renaming risk is not novelty'],
        runtime='Per-state and calibration-state durable receipts; verify manifest and resume identity; separate attempts; finite outer timeout; no automatic create retry.')
    dump(ROOT/'PROTOCOL.json', protocol)
    original = read(ROOT.parent/'budget_indicators_20261028_v1/jobs/world/plan.json')
    for lane, seconds in [('readout',14400),('functional',28800)]:
        plan = dict(original)
        plan.update(name=f'fastwam-control-value-{lane}-20261029-v1',
                    command=f'timeout --signal=TERM --kill-after=60s {seconds} bash {ROOT}/worker.sh {lane}',
                    max_running_seconds=seconds, authorization='User: 提交啊',
                    scope=protocol['lanes'][lane]+'; exploratory reused12tasks; no SR.')
        dump(ROOT/'jobs'/lane/'plan.json', plan)
    rows = records('development')
    test = records('test')
    assert len([r for r in rows if r['split']=='train'])==253
    split_episodes = {s:{r['episode_index'] for r in rows+test if r['split']==s} for s in ('train','validation','test')}
    assert not split_episodes['train']&split_episodes['validation']
    assert not split_episodes['train']&split_episodes['test']
    assert not split_episodes['validation']&split_episodes['test']
    dump(ROOT/'DATA_REUSE_AUDIT.json',dict(exploratory=True,not_fresh_blind_test=True,
         episodes={s:sorted(v) for s,v in split_episodes.items()}, parent_inputs={g:str(PILOT/'jobs'/g/'inputs/INPUTS.json') for g in ('development','test')}))
    print('PREPARED_TWO_LANES')


if __name__=='__main__':
    main()
