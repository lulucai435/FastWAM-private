"""Freeze the finite dynamic-value protocol and its single-worker resource plan."""
from experiment_io import ROOT, read, write


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    schedules = read(ROOT / 'SCHEDULES.json')
    protocol = dict(
        purpose='Test whether decision-time WAM conditioning features predict the benefit of extra action computation on held-out task families.',
        authorization='User explicitly approved: ok，做吧 — execute the minimal dynamic-budget validation.',
        model_training='Frozen FastWAM parameters; only small CPU ridge selectors are fitted.',
        phases=['development collection including reproduction gates', 'fit on train and freeze validation choices',
                'test_unseen collection with frozen selector decisions and real suffix execution', 'held-out evaluation'],
        test_split_aliases=['test', 'test_unseen'],
        test_identity='Held-out task status is verified from audited task identities, not inferred from a split label.',
        candidates=schedules['policy_groups'], reference_candidate='global50',
        diagnostic_calls=[166, 300], primary_mean_call_target=138, secondary_mean_call_target=150,
        strict_per_request_policy_call_limit=165,
        average_budget='Cost penalties calibrated on validation only. This is a requested average operating point, not a hard guarantee under unseen-task shift. Report actual test calls and violations; never retune on test labels.',
        online_execution='Exactly33 fresh prefix calls followed by the chosen suffix. Test decisions use only frozen features and fitted parameters, before counterfactual error calculations. Selected outputs and call counts must match independently executed fixed masks.',
        online_features=dict(input='14 normalized proprio dimensions',
            prefix_control='19 prefix drift statistics and8 step0 coarse-action temporal-motion statistics',
            world='960 deterministic compressed current conditioning K/V statistics at layers2/14/29; these are not predicted future observations',
            cutoff='After step0 all30 layers and step1 layers0..2; no later action output or Full reference enters selector features'),
        motion_baseline='Low normalized coarse joint temporal motion can request extra compute. This is not a reproduction of physical end-effector displacement gating or the full RealtimeWAM system.',
        predictor_target='Signed first8 action-RMSE improvement relative to original G50 for each candidate; more calls are not assumed to improve each state.',
        fitting='Train-only normalization and task-group cross-validation for a small ridge alpha grid; validation alone selects one representative per cost and calibrates cost penalties. All selectors share the same frozen three-arm bank.',
        controls=['best frozen single static', 'validation-frozen state-blind mixture',
            'simple coarse-motion gate', 'input-only shared ridge', 'input+prefix shared ridge',
            'input+prefix+world shared ridge', 'global same-histogram random allocation',
            'within-task same-histogram random allocation',
            'retrospective static/mixture and exact oracle separately labeled non-deployable diagnostics'],
        input_selection='Deterministic task/episode/frame selection using availability and source identity, never quality/SR labels.',
        task_identity='Use audited real task families; historical500-episode blocks are not valid task labels. Preserve legacy metadata only for archive identity.',
        heldout_scope='Tasks excluded from the scheduling calibration and selector development cohorts; no claim of exclusion from pretrained-model training.',
        metrics=['same-input native Full executed-first8 normalized action RMSE', 'all32 auxiliary RMSE',
                 'actual fresh layer calls and budget drift', 'paired task/episode-clustered comparisons',
                 'descriptive tails only', 'diagnostic feature and CPU selector overhead'],
        limitations=['Small exploratory task-holdout study; does not establish robust tail safety.',
                     'Diagnostic eager timings do not establish compiled deployment speedup.',
                     'Offline action fidelity does not establish closed-loop success-rate gains.',
                     'Existing method and feature choices were informed by earlier development experiments.'],
        progression='Consider compiled latency and independent paired closed-loop validation only if the frozen world-aware policy improves over the strong static and matched-budget controls without unacceptable cost drift.',
        gpu_workers=1, max_running_seconds=7200, automatic_platform_retries=0,
        closed_loop_rollout=False, production_changes=False,
        runtime_gates=['sealed inputs/source/model identities', 'historical Full/G50/G60 exact actions',
            'native and captured Full exact', 'prefix/suffix equals independent fixed-mask execution',
            'exact33 prefix and actual total/per-step fresh-call counts',
            'initial noise and reusable prefix unchanged', 'frozen selector identity before test',
            'actual chosen suffix matches fixed candidate and recorded calls'])
    write(ROOT / 'PROTOCOL.json', protocol)
    previous = ROOT.parent / 'acs_allocation_20261101_v1'
    plan = dict(read(previous / 'jobs/plan.json'))
    plan.update(name='fastwam-dynamic-budget-value-20261103-v1',
        command=f'timeout --signal=TERM --kill-after=60s 7200 bash {ROOT}/worker.sh',
        max_running_seconds=7200, retries=0, authorization=protocol['authorization'],
        scope='One GPU; frozen-model offline paired actions and causal prefix features, small CPU selector fit, held-out-task dynamic-suffix verification; no closed-loop rollout.')
    write(ROOT / 'jobs/plan.json', plan)
    write(ROOT / 'jobs/RESOURCE_TEMPLATE.json', read(previous / 'jobs/RESOURCE_TEMPLATE.json'))
    print('FINITE_PROTOCOL_PREPARED', flush=True)


if __name__ == '__main__':
    main()
