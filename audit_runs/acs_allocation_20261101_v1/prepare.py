"""Predeclare the finite allocation-mechanism screen before any model inference."""
from experiment_io import ROOT, read, write


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    protocol = dict(
        purpose='Separate layer-budget allocation, joint step coverage, integration weighting, and cache arithmetic effects.',
        authorization='User: 可以，去探索一下 — investigate why the present ACS allocation is not best at the same total compute.',
        primary_layer_calls=138, secondary_layer_calls=124,
        calibration='Only the frozen36 calibration-state mean residual-cosine table. No evaluation action/RMSE/SR is used to construct masks.',
        factorial=dict(quota=['fixed original layer counts', 'free allocation under same total calls'],
            objective=['unweighted anchored cosine', 'target-step abs(delta_sigma) weighted anchored cosine'],
            solver='Exact pattern MILP for all four cells, same common prefix and nonempty-step constraints; certificates are numerical proxy optimality only.'),
        old_acs='Original greedy step-coverage repair is a separate reference, not substituted for the exact fixed/plain factorial cell.',
        terminal_anchor='Same total calls, plain objective, free layer allocation, terminal step all30 fresh, all other protections unchanged.',
        strong_controls=['exchange1:138', 'restore1:139', 'Global50:165', 'terminal_plain_b138:138'],
        precision_controls='G50/G60/exchange1 and all four138-call factorial masks repeated with float32 cache deltas; fresh network outputs and reference sampler remain BF16.',
        protected_positions='step0 all30, step1 first3, and at least one fresh layer per denoising step.',
        cohort='24 new observations:12 seen tasks x2 distinct episode offsets37/137, fixed one-third/two-thirds stride8 frame selection. Two historical states are reproduction gates only.',
        historical_input_exclusion='Checked prior experiment input manifests, not a claim that observations were unseen during pretrained-model training.',
        quality_metrics=['Normalized executed-first8 x14 action RMSE vs same-input native Full', 'all32 RMSE', 'task means and paired differences', 'P90/P95/max descriptive only'],
        required_gates=['Source and input hashes', 'Both historical Full/G50/G60 actions match exactly',
            'Every new captured Full matches native Full', 'All-fresh FP32delta matches native Full',
            '300 actual observer events and exact fresh-call counts per candidate',
            'Initial action noise unchanged', 'BF16 G50 exact replay after full sweep'],
        primary_comparisons=['free/plain vs fixed/plain', 'fixed/weighted vs fixed/plain',
            'free/weighted vs free/plain', 'free/weighted vs fixed/weighted',
            'exact fixed/plain vs original greedy ACS', 'All138-call mechanisms vs exchange1',
            'Each precision control vs its identical BF16 mask'],
        screening_interpretation='A developmental mechanism screen;24 observations do not establish closed-loop SR, generalization, or a stable tail distribution.',
        progression='Prioritize a mechanism only if it improves on exchange1 or the simple terminal anchor; gains only over unmodified G60 are insufficient. Subsequent blind validation and real latency/SR required.',
        descriptive_progression_reference='Roughly10% lower task-mean first8 RMSE vs exchange1 with improvements across tasks is interesting, not a significance test or sufficient deployment criterion.',
        training=False, closed_loop_rollout=False, production_changes=False,
        deployment_latency_measured=False, gpu_workers=1, max_running_seconds=7200,
        automatic_platform_retries=0, resume='Per-state exact hashes; no partial state is counted complete.')
    write(ROOT / 'PROTOCOL.json', protocol)
    old = ROOT.parent / 'cache_cliff_20261029_v1'
    plan = dict(read(old / 'jobs/plan.json'))
    plan.update(name='fastwam-acs-allocation-20261101-v1',
        command=f'timeout --signal=TERM --kill-after=60s 7200 bash {ROOT}/worker.sh',
        max_running_seconds=7200, retries=0, authorization=protocol['authorization'],
        scope='One GPU,24 new same-task observations x23 predeclared arms,2 historical reproduction gates; offline actions only, no training or rollout.')
    write(ROOT / 'jobs/plan.json', plan)
    write(ROOT / 'jobs/RESOURCE_TEMPLATE.json', read(old / 'jobs/RESOURCE_TEMPLATE.json'))
    print('PROTOCOL_AND_FINITE_PLAN_PREPARED')


if __name__ == '__main__':
    main()
