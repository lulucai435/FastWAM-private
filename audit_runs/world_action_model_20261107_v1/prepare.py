"""Freeze the already specified eight development inputs; never read errors."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
DESIGN = AUDITS/'world_action_refresh_20261107_review_v1/NEXT_SMALL_EXPERIMENT.json'
DATA = AUDITS/'dynamic_budget_value_20261103_v1/development_dataset/DATASET.json'
SOURCE_SCHEDULE = AUDITS/'dynamic_budget_value_20261103_v1/SCHEDULES.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Already sealed'
    assert not (ROOT/'COHORT.json').exists(), 'Do not overwrite frozen cohort'
    design=json.loads(DESIGN.read_text()); dataset=json.loads(DATA.read_text())
    assert sha(DATA)==design['metadata_sha256']
    lookup={r['state_id']:r for r in dataset['states']}
    inputs=ROOT/'inputs'; inputs.mkdir(exist_ok=True)
    states=[]
    for planned in design['cohort']:
        state=dict(lookup[planned['state_id']])
        for key in ('id','task_name','task_index','episode_index','frame_index','file'):
            assert state[key]==planned[key],key
        assert state['split']=='train' and state['previously_used_in_acceleration_development']
        original=Path(state['file'])
        assert sha(original)==state['observation_sha256']
        target=inputs/f"state_{state['id']:05d}.npz"
        shutil.copyfile(original,target)
        assert sha(target)==state['observation_sha256']
        state.update(original_file=str(original),file=str(target),evaluation_role='mechanism_screen_exposed_development')
        states.append(state)
    assert len(states)==len({s['task_name'] for s in states})==8
    write(ROOT/'COHORT.json',dict(states=states,selection=design['cohort_selection'],
        development_only=True,new_blind_test=False,source_sha256={str(DESIGN):sha(DESIGN),str(DATA):sha(DATA)}))
    schedules=json.loads(SOURCE_SCHEDULE.read_text())
    arms=[r for r in schedules['arms'] if r['name'] in ('global50','exchange1')]
    assert len(arms)==2 and {r['calls'] for r in arms}=={165,138}
    write(ROOT/'SCHEDULES.json',dict(arms=arms,source=str(SOURCE_SCHEDULE),source_sha256=sha(SOURCE_SCHEDULE),
        new_schedules_fitted=False))
    protocol=dict(schema_version=1,objective='Whole-model error and latency feasibility screen for actual world-read caching',
        scope='Eight fixed exposed development observations, no new predictor and no simulator SR',
        baseline_scope='no_mask_full only removes the all-True mixed action/world self-attention mask. Context cross-attention follows the unchanged native path; not a claim of globally optimal exact implementation.',
        arms=['native_full','no_mask_full','worldcache2_terminal','worldcache4_terminal','global50','exchange138'],
        gate_arm='fresh_split',
        refresh_steps={'worldcache2_terminal':[0,2,4,6,8,9],'worldcache4_terminal':[0,4,8,9]},
        terminal_anchor='Final step9 remains fresh in every layer; differs from earlier synthetic microbenchmark',
        expected_counts={'worldcache2_terminal':{'block':300,'world':180,'action':300,'world_cache_hit':120},
                         'worldcache4_terminal':{'block':300,'world':120,'action':300,'world_cache_hit':180}},
        numeric_gate=dict(rmse32_max=.02,max_abs_max=.25,
            scope='Inherited eager/compiled backend and mathematically equivalent implementation gates; not an approval threshold for approximate cache quality'),
        timing=dict(rounds=7,warmup=2,action_repeats=3,arm_order='Seeded interleaving across rounds, record realized order',
            action='Compiled action-step functions captured as whole action-loop CUDA Graph, including graph input copies',
            whole='Decoded CPU observation staging + native infer_action upstream (video/context prefill) + compiled graph action + CPU action return',
            excludes='Disk NPZ decoding, model loading, initial compilation/capture and simulator',
            upstream_compiled=False,prompt_cache='No extra prompt cache introduced'),
        quality=dict(reference='Same-state same-noise compiled+CUDA Graph native_full',
            outputs=['RMSE first8 actions','RMSE all32 actions','maximum absolute action deviation','native eager/compiled numeric floor']),
        checks=['Every action mask entry must be visible before no-mask paths',
                'Native input buffers immutable after candidates',
                'World caches reset each planning invocation',
                'Actual eager branch counters match refresh positions',
                'CUDA Graph output matches same compiled loop before capture',
                'No new graph capture during steady-state timing'],
        resource=dict(gpus=1,cpu=8,memory_gib=128,max_running_seconds=10800,platform_retries=0),
        decision='Only expand if world cache retains useful action-loop/whole-wall gains versus no-mask full and a plausible quality/time tradeoff relative to same-device global50/exchange. No novelty or SR claim from eight states.',
        predeclared_design_sha256=sha(DESIGN))
    write(ROOT/'PROTOCOL.json',protocol)
    plan=json.loads((AUDITS/'world_action_refresh_20261105_v1/plan.json').read_text())
    plan.update(name='fastwam-world-action-model-20261107-v1',
        command=f'timeout --signal=TERM --kill-after=60s 10800 bash {ROOT}/worker.sh attempt1',
        max_running_seconds=10800,scope=protocol['scope'],
        authorization='User explicitly requested 提交任务 after the eight-real-state whole-model error/latency screen was proposed.')
    write(ROOT/'plan.json',plan)
    print('PREPARED',len(states),'states; 6 comparison arms + fresh-split gate')


if __name__=='__main__':
    main()
