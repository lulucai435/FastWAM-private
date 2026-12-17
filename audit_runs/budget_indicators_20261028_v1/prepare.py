"""Prepare three finite jobs and a fresh episode split before any new results."""
from experiment import *

def evenly(frames,cap):
    return list(frames) if len(frames)<=cap else [frames[round(i*(len(frames)-1)/(cap-1))] for i in range(cap)]

def main():
    assert not (ROOT/'MANIFEST.json').exists()
    old=read(PILOT/'COHORT.json');episodes=[dict(e) for e in old['episodes'] if e['split']!='test']
    blocks={e['task_block']:e['task_index'] for e in episodes}
    requested={b*500+460:(b,t) for b,t in blocks.items()}
    used={e['episode_index'] for p in [PILOT,DYNAMIC] for e in read(p/'COHORT.json')['episodes']}
    assert not set(requested)&used
    for line in (DATA/'meta/episodes.jsonl').read_text().splitlines():
        e=json.loads(line);eid=e['episode_index']
        if eid not in requested:continue
        block,task=requested[eid]
        episodes.append(dict(task_index=task,task_block=block,episode_index=eid,episode_length=e['length'],split='test',
            frames=evenly(list(range(0,e['length'],8)),12),
            parquet_path=str(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'),
            video_paths=[str(DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{c}/episode_{eid:06d}.mp4') for c in ('cam_high','cam_left_wrist','cam_right_wrist')]))
    assert len(episodes)==36
    episodes.sort(key=lambda e:(e['task_index'],e['episode_index']))
    dump(ROOT/'COHORT.json',dict(episodes=episodes,groups={g:sum(len(e['frames']) for e in episodes if (e['split']=='test')==(g=='test')) for g in ('development','test')}))
    dump(ROOT/'REUSED_INPUTS.json',read(PILOT/'REUSED_INPUTS.json'))
    dump(ROOT/'PROTOCOL.json',dict(
        objective='Find cheap predictors of cache-induced RMSE8; measure exact matched-compute oracle headroom first',
        scope='Offline same-input/noise, normalized first8actions vs eager Full; no SR or deployment speed claim',
        split_offsets=dict(train=20,validation=240,test=460),budgets=BUDGETS,refit_acs=False,
        seed=20261028,training='Frozen FastWAM; train-only preprocessing, ridge candidates .1/1/10/100; validation selects regularization and cost penalty',
        world='Current video K/V at layers2/14/29 compressed with deterministic signed channel groups,4 token bins; train PCA32 + proprio; independent world-only and fusion controls',
        sensitivity='36 train states (3 evenly spaced per task); central finite differences at step1,layers0/1/2,8channel groups. 2% hidden RMS Rademacher perturbations; action RMSE per actual BF16 input perturbation RMS. Train-only median group gains weight early residual/hidden drift. No online perturbations/Jacobians.',
        action='Clean-action estimates x-sigma*v after first2 FULL steps; all candidate suffixes share those2steps. Modified masks and actual layer counts reported.',
        midpoint='Common Global50 prefix through step3, force first3layers at steps3&4; decide suffix at step4layer2. Actual switched runs preserve prefix cache; no splicing outcomes of independent budgets.',
        evaluation='Online lambda frozen on validation targeting165/192/232 calls; report actual heldout costs, tails, budget histogram, same-histogram random500 controls, task bootstrap. Exact integer DP oracle for meanRMSE and pooledMSE at3costs; batch allocation labeled retrospective, not online.',
        overhead='GPU feature extraction synchronized diagnostic timings and CPU router timings separately; forced full/probe layers included. Eager diagnostics do not establish Compile+CUDA Graph end-to-end speed.',
        literature={'SAG':'https://arxiv.org/abs/2601.12894','SenCache':'https://arxiv.org/abs/2602.24208','DVAC':'https://arxiv.org/abs/2606.03847','DiCache':'https://arxiv.org/abs/2508.17356'},
        adaptations='Signals inspired by these works; not full reproductions. Group sensitivities are local directional estimates, not rigorous error bounds. Early2 variance is not DVAC tail variance.',
        limitations=['Seen tasks/unseen episodes; one episode per task in each split','Calibration small; no SR conclusions','No Full outputs or future features used in deployed selector inputs']))
    for scheme in ('normal','early2','midpoint'):
        bank=schedule_bank(scheme)
        dump(ROOT/f'SCHEDULES_{scheme}.json',dict(budgets=BUDGETS,masks=bank.tolist(),calls=(300-bank.sum((1,2))).tolist()))
    decoder=(PILOT/'decode_data.py').read_text().replace("out=ROOT/'jobs'/GROUP/'inputs'","out=ROOT/'jobs'/os.environ['INDICATOR_LANE']/GROUP/'inputs'")
    (ROOT/'decode_data.py').write_text(decoder)
    worker=(PILOT/'worker.sh').read_text().replace(str(PILOT),str(ROOT)).replace('export PILOT_ATTEMPT=', 'export INDICATOR_LANE="$1"\nexport PILOT_ATTEMPT=').replace('$AUDIT_ROOT/jobs/pilot/attempts/','$AUDIT_ROOT/jobs/$INDICATOR_LANE/attempts/').replace('python -u "$AUDIT_ROOT/orchestrate.py"','python -u "$AUDIT_ROOT/orchestrate.py" "$INDICATOR_LANE"')
    (ROOT/'worker.sh').write_text(worker)
    submit=(PILOT/'submit.py').read_text().replace("choices=['pilot'],default='pilot'","choices=['world','sensitivity','action'],required=True")
    (ROOT/'submit.py').write_text(submit)
    for lane in LANES:
        p=read(PILOT/'jobs/pilot/plan.json')
        p.update(name=f'fastwam-indicator-{lane}-20261028-v1',command=f'timeout --signal=TERM --kill-after=60s 28800 bash {ROOT}/worker.sh {lane}',
            authorization='用户：这几个都试试看',scope=f'Offline {lane} indicators;12tasks; no closed-loop rollout')
        dump(ROOT/'jobs'/lane/'plan.json',p)
    print(read(ROOT/'COHORT.json')['groups'])

if __name__=='__main__':main()
