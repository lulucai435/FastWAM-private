"""Freeze a finite, outcome-selected diagnostic cohort before new GPU runs."""
import csv
import json
import shutil
from pathlib import Path
from common import ROOT, PARENT, read, write, sha


def main():
    assert not (ROOT/'MANIFEST.json').exists()
    prior=ROOT.parent/'plan_revision_budget_20261111_v3'
    with (PARENT/'results/EPISODES.csv').open() as f: rows=list(csv.DictReader(f))
    low={(r['task'],int(r['episode_id'])):r for r in rows if r['method']=='terminal_plain_b97_cg'}
    high={(r['task'],int(r['episode_id'])):r for r in rows if r['method']=='global50_cg'}
    order=['click_alarmclock','place_burger_fries','handover_block','hanging_mug','put_bottles_dustbin','stack_blocks_three']
    tasks={}; pins={}
    for task in order:
        entries=[]
        selected=[k for k in low if k[0]==task and low[k]['success']!=high[k]['success']]
        # Rescue opportunities first; guards remain separately labeled.
        selected.sort(key=lambda k:(low[k]['success']=='1',k[1]))
        for key in selected:
            lo,hi=low[key],high[key]; scene=key[1]
            pair=ROOT.parent/'global_dynamic_rollout_20261026_v1/pairs'/task/f'{scene:04d}.json'
            highfile=ROOT.parent/'global_dynamic_rollout_20261026_v1/runs'/task/'global50_cg/episodes'/f'{scene:04d}.json'
            lowfile=PARENT/'runs'/task/'terminal_plain_b97_cg/episodes'/f'{scene:04d}.json'
            for p in (pair,highfile,lowfile):pins[str(p)]=sha(p)
            ref_low,ref_high=read(lowfile),read(highfile)
            assert ref_low['success']==(lo['success']=='1') and ref_high['success']==(hi['success']=='1')
            assert ref_low['pair_sha256']==ref_high['pair_sha256']==sha(pair)
            group='high_only' if hi['success']=='1' else 'low_only'
            controls=[len(entries),len(entries)+1]
            base=dict(task=task,scene_id=scene,group=group,pair_path=str(pair),pair_sha256=sha(pair),
                historical_successes=[ref_low['success'],ref_high['success']],
                historical_records={'97':str(lowfile),'165':str(highfile)},
                historical_plans={'97':ref_low['replans'],'165':ref_high['replans']},control_indices=controls)
            for b in (97,165):entries.append(dict(base,case_id=len(entries),kind='fixed',budget=b,name=f'fixed{b}'))
            # The historical successful trajectory sets only the diagnostic scan range.
            horizon=(ref_high if group=='high_only' else ref_low)['replans']
            if group=='high_only':
                if horizon<=10: starts=list(range(horizon+1))
                else: starts=sorted(set(round(i*(horizon-1)/7) for i in range(8)))
                specs=[(s,1) for s in starts]
                specs += [(s,2) for s in starts if s<horizon]
                specs += [(round(f*max(0,horizon-4)),4) for f in (0.,.33,.67,1.)]
            else:
                specs=[(round(f*max(0,horizon-2)),2) for f in (0.,.25,.5,.75)]
            seen=set()
            for start,width in specs:
                if (start,width) in seen:continue
                seen.add((start,width))
                entries.append(dict(base,case_id=len(entries),kind='window',start=start,width=width,
                                    name=f'boost_p{start:03d}_n{width}'))
        tasks[task]=entries
    assert sum(sum(c['kind']=='fixed' for c in v) for v in tasks.values())==20
    write(ROOT/'CASES.json',dict(tasks=tasks,source_files=pins,selection='All8 high-only and2 low-only paired discrepancies; no success-filtered new outcomes'))
    schedules=read(prior/'SCHEDULES.json')
    write(ROOT/'SCHEDULES.json',dict(arms=[a for a in schedules['arms'] if a['calls'] in (97,165)]))
    write(ROOT/'PROTOCOL.json',dict(tasks=order,method='search',seed_start=4300000,max_seed_candidates=0,seed=42,H=32,N=10,replan_steps=8,sigma_shift=5.,
        maximum_rollouts=sum(map(len,tasks.values())),historical_high_only=8,historical_low_only=2,
        search='Controls97 and165 first per scene. Window widths1,2,4 in fixed order; all other plans97, including after window.',
        early_stop='Only high-only cases stop after the first successful rollout executing both budgets; guards run all4 windows.',
        reproduction='Intervene only if both current control outcomes reproduce the historical success pair; keep all mismatches in report.',
        causal_gate='Before each intervention window, observation and action hashes must match the current fixed97 control.',
        interpretation='Retrospective selected-scene diagnostic, not online controller, unbiased SR, or evidence of generalization.',
        input_capture='All control plans and each intervention window plus adjacent plans; no extra transformer calls.',
        task_method_timeout_seconds=10800,phase_timeout_seconds=43200,
        static_resume_root=str(ROOT.parent/'corrected_budget_sr_20261109_v1'),
        static_after_attempt='local_after_rescue_v2_20261112_01'))
    shutil.copy2(PARENT/'scene_state.py',ROOT/'scene_state.py')
    rr=ROOT/'robotwin_root';rr.mkdir(exist_ok=True)
    for p in (prior/'robotwin_root').iterdir():
        if p.name=='script':continue
        (rr/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
    (rr/'script').mkdir()
    (rr/'script/test_render.py').symlink_to((prior/'robotwin_root/script/test_render.py').resolve())
    text=(prior/'robotwin_root/script/eval_policy.py').read_text()
    text=text.replace('from common import scene_id','from common import scene_id, canonical_scene_id')
    text=text.replace('now_ep_num=scene_id(now_id)','now_ep_num=canonical_scene_id(now_id)')
    marker='        paired = load_pair(now_id)\n'
    assert text.count(marker)==1
    text=text.replace(marker,"""        from common import skip_reason, record_skip
        reason = skip_reason(task_name, now_id)
        if reason:
            record_skip(task_name, now_id, reason)
            succ_seed += 1
            TASK_ENV.test_num += 1
            now_id += 1
            continue
"""+marker)
    (rr/'script/eval_policy.py').write_text(text)
    shutil.copy2(prior/'resume_static_after.py',ROOT/'resume_static_after.py')
    launch=(prior/'launch_local.py').read_text()
    launch=launch.replace("            raise RuntimeError(f\"Existing worker PID {prior['pid']}; inspect {receipt}\")", """            from pathlib import Path
            cmd = (Path('/proc') / str(prior['pid']) / 'cmdline').read_bytes().split(b'\\0')
            if str(ROOT/'worker.sh').encode() in cmd:
                raise RuntimeError(f"Existing worker PID {prior['pid']}; inspect {receipt}")""")
    (ROOT/'launch_local.py').write_text(launch)
    shell=(prior/'worker.sh').read_text().replace(str(prior),str(ROOT))
    shell=shell.replace('python -u "$DYNAMIC_ROOT/wait_for_slot.py"',
        '''python -c 'import subprocess; used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(used)==1 and int(used[0])<600, used' ''')
    (ROOT/'worker.sh').write_text(shell)
    print('PREPARED',sum(map(len,tasks.values())),'maximum rollouts', {k:len(v) for k,v in tasks.items()})


if __name__=='__main__':main()
