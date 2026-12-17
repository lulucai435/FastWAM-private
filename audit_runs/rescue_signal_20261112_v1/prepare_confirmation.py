"""Freeze scalar rules and a small success-preservation single-plan cohort."""
import ast
import math
import shutil
from pathlib import Path
from rescue_common import ROOT, SOURCE, read, write, sha


def main():
    assert not (ROOT/'FROZEN_RULES.json').exists()
    candidates=read(ROOT/'results/CANDIDATES.json')['rows']
    names=['inverse_revision','world_over_revision','world_change_over_revision','temporal_world_strength','motion']
    rules=[]
    for name in names:
        ordered=sorted((r['scores'][name] for r in candidates),reverse=True)
        for k in (2,3):
            threshold=(ordered[k-1]+ordered[k])/2
            selected=[r for r in candidates if r['scores'][name]>=threshold]
            assert len(selected)==k
            rules.append(dict(name=f'{name}_top{k}',signal=name,threshold=threshold,
                              train_selected=k,train_rescues=sum(r['delta_sr']>0 for r in selected),
                              train_n=len(candidates),history_required=True))
    write(ROOT/'FROZEN_RULES.json',dict(rules=rules,discovery_snapshot_sha256=sha(ROOT/'SNAPSHOT.json'),
          first_plan='abstain; temporal rules unavailable without history',
          threshold_scope='fixed absolute thresholds from the discovery set, never recalibrated on confirmation',
          primary_world='world_over_revision_top3',primary_nonworld='inverse_revision_top3',
          interpretation='Selected-state confirmation; not deployment SR. Compare actual selected rates and harms.'))
    guard=ROOT.parent/'rescue_signal_guards_20261112_v1';guard.mkdir(exist_ok=False)
    names=['common.py','sr_adapter.py','budget_router.py','scene_state.py','runner.py','launch_local.py','seal.py','resume_static_after.py']
    for name in names:shutil.copy2(SOURCE/name,guard/name)
    text=(SOURCE/'analyze.py').read_text().replace('固定97轨迹的局部升预算探索','固定97成功轨迹的单次升预算对照')
    text=text.replace('成功混合窗口','保持成功的窗口')
    (guard/'analyze.py').write_text(text)
    worker=(SOURCE/'worker.sh').read_text().replace(str(SOURCE),str(guard))
    (guard/'worker.sh').write_text(worker)
    shutil.copy2(SOURCE/'SCHEDULES.json',guard/'SCHEDULES.json')
    original=read(SOURCE/'CASES.json');entries=[]
    for scene in (0,3):
        base=next(c for c in original['tasks']['hanging_mug'] if c['scene_id']==scene and c['kind']=='fixed')
        base={k:v for k,v in base.items() if k not in ('case_id','kind','budget','name','start','width')}
        base['control_indices']=[len(entries),len(entries)+1]
        for b in (97,165):entries.append(dict(base,case_id=len(entries),kind='fixed',budget=b,name=f'fixed{b}'))
        horizon=base['historical_plans']['97']
        for start in sorted(set([0,1,round(.25*(horizon-1)),round(.5*(horizon-1)),round(.75*(horizon-1))])):
            entries.append(dict(base,case_id=len(entries),kind='window',start=start,width=1,name=f'boost_p{start:03d}_n1'))
    # 2 scenes x (2 controls + 5 single-plan interventions), no success early stop.
    assert len(entries)==14
    write(guard/'CASES.json',dict(tasks={'hanging_mug':entries},source_files=original['source_files'],
          selection='Both previously97-success165-failure scenes; fixed finite single-plan positions, all outcomes retained'))
    protocol=read(SOURCE/'PROTOCOL.json')
    protocol.update(tasks=['hanging_mug'],maximum_rollouts=14,historical_high_only=0,historical_low_only=2,
                    early_stop='None on these low_only guards',
                    search='Current controls97/165 then five single-plan high-budget interventions per scene',
                    static_after_attempt='local_after_signal_guards_20261112_01')
    write(guard/'PROTOCOL.json',protocol)
    write(guard/'PURPOSE.json',dict(frozen_rules_sha256=sha(ROOT/'FROZEN_RULES.json'),
          motivation='Add low-budget-success examples; unchanged outcomes are not automatically evidence of no local action improvement',
          selection_before_new_outcomes=True))
    rr=guard/'robotwin_root';rr.mkdir()
    for p in (SOURCE/'robotwin_root').iterdir():
        if p.name=='script':continue
        (rr/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
    (rr/'script').mkdir()
    for name in ['eval_policy.py','test_render.py']:
        shutil.copy2(SOURCE/'robotwin_root/script'/name,rr/'script'/name)
    for p in guard.glob('*.py'):ast.parse(p.read_text())
    print('PREPARED_GUARDS',guard,len(entries))


if __name__=='__main__':main()
