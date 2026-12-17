"""Apply previously frozen rules to new states without refitting."""
from pathlib import Path
import numpy as np
from rescue_common import ROOT, read, write, sha
from explore_candidates import scores


def main():
    discovery=ROOT.parent/'rescue_signal_20261112_v1'
    frozen=read(discovery/'FROZEN_RULES.json')
    old=read(discovery/'SNAPSHOT.json');old_groups=set(old['groups'])
    states={x['state_id']:x for x in read(ROOT/'STATES.json')['rows']}
    predictions={}
    # Save decisions before loading this batch's outcomes.
    for state in states.values():
        with np.load(ROOT/'features'/state['state_id']/'FEATURES.npz') as f:
            sc=scores(state,f)
        predictions[state['state_id']]=dict(group=state['group'],task=state['task'],
             previous_budget=state['previous_budget'],history_valid=sc is not None,
             decisions={r['name']:None if sc is None else bool(sc[r['signal']]>=r['threshold']) for r in frozen['rules']},scores=sc)
    write(ROOT/'results/FROZEN_PREDICTIONS.json',dict(rules_sha256=sha(discovery/'FROZEN_RULES.json'),rows=predictions))
    labels=read(ROOT/'LABELS.json')['rows'];results={}
    for scope in ['new_states','new_scenes','new_tasks']:
        selected=[r for r in labels if predictions[r['state_id']]['history_valid'] and
                  (scope=='new_states' or (scope=='new_scenes' and r['group'] not in old_groups) or
                   (scope=='new_tasks' and r['task'] not in {x.split('/')[0] for x in old_groups}))]
        results[scope]={}
        for rule in frozen['rules']:
            accepted=[r for r in selected if predictions[r['state_id']]['decisions'][rule['name']]]
            results[scope][rule['name']]=dict(n=len(selected),positives=sum(r['delta_sr']>0 for r in selected),
                harmful_states=sum(r['delta_sr']<0 for r in selected),selected=len(accepted),
                rescued_selected=sum(r['delta_sr']>0 for r in accepted),
                harmful_selected=sum(r['delta_sr']<0 for r in accepted),
                unchanged_selected=sum(r['delta_sr']==0 for r in accepted))
    write(ROOT/'results/CONFIRMATION.json',dict(results=results,
          scope='Frozen selected-state decisions, not deployed whole-rollout success rate',
          rules_sha256=sha(discovery/'FROZEN_RULES.json'),predictions_sha256=sha(ROOT/'results/FROZEN_PREDICTIONS.json')))
    lines=['# 冻结信号的后续样本检验','',
           '阈值来自先前20个配对中的14个历史有效状态；本批不重拟合。不把相同场景的新位置称为新场景验证。','',
           '|范围|规则|样本|选择|救回命中/全部正例|误加算导致失败|', '|---|---|---:|---:|---:|---:|']
    for scope,methods in results.items():
        for name,v in methods.items():
            lines.append(f"|{scope}|{name}|{v['n']}|{v['selected']}|{v['rescued_selected']}/{v['positives']}|{v['harmful_selected']}|")
    lines+=['','这些状态来自预设窗口试验，仍不是选择器在线SR。世界信息必须在相近触发率下优于inverse_revision/motion对照，才可主张增量。']
    (ROOT/'results/CONFIRMATION_ZH.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'results/CONFIRMATION_COMPLETE.json',dict(result_sha256=sha(ROOT/'results/CONFIRMATION.json')))


if __name__=='__main__':main()
