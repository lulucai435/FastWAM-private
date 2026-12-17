"""Report all tried interventions, including unsuccessful and unreproduced cases."""
from common import ROOT, cases, protocol, read, write, episode_path, sha


def analyze():
    groups = []; complete = trials = 0; pending = 0
    for task in protocol()['tasks']:
        scenes = sorted(set(c['scene_id'] for c in cases(task)))
        for scene in scenes:
            cc = [c for c in cases(task) if c['scene_id'] == scene]
            records = []
            for c in cc:
                p = episode_path(task, 'search', c['case_id'])
                skip = ROOT/'runs'/task/'search'/'skipped'/f"{c['case_id']:04d}.json"
                if p.exists():
                    r = read(p); trials += 1; complete += 1
                    records.append(dict(case=c, success=r['success'], replans=r['replans'],
                        high_plans=r['high_plans'], calls=r['total_layer_calls'],
                        mean_calls=r['mean_layer_calls'], planning_ms=r['total_planning_ms'], record=str(p)))
                elif skip.exists(): complete += 1
                else: pending += 1
            controls = {r['case']['budget']:r for r in records if r['case']['kind']=='fixed'}
            attempts = [r for r in records if r['case']['kind']=='window']
            rescues = [r for r in attempts if r['success'] and 0 < r['high_plans'] < r['replans']]
            best = min(rescues, key=lambda r:(r['calls'],r['high_plans'])) if rescues else None
            groups.append(dict(task=task, scene=scene, group=cc[0]['group'], controls=controls,
                interventions=attempts, best_success=best,
                controls_reproduced=None if len(controls)<2 else
                  [controls[b]['success'] for b in (97,165)] == cc[0]['historical_successes']))
    result = dict(completed_rollouts=trials, accounted_cases=complete, pending_cases=pending,
        maximum_cases=sum(len(cases(t)) for t in protocol()['tasks']), scenes=groups,
        manifest_sha256=sha(ROOT/'MANIFEST.json'), retrospective=True,
        limitations=['Cases/windows selected using historical outcomes and high-budget trajectory length.',
          'Stops searching a rescue scene after the first successful mixed-budget intervention.',
          'Not an online signal, unbiased aggregate SR, or proof of superiority over global50.',
          'Plan timing excludes diagnostic input serialization; rollout wall includes it.'])
    out=ROOT/'results'; write(out/'RESULTS.json',result)
    lines=['# 固定97成功轨迹的单次升预算对照','',
       f'已完成 {trials} 条实际 rollout，{pending} 个候选尚待运行或按预设规则跳过。',
       '这是历史差异场景上的事后窗口搜索；所有实际尝试均保留，不代表可部署选择器或总体SR。','',
       '|任务|原场景|原差异|当前97/165成功|已试窗口|保持成功的窗口|165 plan数/总plan|总层调用/固定165|',
       '|---|---:|---|---|---:|---|---|---|']
    for g in groups:
        ctrl=g['controls']; b=g['best_success']
        status='/'.join(str(int(ctrl[x]['success'])) if x in ctrl else '-' for x in (97,165))
        name=b['case']['name'] if b else '-'
        plans=f"{b['high_plans']}/{b['replans']}" if b else '-'
        calls=f"{b['calls']}/{ctrl[165]['calls']}" if b and 165 in ctrl else '-'
        lines.append(f"|{g['task']}|{g['scene']}|{g['group']}|{status}|{len(g['interventions'])}|{name}|{plans}|{calls}|")
    lines += ['', '没有成功窗口只能说明当前搜索未找到；不能据此断言动态预算无效。',
        '保存了两档控制轨迹的逐plan模型输入、动作和干预窗口附近输入，可继续提取世界—动作信息。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__': analyze()
