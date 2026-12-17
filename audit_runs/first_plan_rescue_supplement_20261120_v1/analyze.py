"""Validated first-plan outcomes, with distinct rescued-cohort and tested-sample counts."""
from common import ROOT, read, write, sha, protocol, cases, load_episode, source_for_spec


def analyze():
    rows, pending = [], []
    for task in protocol()['tasks']:
        for spec in cases(task):
            row = load_episode(task, 'search', spec['case_id'])
            if row is None:
                pending.append(dict(task=task, case_id=spec['case_id'], name=spec['cohort_name']))
                continue
            low = source_for_spec(spec)
            budget = [p['budget'] for p in row['plans']]
            assert not low['success'] and budget == [165] + [97] * (len(budget) - 1)
            path = ROOT / 'runs' / task / 'search/episodes' / f"{spec['case_id']:04d}.json"
            rows.append(dict(task=task, cohort_name=spec['cohort_name'],
                scene_key=task + ':' + spec['pair_sha256'],
                source_root=spec['source_root'], source_canonical_scene_id=spec['source_canonical_scene_id'],
                baseline_success=False, success=row['success'], steps=row['steps'], plans=len(budget),
                high_plan_numbers1=[1], total_layer_calls=sum(budget), mean_layer_calls=sum(budget)/len(budget),
                extra_calls_same_length=68, initial_input_matches_control=row['plans'][0]['prefix_matches_control97'],
                episode_path=str(path), episode_sha256=sha(path), baseline_source=spec['source_control'],
                video_path=row['video_path'], video_sha256=row['video_sha256'],
                rollout_wall_s=row.get('rollout_wall_s'), total_planning_ms=row.get('total_planning_ms')))
    historical = read(protocol()['historical_interventions'])
    known = read(protocol()['historical_catalog'])['rescues']
    all_first = {}
    for r in historical:
        if r['high_indices0'] != [0]:
            continue
        assert not r['baseline_success']
        assert sha(r['intervention_path']) == r['intervention_sha256']
        episode = read(r['intervention_path'])
        assert episode['success'] == r['intervention_success']
        assert [p['budget'] for p in episode['plans']] == [165] + [97] * (len(episode['plans']) - 1)
        assert r['scene_key'] not in all_first
        all_first[r['scene_key']] = dict(success=episode['success'], source=r['intervention_path'])
    assert len(all_first) == 10 and sum(r['success'] for r in all_first.values()) == 5
    for r in rows:
        assert r['scene_key'] not in all_first
        all_first[r['scene_key']] = dict(success=r['success'], source=r['episode_path'])
    known_rows = [dict(rescue_id=r['rescue_id'], task=r['task'], source_root=r['source_root'],
                      source_scene_id=r['canonical_scene_id'],
                      **all_first.get(r['scene_key'], dict(success=None, source=None))) for r in known]
    counts = dict(rescued=sum(r['success'] is True for r in known_rows),
                  failed=sum(r['success'] is False for r in known_rows),
                  untested=sum(r['success'] is None for r in known_rows), total=len(known_rows))
    total = dict(rescued=sum(r['success'] for r in all_first.values()), tested=len(all_first))
    total['failed'] = total['tested'] - total['rescued']
    result = dict(status='complete' if not pending else 'incomplete',
        new_rollouts_complete=len(rows), new_rollouts_planned=3, pending_cases=len(pending), pending=pending,
        rows=rows, known_11_scene_counts=counts, known_11_scene_rows=known_rows,
        all_tested_failed_scene_counts=total,
        scope='Fixed first-plan upgrade on outcome-selected failure cases; not overall policy SR')
    write(ROOT / 'results/RESULTS.json', result)
    lines = ['# 仅首次 plan 升到165：三个缺失场景补测', '',
             f"本次完成 {len(rows)}/3 条；第1次165，随后全97。原固定97对照均失败。", '',
             '|场景|首次升级结果|执行动作数|plan数|平均层调用|视频|', '|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"|{r['cohort_name']}|{'救回' if r['success'] else '仍失败'}|{r['steps']}|{r['plans']}|{r['mean_layer_calls']:.2f}|[视频]({r['video_path']})|")
    for r in pending:
        lines.append(f"|{r['name']}|待完成|—|—|—|—|")
    lines += ['', f"11个已知可救回场景：{counts['rescued']}个首次升级成功、{counts['failed']}个失败、{counts['untested']}个未完成。",
              f"全部测过首次升级的固定97失败场景：{total['tested']}个中救回{total['rescued']}个。", '',
              '|已知救回编号|任务|原批次／场景|首次升级|', '|---|---|---|---|']
    for r in known_rows:
        label = '待完成' if r['success'] is None else ('救回' if r['success'] else '仍失败')
        lines.append(f"|{r['rescue_id']}|{r['task']}|{r['source_root']} / {r['source_scene_id']}|{label}|")
    lines += ['', '上述样本经过失败／救回搜索选择，比例不能当作整体SR。每条轨迹仅一次升级，比同长度全97增加68次层调用；轨迹总长度可能变化。',
              '首plan输入及物理观察与原对照严格匹配，后续为真实闭环执行；逐plan预算、视频及源文件校验通过后才计入结果。', '',
              '[完整数据](RESULTS.json)']
    (ROOT / 'results/REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    r = analyze()
    print(r['status'], r['new_rollouts_complete'], r['known_11_scene_counts'])
