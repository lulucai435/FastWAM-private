"""Compare the p1-only supplement with the three completed arms on the same scenes."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'within_task_state_timing_20261124_v1'
TASKS = ('handover_block', 'hanging_mug')
REFERENCES = ('fixed97', 'acquire_once', 'yoked_once')
NEW_ARM = 'plan1_once'
NAMES = {'fixed97': '固定 97', 'acquire_once': '本场景接近时升级',
         'yoked_once': '借用其他场景时刻', NEW_ARM: '仅首 plan 升级'}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path, content):
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(content)
    temp.replace(path)


def supplement_metrics(scene, episode_path, manifest_hash):
    row = read(episode_path)
    task, scene_id = scene['task'], scene['scene_id']
    assert (row['task'], row['episode_id'], row['canonical_scene_id']) == (task, scene_id, scene_id)
    assert row['case']['arm'] == NEW_ARM and row['case']['scene_id'] == scene_id
    assert manifest_hash and row['manifest_sha256'] == manifest_hash
    assert row['trigger_plan'] == 0 and row['high_plans'] == 1 and row['triggered']
    plans = row['plans']
    assert row['replans'] == len(plans) > 0
    assert row['total_layer_calls'] == 97 * len(plans) + 68
    refs = scene['arms']
    pairfile = PREVIOUS / 'pairs' / task / f'{scene_id:04d}.json'
    assert row['pair_sha256'] == digest(pairfile)
    for ref in REFERENCES:
        assert (row['scene_seed'], row['pair_sha256']) == (refs[ref]['scene_seed'], refs[ref]['pair_sha256'])
    # Validate actual warm-graph masks and the observation at the intervention.
    records = PREVIOUS / 'runs' / task / 'search/episodes'
    low = read(records / f'{3 * scene_id:04d}.json')
    state = read(records / f'{3 * scene_id + 1:04d}.json')
    for field in ('input_sha256', 'stage_observation_sha256'):
        assert plans[0][field] == low['plans'][0][field] == state['plans'][0][field]
    high_mask, = {p['mask_sha256'] for p in state['plans'] if p['budget'] == 165}
    masks = {97: low['plans'][0]['mask_sha256'], 165: high_mask}
    for i, plan in enumerate(plans):
        expected = 97 if i else 165
        assert plan['plan_index'] == plan['planning_index'] == i
        assert plan['budget'] == plan['layer_calls'] == expected
        assert plan['mask_sha256'] == masks[expected] and plan['shadow_extra_layer_calls'] == 0
    return {key: row[key] for key in ('success', 'steps', 'replans', 'total_layer_calls',
             'total_selection_and_model_ms', 'rollout_wall_s', 'warmup_ms', 'video_path',
             'pair_sha256', 'scene_seed')}


def summarize(scenes):
    paired = [s for s in scenes if s['arms'][NEW_ARM] is not None]
    count = len(paired)
    metrics = {}
    for arm in (*REFERENCES, NEW_ARM):
        rows = [s['arms'][arm] for s in paired]
        calls = sum(r['total_layer_calls'] for r in rows)
        plans = sum(r['replans'] for r in rows)
        metrics[arm] = dict(success=sum(r['success'] for r in rows), count=count,
            calls_per_plan=calls / plans if plans else None,
            calls_per_rollout=calls / count if count else None,
            mean_wall_s=sum(r['rollout_wall_s'] for r in rows) / count if count else None,
            mean_selector_model_s=sum(r['total_selection_and_model_ms'] for r in rows) / (1000 * count) if count else None)
    comparisons = {}
    for ref in REFERENCES:
        wins = []
        losses = []
        for s in paired:
            old = s['arms'][ref]['success']
            new = s['arms'][NEW_ARM]['success']
            if old != new:
                (wins if new else losses).append([s['task'], s['scene_id']])
        comparisons[ref] = dict(rescues=wins, regressions=losses,
            sr_delta_pp=100 * (len(wins) - len(losses)) / count if count else None)
    return dict(complete_scenes=count, expected_scenes=len(scenes), arms=metrics, comparisons=comparisons)


def display(value):
    return '—' if value is None else f'{value:.2f}'


def report(result):
    lines = ['# 仅首 plan 升至 165 的 24 场景配对补测', '',
             f"已完成 {result['completed_rollouts']}/24 条首 plan 升级 rollout。",
             '积木交接、挂杯各 12 个场景。首个 plan 使用 165，其余 plan 全部使用 97。每完成一个场景，将其与上轮同一场景的三条策略轨迹配对。',
             '', '|任务|策略|成功 / 已配齐|SR|平均动作层调用 / rollout|选择器和模型秒 / rollout|实测秒 / rollout|',
             '|---|---|---:|---:|---:|---:|---:|']
    groups = {'全部': result['overall'], **result['by_task']}
    for task, group in groups.items():
        for arm, m in group['arms'].items():
            n = m['count']
            sr = f"{100 * m['success'] / n:.1f}%" if n else '—'
            lines.append(f"|{task}|{NAMES[arm]}|{m['success']}/{n}|{sr}|{display(m['calls_per_rollout'])}|"
                         f"{display(m['mean_selector_model_s'])}|{display(m['mean_wall_s'])}|")
    lines += ['', '以下比较均以首 plan 升级为干预。', '',
              '|任务|对照|原失败变成功|原成功变失败|配对 SR 差（百分点）|',
              '|---|---|---:|---:|---:|']
    for task, group in groups.items():
        for ref, c in group['comparisons'].items():
            lines.append(f"|{task}|{NAMES[ref]}|{len(c['rescues'])}|{len(c['regressions'])}|{display(c['sr_delta_pp'])}|")
    lines += ['', '以下逐场景列出已配齐的四组结局。', '',
              '|任务|场景|距离带|固定97|接近时升级|借用时刻|仅首plan|', '|---|---:|---|---|---|---|---|']
    for s in result['scenes']:
        if s['arms'][NEW_ARM] is not None:
            labels = ['成功' if s['arms'][a]['success'] else '失败' for a in (*REFERENCES, NEW_ARM)]
            lines.append(f"|{s['task']}|{s['scene_id']}|{s['band']}|{'|'.join(labels)}|")
    lines += ['', '三条对照轨迹来自前次已完成的运行。首 plan 组在另一批运行中计时。墙钟时间含仿真、预热及诊断写盘，也取决于提前成功的时刻。', '']
    return '\n'.join(lines)


def analyze():
    receipt = read(PREVIOUS / 'jobs/COMPLETE.json')
    previous_results = PREVIOUS / 'results/RESULTS.json'
    assert receipt['rollouts'] == 72 and receipt['result_sha256'] == digest(previous_results)
    previous = read(previous_results)
    assert previous['status'] == 'complete' and previous['complete_scenes'] == 24
    manifest = ROOT / 'MANIFEST.json'
    manifest_hash = digest(manifest) if manifest.exists() else None
    expected = {(t, i) for t in TASKS for i in range(12)}
    scenes = previous['scenes']
    assert len(scenes) == 24 and {(s['task'], s['scene_id']) for s in scenes} == expected
    for s in scenes:
        path = ROOT / 'runs' / s['task'] / 'search/episodes' / f"{s['scene_id']:04d}.json"
        s['arms'][NEW_ARM] = supplement_metrics(s, path, manifest_hash) if path.exists() else None
    overall = summarize(scenes)
    n = overall['complete_scenes']
    result = dict(status='complete' if n == 24 else 'partial', completed_rollouts=n,
                  pending_cases=24-n, expected_rollouts=24, complete_scenes=n,
                  manifest_sha256=manifest_hash, previous_results_sha256=receipt['result_sha256'],
                  overall=overall, by_task={t: summarize([s for s in scenes if s['task'] == t]) for t in TASKS},
                  scenes=scenes)
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    atomic_text(out / 'RESULTS.json', json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic_text(out / 'REPORT_ZH.md', report(result))
    return result


if __name__ == '__main__':
    print(analyze()['completed_rollouts'], '/ 24')
