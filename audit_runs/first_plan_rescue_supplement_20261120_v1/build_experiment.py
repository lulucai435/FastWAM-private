"""Prepare three missing first-plan interventions without modifying prior runs."""
import copy
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'rescue_timing_contrast_20261119_v1'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Never rebuild a sealed experiment'
    for name in ('common.py', 'budget_controller.py', 'budget_router.py', 'sr_adapter.py',
                 'stage_observer.py', 'scene_perturbation.py', 'setup_robotwin.py',
                 'launch_local.py', 'runner.py', 'runtime_env.sh', 'worker.sh',
                 'SCHEDULES.json', 'test_window_runtime.py'):
        content = (PRIOR / name).read_text()
        content = content.replace(str(PRIOR), str(ROOT))
        content = content.replace('Five previously exposed development scenes; complete p2..p8 single-upgrade grid',
                                  'Three previously rescued development scenes missing the p1-only baseline')
        content = content.replace('Retrospective within-scene timing contrasts on five frozen scenes; fixed windows, not an online signal strategy',
                                  'Three missing first-plan-only controls on previously rescued scenes; not an online signal strategy')
        content = content.replace("mode='local_single_gpu_new_task_rescue_search'", "mode='local_single_gpu_first_plan_supplement'")
        if name == 'runner.py':
            content = '\n'.join(line for line in content.splitlines()
                                if 'score_window_predictions.py' not in line) + '\n'
        if name == 'worker.sh':
            content = content.replace('45000 bash', '14400 bash')
        (ROOT / name).write_text(content)
    script = ROOT / 'robotwin_root/script'
    script.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PRIOR / 'robotwin_root/script/eval_policy.py', script / 'eval_policy.py')

    old = json.loads((PRIOR / 'CASES.json').read_text())
    tasks = {task: [] for task in ('handover_block', 'hanging_mug')}
    scenes = []
    for scene in old['scenes'][:3]:
        spec = copy.deepcopy(next(c for c in old['tasks'][scene['task']]
                                  if c['scene_id'] == scene['scene_id']))
        spec.update(case_id=len(tasks[spec['task']]), start=0, width=1,
                    name='boost_p01_n1', window_plan_numbers1=[1],
                    selection='Missing first-plan-only baseline among the 11 known rescuable scenes')
        spec['pair_path'] = spec['pair_path'].replace(str(PRIOR), str(ROOT))
        assert spec['source_fixed97_success'] is False
        tasks[spec['task']].append(spec)
        scenes.append(copy.deepcopy(spec))
    write(ROOT / 'CASES.json', dict(schema_version=1, experiment=ROOT.name,
        tasks=tasks, scenes=scenes, existing_interventions=[], source_files=old['source_files'],
        expected_new_count=3, existing_count=0, expected_grid_count=3, independent_scenes=3,
        all_new_windows_run_even_after_success=True,
        selection='Complete p1-only measurement for the 3 missing scenes among 11 prior rescues'))

    old_protocol = json.loads((PRIOR / 'PROTOCOL.json').read_text())
    write(ROOT / 'PROTOCOL.json', dict(schema_version=1, experiment=ROOT.name,
        purpose='Test p1=165, all later plans=97 on the 3 previously untested rescued scenes',
        tasks=list(tasks), independent_scenes=3, maximum_rollouts=3,
        maximum_new_rollouts=3, expected_rollouts=3, new_control_rollouts=0,
        grid=dict(plan_numbers1=[1], start_indices0=[0], upgrade_width=1,
                  upgraded_budget=165, all_other_plans_budget=97, total_target_interventions=3),
        budget_identity=old_protocol['budget_identity'], runtime_identity=old_protocol['runtime_identity'],
        task_seed_starts=old_protocol['task_seed_starts'],
        task_method_timeout_seconds=7200, phase_timeout_seconds=14000,
        canonical_reconstruction=old_protocol['canonical_reconstruction'],
        causal_integrity=old_protocol['causal_integrity'],
        execution=dict(run_all_even_after_success=True, reuse_source_fixed97=True,
                       new_native_expert_admission=False, resume='Skip only fully validated completed episodes'),
        interpretation='Outcome-selected development scenes. Completes a fixed-first-plan baseline; not population SR.',
        historical_catalog=str(ROOT.parent / 'all_rescue_mechanisms_20261120_v1/CATALOG.json'),
        historical_interventions=str(ROOT.parent / 'all_rescue_mechanisms_20261120_v1/ALL_INTERVENTIONS.json')))
    (ROOT / 'README_ZH.md').write_text('''# 首次 plan 升预算的三个缺失对照

只补跑远处交接积木 scene1、pilot 挂杯 scene1、近处挂杯 scene3。
每条第1次 plan 用165，随后全97；引用原固定97失败对照。
保持原场景文件、初始位置扰动、指令、RNG、模型、预算表和执行8步设置。
首plan当前图像/状态/物理观察必须与原对照完全一致；此后真实闭环继续。
成功与否均保留，不按结果追加窗口。视频、逐plan输入动作和层调用均保存。

启动：`python launch_local.py local_20261120_01`。恢复使用新 attempt 名称。
输出：`results/REPORT_ZH.md`、`results/RESULTS.json`、`jobs/COMPLETE.json`。
汇总区分本次3条、全部11个已知可救回场景，以及全部已测首plan升级的失败样本。
后两者都是经过选择的开发样本，不是整体SR评估。
''')
    for name in ('jobs', 'results', 'cache'):
        (ROOT / name).mkdir(exist_ok=True)
    print('PREPARED', ROOT, '3 first-plan-only interventions')


if __name__ == '__main__':
    main()
