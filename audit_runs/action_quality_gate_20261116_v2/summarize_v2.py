"""Summarize frozen v1/v2 predictions; never fit a model or select thresholds."""
import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'action_quality_gate_20261115_v1'
FAMILIES = ('phase_action', 'prefix_action', 'world_action')
PRIORITY = ('world_action', 'prefix_action', 'phase_action')
THRESHOLDS = (.25, .5, .75)
EPS = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def metrics(labels, scores):
    if len(labels) != len(scores) or not labels:
        raise ValueError('Nonempty matched labels/scores required')
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
        raise ValueError('Invalid probabilities')
    positive = [q for y, q in zip(labels, scores) if y]
    negative = [q for y, q in zip(labels, scores) if not y]
    auc = (sum((p > n) + .5 * (p == n) for p in positive for n in negative)
           / (len(positive) * len(negative))) if positive and negative else None
    return dict(candidates=len(labels), auc=auc,
                brier=sum((q - int(y)) ** 2 for y, q in zip(labels, scores)) / len(labels))


def family_predictions(bundle, family, dataset='paired'):
    if bundle['old']:
        assert dataset == 'paired'
        rows = [r for r in bundle['predictions'] if r['family'] == family and r['variant'] == 'quality_bce']
    else:
        rows = [r for r in bundle['predictions'] if r['family'] == family and r['dataset'] == dataset]
    if len({r['state_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate prediction state IDs')
    return rows


def family_model(bundle, family):
    return bundle['results']['models'][family + '/quality_bce' if bundle['old'] else family]


def q97(bundle, prediction):
    return prediction['low_score'] if bundle['old'] else prediction['low_quality']


def direction(bundle, prediction):
    return (prediction['high_score_offline'] - prediction['low_score']) if bundle['old'] else (
        prediction['paid_pair_preference_offline'] - .5)


def check_predictions(bundle, paired_cases, supplemental_cases):
    by_id = {row['state_id']: row for row in paired_cases['rows']}
    for family in FAMILIES:
        rows = family_predictions(bundle, family)
        if {r['state_id'] for r in rows} != set(by_id):
            raise ValueError(('Paired state set mismatch', bundle['label'], family))
        for row in rows:
            source = by_id[row['state_id']]
            for key in ('group', 'task', 'scene', 'index', 'low_success', 'high_success', 'delta_sr'):
                if row[key] != source[key]:
                    raise ValueError(('Outcome/source mismatch', bundle['label'], row['state_id'], key))
            acquired = q97(bundle, row) < .5
            selected = acquired and direction(bundle, row) > EPS
            if row['acquired'] != acquired or row['selected_high'] != selected:
                raise ValueError('Prediction does not obey fixed acquisition/ranking rule')
            if row['hypothetical_action_blocks'] != (232 if acquired else 97):
                raise ValueError('Uncounted paid candidate acquisition')
        if not bundle['old']:
            ordinary = family_predictions(bundle, family, 'ordinary')
            supp_by_id = {r['state_id']: r for r in supplemental_cases['rows']}
            expected = set(supp_by_id) if bundle['results']['mode'] == 'augmented' else set()
            if {r['state_id'] for r in ordinary} != expected:
                raise ValueError('Ordinary prediction state set mismatch')
            for row in ordinary:
                source = supp_by_id[row['state_id']]
                if row['low_success'] != source['low_success'] or row['group'] != source['group']:
                    raise ValueError('Ordinary candidate label/group mismatch')
                if row['high_success'] is not None or row['selected_high'] is not None:
                    raise ValueError('Ordinary candidates do not have high-budget outcomes')


def verify_frozen_choice(augmented, protocol):
    result = augmented['results']
    if result['primary_family'] != 'world_action' or result['primary_threshold'] != .5:
        raise ValueError('Unexpected reported primary')
    expected_priority = ['augmented/' + family for family in PRIORITY]
    advance = protocol['advance_to_rollout']
    if advance['candidate_priority'] != expected_priority or advance['reported_primary'] != 'augmented/world_action':
        raise ValueError('Protocol differs from fixed candidate policy')
    eligible = []
    for family in PRIORITY:
        model = result['models'][family]
        all_rows = model['subgroups']['all']['thresholds']['0.5']
        history = model['subgroups']['history_plan']['thresholds']['0.5']
        passed = all_rows['net_rescue'] > 0 and history['net_rescue'] > 0 and all_rows['mean_action_blocks'] < 165
        if model['retrospective_functional_and_block_screen'] != passed:
            raise ValueError('Recorded screen disagrees with fixed criteria')
        if passed:
            eligible.append(family)
    selection = result['rollout_candidate_selection']
    expected = eligible[0] if eligible else None
    if (selection['priority'] != list(PRIORITY) or selection['threshold'] != .5
            or selection['required_dataset'] != 'augmented' or selection['eligible_families'] != eligible
            or selection['selected_family'] != expected):
        raise ValueError('Recorded candidate selection differs from predeclared fixed order')
    primary = result['primary_conclusion']
    if primary['can_advance_to_new_rollout'] != ('world_action' in eligible):
        raise ValueError('Primary conclusion differs from fixed primary model screen')
    return primary, selection


def row_summary(model, threshold=.5):
    return (model['subgroups']['all']['thresholds'][str(threshold)],
            model['subgroups']['history_plan']['thresholds'][str(threshold)])


def render(bundles, paired_cases, supplemental_cases, protocol, input_hashes):
    for bundle in bundles:
        check_predictions(bundle, paired_cases, supplemental_cases)
    augmented = bundles[-1]
    primary, selection = verify_frozen_choice(augmented, protocol)
    passed = primary['can_advance_to_new_rollout']
    selected = selection['selected_family']
    lines = ['# 第二轮质量引导动态预算：冻结结果对照', '',
             f"固定主模型 **augmented/world_action** 在阈值0.5下{'通过' if passed else '未通过'}预定离线筛查。",
             f"按预定 world→prefix→phase 顺序的探索性 rollout 候选：**{selected or '无'}**。",
             '主模型结论与探索性候选选择分别报告；辅助模型不会被改称主模型。筛查只使用阈值0.5，0.25/0.75仅描述，不参与选择。', '',
             '本报告只汇总已有冻结预测，不重新训练、调参或选择阈值。全部结果属于重复使用的开发状态，**不是新rollout SR，也不是整机实际加速**。', '',
             f"配对数据：{len(paired_cases['rows'])}个状态、{paired_cases['summary']['scene_groups']}个场景组；补充：{len(supplemental_cases['rows'])}个普通97候选、{supplemental_cases['summary']['scene_groups']}个场景组。合并{supplemental_cases['summary']['combined_scene_groups']}个场景组；同场景旧/新候选在外折中一起排除。", '',
             '## 固定阈值0.5的功能与计算量', '',
             '表中“全部/后续”分别指全部保存状态与index>0的后续plan。旧版只比较quality_bce，旧成对损失变体不混入。所有获取165的状态都累计232次block，即使最后保留97。', '',
             '|流程|输入|全部救回/伤害|后续救回/伤害|净救回 全部/后续|获取165 全部/后续|平均block 全部/后续|',
             '|---|---|---:|---:|---:|---:|---:|']
    for bundle in bundles:
        for family in FAMILIES:
            a, h = row_summary(family_model(bundle, family))
            lines.append(f"|{bundle['label']}|{family}|{a['rescue']}/{a['harm']}|{h['rescue']}/{h['harm']}|{a['net_rescue']}/{h['net_rescue']}|{a['acquisitions']}/{h['acquisitions']}|{a['mean_action_blocks']:.2f}/{h['mean_action_blocks']:.2f}|")
    lines += ['', '## 低候选质量与已付费成对排序', '',
              '低候选AUC/Brier只用97候选的留场景外预测；旧报告的candidate_metrics混合97/165，因此这里从冻结PREDICTIONS重新计算97指标。排序准确率仅在结局不同的14对上检查，包括未实际触发获取的离线诊断对；这些未获取的165信息不进入退出决定。', '',
              '|流程|输入|97 AUC 全部/后续|97 Brier 全部/后续|成对排序正确/结局不同对数|救回对正确|伤害对正确|',
              '|---|---|---:|---:|---:|---:|---:|']
    for bundle in bundles:
        for family in FAMILIES:
            predictions = family_predictions(bundle, family)
            history = [r for r in predictions if r['index'] > 0]
            a = metrics([r['low_success'] for r in predictions], [q97(bundle, r) for r in predictions])
            h = metrics([r['low_success'] for r in history], [q97(bundle, r) for r in history])
            discordant = [r for r in predictions if r['delta_sr'] != 0]
            correct = sum(direction(bundle, r) * r['delta_sr'] > EPS for r in discordant)
            rescue = [r for r in discordant if r['delta_sr'] > 0]
            harm = [r for r in discordant if r['delta_sr'] < 0]
            rc = sum(direction(bundle, r) > EPS for r in rescue)
            hc = sum(direction(bundle, r) < -EPS for r in harm)
            lines.append(f"|{bundle['label']}|{family}|{fmt(a['auc'])}/{fmt(h['auc'])}|{fmt(a['brier'])}/{fmt(h['brier'])}|{correct}/{len(discordant)}|{rc}/{len(rescue)}|{hc}/{len(harm)}|")
    lines += ['', '## 补充数据与表示变化分别发生了什么', '',
              '下表固定输入family，分别比较旧PCA3→full paired-only、full paired-only→full augmented。正的净救回差表示更多净救回；负的获取次数差表示更少付费。第一项同时改变表示和两头训练，不能单独归因于取消PCA；第二项仅给退出头加入普通97监督，排序头数据不变。', '',
              '|比较|输入|全部净救回差|后续净救回差|获取次数差|平均block差|', '|---|---|---:|---:|---:|---:|']
    for before, after in zip(bundles, bundles[1:]):
        for family in FAMILIES:
            ba, bh = row_summary(family_model(before, family))
            aa, ah = row_summary(family_model(after, family))
            lines.append(f"|{before['label']}→{after['label']}|{family}|{aa['net_rescue']-ba['net_rescue']:+d}|{ah['net_rescue']-bh['net_rescue']:+d}|{aa['acquisitions']-ba['acquisitions']:+d}|{aa['mean_action_blocks']-ba['mean_action_blocks']:+.2f}|")
    lines += ['', '## 第一个预定外折的CPU预测头耗时', '',
              '只计单样本CPU标准化、kernel和logistic预测，排除GPU特征提取、传输、video prefill、模拟器与文件IO；不得当成完整inference耗时。旧PCA3没有同口径头耗时。', '',
              '|流程|输入|留出场景|退出头 mean/p95 ms|付费排序 mean/p95 ms|', '|---|---|---|---:|---:|']
    for bundle in bundles[1:]:
        for family in FAMILIES:
            fold = family_model(bundle, family)['folds'][0]
            timing = fold['cpu_single_sample_timing']
            acquisition, ranking = timing.get('acquisition', {}), timing.get('paid_pair_ranking', {})
            lines.append(f"|{bundle['label']}|{family}|{fold['held_out_group']}|{fmt(acquisition.get('mean_ms'))}/{fmt(acquisition.get('p95_ms'))}|{fmt(ranking.get('mean_ms'))}/{fmt(ranking.get('p95_ms'))}|")
    lines += ['', '## 普通97候选：来源后端分层', '',
              '仅augmented模型的补充候选留场景外预测。后端是来源动作实际执行后端，不是本轮特征重放后端。普通候选没有165结局，不能计算其救回，也不能从其获取率推出部署速度。', '',
              '|输入|来源后端|候选/场景|成功候选|AUC|Brier|阈值0.5请求高预算|', '|---|---|---:|---:|---:|---:|---:|']
    ordinary_by_id = {row['state_id']: row for row in supplemental_cases['rows']}
    backends = sorted({r['source_backend'] for r in ordinary_by_id.values()})
    for family in FAMILIES:
        predictions = family_predictions(augmented, family, 'ordinary')
        for backend in ['全部'] + backends:
            subset = predictions if backend == '全部' else [r for r in predictions if ordinary_by_id[r['state_id']]['source_backend'] == backend]
            m = metrics([r['low_success'] for r in subset], [q97(augmented, r) for r in subset])
            n_groups = len({r['group'] for r in subset})
            lines.append(f"|{family}|{backend}|{len(subset)}/{n_groups}|{sum(r['low_success'] for r in subset)}|{fmt(m['auc'])}|{fmt(m['brier'])}|{sum(r['acquired'] for r in subset)}|")
    lines += ['', '## 两个后续plan救回样本的定位', '',
              '两例均是真实来源97失败、165成功。旧版使用q165>q97比较，新版使用独立排序偏好pref165>0.5；两者不是同一个标度。表中未获取时的q165/pref仅用于离线排错，线上不会读取。', '',
              '|样本|流程|输入|q97|旧版q165|新版pref165|获取165|选165|结果/错过原因|', '|---|---|---|---:|---:|---:|---|---|---|']
    examples = (('handover_block', 3, 1), ('hanging_mug', 8, 6))
    for task, scene, index in examples:
        for bundle in bundles:
            for family in FAMILIES:
                matches = [r for r in family_predictions(bundle, family) if (r['task'], r['scene'], r['index']) == (task, scene, index)]
                if len(matches) != 1 or matches[0]['delta_sr'] != 1:
                    raise ValueError(('Expected unique historical rescue', task, scene, index))
                row = matches[0]
                reason = ('未获取：97被判足够好' if not row['acquired'] else
                          '已获取但排序未选165' if not row['selected_high'] else '正确选中可救回候选')
                high = row['high_score_offline'] if bundle['old'] else None
                preference = None if bundle['old'] else row['paid_pair_preference_offline']
                lines.append(f"|{task}/{scene}/p{index}|{bundle['label']}|{family}|{fmt(q97(bundle,row),6)}|{fmt(high,6)}|{fmt(preference,6)}|{'是' if row['acquired'] else '否'}|{'是' if row['selected_high'] else '否'}|{reason}|")
    lines += ['', '## 描述性阈值0.25与0.75', '',
              '以下全部展示，不依据这些结果替换0.5或挑选模型。', '',
              '|流程|输入|阈值|全部救回/伤害|后续救回/伤害|获取165 全部/后续|平均block 全部/后续|', '|---|---|---:|---:|---:|---:|---:|']
    for threshold in (.25, .75):
        for bundle in bundles:
            for family in FAMILIES:
                a, h = row_summary(family_model(bundle, family), threshold)
                lines.append(f"|{bundle['label']}|{family}|{threshold}|{a['rescue']}/{a['harm']}|{h['rescue']}/{h['harm']}|{a['acquisitions']}/{h['acquisitions']}|{a['mean_action_blocks']:.2f}/{h['mean_action_blocks']:.2f}|")
    lines += ['', '## 固定结论与证据边界', '',
              f"报告主模型：augmented/world_action，阈值0.5，筛查{'通过' if passed else '未通过'}。固定入口条件：全部净救回>0、后续plan净救回>0、保存状态平均block<165。",
              f"探索性候选：{selected or '无'}；符合入口条件的family按预定优先级为：{', '.join(selection['eligible_families']) or '无'}。这是对原结果candidate_selection的校验与转述，不是重新搜索。",
              '即使候选通过，也仍需固定模型/阈值后在新场景完整rollout测试SR与真实规划耗时。当前标签对应当前候选后固定97的延续，不能直接推出反复动态决策的闭环结果。',
              '所有学习输入均来自真实来源动作及当前/共享前缀状态表示，重放动作与terminal hidden不沿用来源结局。训练样本按结局平衡且场景少，质量分数不可直接当作部署成功概率。', '',
              '## 输入hash', '', '本次汇总读取以下冻结结果与配置；没有写入它们。', '',
              '|文件|SHA256|', '|---|---|']
    for filename, digest in sorted(input_hashes.items()):
        lines.append(f'|{filename}|`{digest}`|')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--old-root', type=Path, default=OLD)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root, old = args.root.resolve(), args.old_root.resolve()
    sources = {}

    def load(path):
        value = read(path)
        sources[str(path)] = sha(path)
        return value

    paired_cases = load(old / 'CASES.json')
    supplemental_cases = load(root / 'SUPPLEMENT_CASES.json')
    protocol = load(root / 'ANALYSIS_PROTOCOL.json')
    bundles = []
    for label, folder, is_old in (('旧PCA3', old / 'results', True),
                                  ('full paired-only', root / 'results_paired_only', False),
                                  ('full augmented', root / 'results_augmented', False)):
        bundles.append(dict(label=label, old=is_old, results=load(folder / 'RESULTS.json'),
                            predictions=load(folder / 'PREDICTIONS.json')))
    complete_path = root / 'jobs/COMPLETE.json'
    if complete_path.exists():
        complete = load(complete_path)
        for mode in ('paired', 'augmented'):
            folder = 'results_paired_only' if mode == 'paired' else 'results_augmented'
            if sha(root / folder / 'RESULTS.json') != complete[mode + '_results_sha256']:
                raise ValueError('Completed result digest mismatch')
    sources[str(Path(__file__).resolve())] = sha(__file__)
    report = render(bundles, paired_cases, supplemental_cases, protocol, sources)
    for path, digest in sources.items():
        if sha(path) != digest:
            raise ValueError(('Input changed while summarizing', path))
    output = args.output or root / 'COMPARISON_ZH.md'
    if output.resolve() in {Path(name).resolve() for name in sources}:
        raise ValueError('Cannot overwrite an input artifact')
    output.write_text(report)
    selection = bundles[-1]['results']['rollout_candidate_selection']
    primary = bundles[-1]['results']['primary_conclusion']
    print(json.dumps(dict(report=str(output), primary=primary, fixed_candidate_selection=selection),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
