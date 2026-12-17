"""Summarize completed, frozen CPU analyses; no model fitting."""
from pathlib import Path
import hashlib
import json
import time

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    summary=read(ROOT/'results/CLASSIFIER_SUMMARY.json')
    full=read(ROOT/'results/CLASSIFIER_RESULTS.json')
    exp=read(ROOT/'explore/EXPLORATION.json')
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
    names={'phase':'阶段基线','task_phase':'任务＋阶段基线','video_static':'阶段＋视频静态读出',
           'routing_mi':'阶段＋读取互信息','world_action_heads':'阶段＋分 head 世界读取',
           'history_phase':'阶段＋上一预算基线','history_video':'基线＋视频历史变化',
           'history_world_action':'基线＋分 head 世界—动作变化'}
    lines=['# 互信息、相似度、聚类与分类器：CPU 探索结果','',
      '已完成 8 组特征的互信息／相似度／聚类，以及固定线性、二次 logistic 的按场景留出预测。没有新增 GPU 推理或 rollout。',
      '**出现可追的多变量结构，但尚未得到稳定的逐 inference 预算选择器。** 全局聚类中，分 head 世界—动作历史特征把 2 个救回和 9 个无变化状态聚到同一簇，6 个有害状态均在簇外；这个簇使用全部开发状态拟合，不能直接算泛化效果。','',
      '## 输入和评价范围','',
      '42 个状态来自 10 个 task/scene：7 救回、7 有害、28 无变化。32 个有历史状态只有 5 个 scene、2 个任务：2 救回、6 有害、24 无变化。10 个首 plan 不填历史零值，静态与历史两队列分别分析。',
      '本轮使用已保存的注意力权重、QKV 统计量和历史变化图，保留固定各层段／head／相机特征；完整原始 Q/K/V 向量此前没有保存。下面结论针对这些读出和固定模型，不能扩展成原始 QKV 没有信息。',
      '读取互信息新特征为 I(query或head;世界token或相机)，由每个状态的注意力分布定义，单位 nats；它与 I(信号;预算收益标签) 不同，也不是估计潜变量 I(Q;K)。独立／完全对应／缩放／置换的数值检查通过。','',
      '## 分类器结果','',
      '每次留出整个 task/scene；同场景不同 plan 和不同预算分支不能跨训练／测试。标准化与 PCA 只在训练折拟合，世界信号最多保留 3 个 PC；阶段等控制列单独保留。固定 L2 λ=1、阈值 0.5，不按结果调参。二次模型保留平方和交互项。任务 one-hot 基线只跑线性，避免冗余二次项。',
      '训练先按场景等权，再平衡两类，输出分数不是实际救回概率。AUC/AP 是开发集交叉验证，不是独立验证或 SR；这些标签此前已参与多轮探索。','',
      '|队列|特征|模型|AUC|AP|场景等权 AUC|识别救回|误升有害|误升无变化|',
      '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['model'] not in ('linear_logistic','quadratic_logistic'):continue
        lines.append(f"|{'42静态' if row['cohort']=='all' else '32历史'}|{names[row['family']]}|{'线性' if row['model']=='linear_logistic' else '二次'}|{row['auc']:.3f}|{row['ap']:.3f}|{row['scene_auc']:.3f}|{row['rescue_tp']}/{row['rescue_total']}|{row['harm_fp']}/{row['harm_total']}|{row['tie_fp']}/{row['tie_total']}|")
    lines += ['',
      '全 42 状态的阶段、视频静态、读取 MI、分 head 世界读取四个线性模型，在 0.5 下选中完全相同的 10 个首 plan（5 救回＋1 有害＋4 无变化），均未识别两个中途救回。不能把约 0.8 的 AUC 当成已解决逐 plan 动态预算。',
      '视频静态二次模型保留 4 个首 plan 救回、0 有害、1 无变化；它少识别一个救回，换来更少误升。这是一个首计划筛选的有限线索，完整表保留这个权衡，不能选择它作为总体最优结论。',
      '历史世界—动作线性模型相对阶段＋上一预算基线，将无变化误升从 12 降到 9，但救回仍是同一个 handover p1，mug8 p6 仍遗漏。状态等权 AUC 0.55，场景等权 AUC 0.323；二次模型更差。世界特征组含阶段控制，不含任务 one-hot，因此本轮不是严格的任务条件增量检验。','',
      '|历史特征／模型|handover p1 救回分数|mug8 p6 救回分数|','|---|---:|---:|']
    for family in full['families']:
        if family['cohort']!='history':continue
        for model in family['models']:
            if model['model'] not in ('linear_logistic','quadratic_logistic'):continue
            pos=[p for p in model['predictions'] if p['delta_sr']==1]
            assert len(pos)==2
            lines.append('|'+names[family['family']]+'/'+model['model']+'|'+'|'.join(f"{p['oof_probability']:.4f}" for p in pos)+'|')
    lines += ['', '## 相似度与无监督聚类','',
      '对各组世界信号去掉追加的阶段控制列后，做全队列无标签标准化／PCA；固定 k=3、20 个初始化，只按簇内平方距离选解。相似度含 PCA 欧氏距离及标准化特征余弦，最近邻排除同场景。这些全局坐标只用于描述，不交给分类器。','',
      '|特征|三个簇（救回 / 有害 / 无变化）|三个 PC 解释方差|','|---|---|---:|']
    for name in ['video_static','routing_mi','world_action_heads','history_video','history_world_action']:
        geom=exp['families'][name]['geometry'];parts=[]
        for c in geom['clustering']['composition']:
            z=c['labels'];parts.append(f"C{c['cluster']}: {z.get('1',0)} / {z.get('-1',0)} / {z.get('0',0)}")
        lines.append(f"|{names[name]}|{'；'.join(parts)}|{geom['pca']['total_explained_variance']:.1%}|")
    lines += ['',
      '读取 MI 的一个簇恰好是 10 个首 plan，显示它也强烈反映执行阶段。历史世界—动作特征的 11 状态簇包含全部两个救回且没有有害，是值得检验的结构；不过 rescue 的跨场景最近邻多数仍是无变化状态。',
      '下面是 3D 聚类的前两 PC 投影。绿色救回、红色有害、灰色无变化；方形为首 plan。二维重叠不等于三维簇相同。','',
      '![固定特征的探索几何](results/GEOMETRY.png)','',
      '## 信号与标签的互信息','',
      '类别数不超过 3 的特征直接编码；其余固定三分位分箱，保留 ties。计算经验 MI（bits），同时枚举保留各场景正例数量的全部不同标签配置，并对多列搜索使用候选最大值参考。',
      '全 42 队列只有 18 种二分类标签配置，32 历史队列只有 8 种。相邻 plan 的阶段交换性本身未成立，参考尾部比例不当作正式显著性 p 值；不能伪造 1000 次重复置换来获得更小数值。',
      '全队列最高世界候选经验 MI 0.3167 bits，候选最大值参考尾部比例 0.9444；历史最高 0.1117 bits，对应比例 1.0。这批样本中未找到稳定突出的单列 MI 候选，不能由此推出联合特征或原始 QKV 无信息。','',
      '## 对下一步的约束','',
      '本轮将“可能多个特征组合才有效”实际做成了可复核分析，也发现了历史世界—动作的聚类结构。需要进一步检查结构能否跨场景保留，尤其两个中途救回分属不同任务、每次留出一个正例场景后只剩另一个正例训练。不要把全队列聚类后选中的簇直接用于宣称 SR 提升。',
      '若这类结构能在新增独立场景保留，再训练预算选择器并评估完整 rollout 的 SR、实际平均预算与延迟。目前没有新增 rollout 结果。','',
      '方法口径参考：[离散互信息定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html)、[训练内预处理与数据泄漏](https://scikit-learn.org/stable/common_pitfalls.html)、[分组交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html)。实际实现使用现有 NumPy/SciPy，未安装额外依赖。','',
      '完整产物：[分类器逐状态 OOF](results/classifier_oof_predictions.csv)、[全部 MI 列](explore/mi_features.csv)、[聚类／相似度 JSON](explore/EXPLORATION.json)、[固定协议](PROTOCOL.json)。','']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines))
    (ROOT/'results/BASE_ANALYSIS_COMPLETE.json').write_text(json.dumps(dict(status='complete',cpu_only=True,
        model_fits=120,feature_families=8,scalar_columns=1066,new_rollouts=0,
        source_manifest_sha256=sha(ROOT/'MANIFEST.json'),updated_unix=time.time()),indent=2)+'\n')


if __name__=='__main__':main()
