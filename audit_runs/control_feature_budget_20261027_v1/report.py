from experiment import *

assert checked(ROOT/'evaluation') and checked(ROOT/'interventions')
e=read(ROOT/'evaluation/RESULTS.json');p=read(ROOT/'interventions/RESULTS.json')
lines=['# 控制特征与动态缓存：第一轮诊断','',
    f"12任务；保留集{e['episodes']}个episode、{e['states']}个录制状态；单点干预{p['states']}个状态。",'',
    '本轮测量同输入动作偏差和隐藏特征干预，不测闭环SR或部署时延。各预算使用同一全局ACS调度库。',
    '训练/验证/保留episode偏移分别为20/240/400；PCA、SAE、BSF只在训练集拟合，参数与特征集合在验证后冻结。','',
    '|指标/方法|RMSE8均值|P99 RMSE8|平均层调用|','|---|---:|---:|---:|']
for name,m in e['methods'].items():lines.append(f"|{name}|{m['mean_rmse8']:.6f}|{m['p99_rmse8']:.6f}|{m['mean_layer_calls']:.2f}|")
lines+=['','预算惩罚在验证集上校准到接近165次调用；保留集实际成本以表中数值为准。不能把不同成本的RMSE直接解释成分配优势。',
    '同预算直方图的随机分配对照、逐任务结果、控制变量解码和eager/compiled后端差异详见evaluation/RESULTS.json。','',
    '|单点干预|RMSE8均值|相对Global50的RMSE降低|实际扰动RMS|','|---|---:|---:|---:|']
for name,m in p['arms'].items():lines.append(f"|{name}|{m['mean_rmse8']:.6f}|{m['rmse_reduction']['task_macro_mean']:.6f}|{m['mean_actual_delta_rms']:.6f}|")
lines+=['','BSF/SAE候选特征根据验证集的动作读出能力固定选择；此处不自动赋予抓取或恢复等语义。',
    'PCA/随机/SAE干预尝试匹配BSF逐token扰动能量；BF16量化导致的实际匹配误差在interventions/RESULTS.json中完整报告。',
    'Full隐藏状态仅用于离线干预，在线候选特征仅取预算决策前的公共前缀。',
    '即使动作偏差降低，也需要独立闭环实验验证增加计算是否改善成功率。第一轮训练语料远小于原论文。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('REPORT_WRITTEN',ROOT/'REPORT.md')
