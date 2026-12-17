"""Narrative rewrite: BAC origin -> transfer questions -> adaptation -> dynamic budgets."""
import copy
prior_deck=deck
deck=[]
BAC='https://arxiv.org/html/2506.13456v1'
BACCODE=str(ROOT/'audit_runs/full_bac_20261021_v1/official_reference')

def reset_text(e,t):
    e['text']=t;e['lines']=wrap(t,e['size'],e['w']-4,e['bold'])

def reuse(n,title,subtitle,kind,claim=None):
    s=copy.deepcopy(prior_deck[n-1]);s.title=title;s.kind=kind
    for e in s.els:
        if e['type']=='text':
            if e['y']==35:reset_text(e,'BAC × FASTWAM   /   '+kind)
            elif e['y']==84:reset_text(e,title)
            elif e['y']==151:reset_text(e,subtitle)
            elif e['y']==631 and claim:reset_text(e,claim)
    deck.append(s);return s

# 1: Lead with the research argument, not a catalogue of experiment details.
s=slide('从 BAC 到 FastWAM：共享调度，再走向动态预算',
        '研究主线：BAC 原有设定 → WAM 迁移问题 → 已有改动与证据 → 下一步。',
        'RESEARCH STORY','2026-10-25 · v3 · 本版按研究问题重组；v1 / v2 保留。',
        '已有实现：多任务平均相似度、整层 residual ACS、固定表编译执行。已有证据：同任务跨episode离线可用和计时收益。未完成：动态预算选择、FastWAM未校准任务验证、规模化SR。')
for x,n,t,body,c in [(65,'01','BAC 原始方案','任务内校准\n子模块 ACS + BUA\n给定预算，固定执行表',BLUE),
                      (477,'02','FastWAM 已做','多任务共享统计\n整层 residual 调度\nGlobal50：1.37× 加速',TEAL),
                      (889,'03','下一步研究','保留共享调度表库\n根据当前状态选预算\n验证闭环与净加速',ORANGE)]:
    s.t(x,240,300,65,n,45,c,True);s.t(x,323,330,49,t,30,c,True)
    s.ln(x,385,x+325,385,LINE);s.t(x,416,330,136,body,24,INK)
s.ln(399,351,455,351,BLUE,2,True);s.ln(811,351,867,351,TEAL,2,True)
s.claim('核心问题：如何把任务内的固定缓存方案，变成多任务策略可用的计算分配机制？')

# 2: BAC's original scope. No claim that it is unconditional or not a policy.
s=slide('BAC 原先加速的是机器人 Diffusion Policy',
        '主要实验模型是 Transformer 版 Diffusion Policy（DP-T），目标是减少动作去噪计算。',
        '01 · BAC 原始场景','BAC 原文 §3.1、§4.1；论文版本 arXiv:2506.13456v1。',
        BAC+'\n主实验：DP-T；Robomimic、Push-T、Multimodal Block Pushing、Kitchen。论文称可接入VLA，但不应把主实验写成现代WAM或VLA实证。DP-T也是条件策略，也在rollout中反复规划。')
s.node(66,250,240,83,'当前观测\n机器人任务',LIGHT,LINE,24)
s.node(379,250,493,83,'DP-T：多步去噪生成动作',BLUEP,BLUE,27,BLUE,True)
s.node(947,250,266,83,'动作序列\n执行后再次规划',LIGHT,LINE,24)
s.ln(306,291,371,291,BLUE,2,True);s.ln(872,291,939,291,BLUE,2,True)
s.t(70,386,1100,37,'BAC 利用的冗余：同一个 block 在不同去噪步的输出可能相似。',26,INK,True)
for x,t in [(70,'Robomimic'),(365,'Push-T'),(660,'Block Pushing'),(955,'Kitchen')]:
    s.node(x,470,255,56,t,LIGHT,None,23,MUT)
s.claim('原始设定已有观测条件和重复规划；我们的切入点是调度的共享范围与预算分配。')

# 3: The original offline pipeline and fixed deployment contract.
s=slide('BAC：同一任务跨 episode 共享离线调度表',
        '固定 checkpoint、任务与预算；不同 episode（环境 / 采样 seed 可不同）复用同一张表。',
        '01 · BAC 原始方法','BAC §3.2–3.4、附录 A.6、A.8–A.9；官方调度代码。',
        BAC+'\n'+BACCODE+'\n原文依据同任务episode同质性离线生成一次调度；附录列出Lift、Square等任务的不同更新表。是原文采用的校准/实验设定，不等于算法禁止全局校准。预算M/S为给定配置，BUA可能增加更新。')
label(s,'a','离线：固定 checkpoint 与任务，收集特征并生成调度',65,217,w=1145)
nodes=[(67,270,209,'任务内特征\ncosine / L1',LIGHT,INK),(330,270,211,'给定预算\nACS 选位置',BLUEP,BLUE),(596,270,245,'BUA 协调\n上游与 FFN',BLUEP,BLUE),(897,270,315,'该任务执行表\n每个 block 的更新步',PALE,TEAL)]
for x,y,w,t,col,tc in nodes:s.node(x,y,w,95,t,col,LINE,23,tc,True)
for a,b in [(276,330),(541,596),(841,897)]:s.ln(a,318,b-8,318,TEAL,2,True)
label(s,'b','在线：同一任务的不同 episode，使用相同更新 / 复用规则',65,418,w=1145)
for i in range(3):
    x=111+i*381;s.node(x,478,293,76,f'episode {i+1} · seed {chr(65+i)}\n使用同一张调度表',LIGHT,LINE,22)
s.claim('共享调度规则；每次规划重建 residual。更换 checkpoint 后需重新确认调度。')
s.notes+='\n此页 seed 指环境初始化或动作采样的随机种子；不是训练seed。图中episode A/B/C为共享规则的概念示意，不是声称原文验证了某三个具体seed。共享表不共享缓存张量；当前checkpoint和预算是使用前提。'

# 4: Explain ACS and BUA before treating them as design choices.
s=slide('ACS 选更新位置；BUA 修正子模块间的误差传播',
        '两个组件解决不同问题：哪里重算，以及哪些上游 block 需要一起重算。',
        '01 · BAC 两个组件','BAC §3.2、§3.3、§3.4；下方为机制示意，不是实际调度。',
        BAC+'\nACS: given budget, dynamic programming with feature similarity objective. BUA: use mean pairwise L1 to select top-k error-prone upstream blocks; union downstream FFN update steps into their update sets. More updates can change realized computation. User-mentioned AUC was not found as a required BAC component; use the paper\'s exact component names.\n'+BACCODE)
s.t(65,226,532,48,'ACS：预算 → 各 block 的更新步',27,BLUE,True)
s.t(65,293,525,65,'例如 8 步允许更新 3 次\n动态规划选择分段与缓存来源',22,MUT)
for i in range(8):
    xx=67+i*65;fresh=i in [0,3,6]
    s.node(xx,390,53,56,'算' if fresh else '用',TEAL if fresh else BLUEP,None,23,WHITE if fresh else BLUE,True)
    s.t(xx,455,53,30,str(i+1),17,MUT,align='center')
s.t(65,515,530,63,'依据 cosine 相似度；预算是输入\n不是为每次规划自动决定预算',22,INK)
s.ln(624,232,624,574,LINE)
s.t(674,226,539,48,'BUA：更新 FFN 前，补算上游',27,BLUE,True)
s.node(680,321,219,73,'高误差上游 block\n原本可能复用',LIGHT,LINE,22)
s.node(970,321,237,73,'下游 FFN\n本步需要更新',BLUEP,BLUE,22,BLUE,True)
s.ln(899,358,962,358,BLUE,2,True)
s.node(680,437,527,66,'BUA：把相关更新步并入上游调度',PALE,TEAL,22,TEAL,True)
s.t(682,530,525,48,'控制误差传播，也可能增加重算次数。',22,INK)
s.claim('我们保留 ACS 思想；是否保留子模块粒度与 BUA，应由 FastWAM 实测决定。')

# 5: Existing verified implementation schematic.
reuse(4,'引入 FastWAM 后，加速对象变成世界条件下的动作专家',
      '当前路径：视频侧每个 chunk 做一次 prefill，动作专家读取固定 K/V，完成 10 步去噪。',
      '02 · 迁移到 FASTWAM',
      '固定视频 K/V 明确了动作侧缓存边界；它本身还不是新的调度算法。')

# 6: The research pivot and the responses form the narrative spine.
s=slide('迁移后，需要重新回答三个问题',
        '这些是 BAC 原有设定在 FastWAM 多任务部署中的扩展问题；并非都由 WAM 首次产生。',
        '02 · 新问题与响应','依据 BAC 原文设定、FastWAM 代码和本项目移植实验。',
        BAC+'\n'+str(LATEST/'GLOBAL50_METHOD_AND_EVALUATION_ZH.md')+'\n不把BAC声称为只能用于单任务，也不宣称固定条件或多次规划是WAM独有。跨任务全局表、缓存粒度选择为已做适配；状态预算为待验证提案。')
for x,t in [(67,'迁移问题'),(567,'我们的响应'),(1057,'当前状态')]:s.t(x,225,425 if x<1000 else 160,39,t,24,INK,True)
s.ln(65,277,1215,277,INK)
rows=[('任务专属表如何服务多任务策略？','多任务校准 → 一张共享表','已实现',TEAL),
      ('子模块 ACS + BUA 的延迟收益如何？','整层 residual + 固定图执行','已实测',TEAL),
      ('同一 rollout 每次规划都应使用 50% 吗？','状态感知 → 动态选择缓存预算','下一步',ORANGE)]
for i,(q,a,st,c) in enumerate(rows):
    yy=310+i*96;s.t(67,yy,464,73,q,24,INK,True);s.t(567,yy,446,73,a,24,c,True)
    s.t(1057,yy+4,157,48,st,23,c,True);s.ln(65,yy+79,1215,yy+79,LINE)
s.claim('研究递进：先证明共享调度可用，再选择合适粒度，最后让每次规划使用合适预算。')

# 7: Direct before/after of calibration scope; no fabricated per-task baseline.
s=slide('改动一：从任务内校准，扩展为多任务共享调度',
        '平均的是相似度统计；每个新 action chunk 的 residual 仍然从自身计算中建立。',
        '03 · 已做的改动','BAC 附录 A.6 / A.8；本项目 calibration、protocol.py、global50.json。',
        BAC+'\n'+str(LATEST/'global50.json')+'\n36states=12tasks x 3positions, one calibration episode per task. Test episodes differ, tasks overlap. No direct per-task-vs-global quality/cost ablation yet; do not claim global dominates or removes all calibration needs.')
label(s,'a','BAC 原文：按任务得到更新表',65,219)
for i,task in enumerate(['A','B','C']):
    yy=285+i*86;s.node(72,yy,182,52,f'任务 {task}',LIGHT,LINE,22)
    s.ln(254,yy+26,318,yy+26,BLUE,1.7,True);s.node(327,yy,221,52,f'该任务的调度表',BLUEP,LINE,22,BLUE)
s.ln(611,231,611,572,LINE)
label(s,'b','我们的 FastWAM：共享统计与调度',660,219)
s.node(672,291,528,66,'12 个任务 × 前 / 中 / 后 = 36 状态',LIGHT,LINE,23)
s.ln(936,357,936,389,TEAL,1.7,True)
s.node(672,397,528,66,'平均 cosine → 全局相似度统计',PALE,TEAL,23,TEAL,True)
s.ln(936,463,936,495,TEAL,1.7,True)
s.node(672,503,528,66,'给定 50% 预算 → ACS → 共享执行表',PALE,TEAL,23,TEAL,True)
s.claim('已证明在已校准的 12 个任务、其他 episode 上可用；尚未证明优于任务专属表。')

# 8: A concrete mechanism change, while keeping attribution to ACS.
reuse(5,'改动二：将调度单元改成整层 residual',
      '沿用 ACS 选择更新位置；Global50 将 attention、cross-attention、FFN 作为一个缓存单元。',
      '03 · 已做的改动',
      'Global50 不使用 BUA；固定调度配合 Compile + CUDA Graph，residual 每个 chunk 重建。')
deck[-1].notes+='\n工程适配，不宣称发明ACS。整层内部算或复用一致，但跨层误差仍可能传播；不声称理论上消除BUA处理的问题。Compile+Graph也用于Full，收益比较扣除了该实现差异。'

# 9: The actual table demonstrates what the adaptation means operationally.
reuse(8,'改动后的产物：一张共享的 10 × 30 执行表',
      '相同表用于多个输入；每个去噪步复用层数不同，全部 10 次 scheduler 更新保留。',
      '03 · 实际执行表')

# 10: Empirical reason for choosing the adaptation, not theoretical superiority.
reuse(11,'为什么采用整层方案：完整 BAC 移植没有更快',
      '同批实验：子模块 ACS / ACS + BUA 偏差略低，整层 Global50 延迟更低；预算未严格匹配。',
      '04 · 方案选择证据',
      '这支持当前配置下选择整层 Global50；不能据此宣称 BUA 无用或整层普遍更优。')

# 11: Current best measured result, after the preceding design rationale.
reuse(10,'选定方案在优化后的 Full 上再加速 1.37×',
      '最新 FastWAM 评估：共享 Global50；Full 与缓存版本使用相同的编译、图执行及视频刷新设置。',
      '04 · 当前结果')

# 12: Precisely answer what the evidence establishes.
reuse(9,'这些实验支持了什么，仍缺什么？',
      '共享调度已在同任务、不同 episode 的 409 个记录状态上评估；尚无规模化闭环 SR 结论。',
      '04 · 证据边界',
      '已支持共享方案可用；还需任务专属表对照、FastWAM 未校准任务与规模化闭环测试。')

# 13: Make the unresolved static-budget contract tangible.
s=slide('剩下的问题：固定 Global50 给每次规划相同额度',
        '已有方法解决了“用哪张共享表”；下一步问“当前输入允许省掉多少计算”。',
        '05 · 动态预算动机','概念示意；下方动态比例不是已测结果，也不是手工规定的轨迹阶段规则。',
        '同一rollout的不同输入可能具有不同缓存敏感度，但本项目尚未量化该差异。重复规划和动态计算并非WAM独有。不要把前中后时刻直接等同于难度。动态比例仅说明拟议接口。')
xs=[263,503,743,983]
for i,x in enumerate(xs):s.t(x,226,184,36,f'规划 {i+1}',24,INK,True,'center')
s.t(66,316,175,50,'当前固定',26,TEAL,True)
s.t(66,453,175,50,'拟议动态',26,ORANGE,True)
for i,x in enumerate(xs):
    s.node(x,309,184,65,'50%',PALE,TEAL,31,TEAL,True)
    s.node(x,446,184,65,['75%','25%','50%','Full'][i],AMBER,ORANGE,31,ORANGE,True)
    if i<3:
        s.ln(x+184,342,x+229,342,TEAL,1.5,True);s.ln(x+184,479,x+229,479,ORANGE,1.5,True)
s.t(264,545,912,43,'比例表示可跳过位置中的缓存份额；动态行仅用于展示决策形式。',20,MUT)
s.claim('待验证假设：预算敏感度随状态变化，合理分配可在相同平均成本下获得更好质量。')

# 14: Connect the future method to the already-built scheduler.
reuse(13,'下一步：不重做 ACS，增加每次规划的预算选择器',
      '离线由同一相似度统计生成多个预算的表；在线用低成本信号选择一张，再执行固定图。',
      '05 · 拟议系统',
      '新增的是状态 → 预算的决策；ACS 继续负责预算 → 更新位置，选择器成本必须计入。')

# 15: A testable sequence, including a stop criterion.
reuse(15,'先证明动态预算值得做，再设计指标和闭环评估',
      '目标是在相同平均计算量下改善质量，或在相近 SR 下减少完整调用延迟。',
      '05 · 下一步实验')
deck[-1].notes+='\n补充当前适配的关键对照：任务专属相似度表 vs 多任务全局表；整层 vs 子模块在匹配计算/延迟下比较。后续预算选择可利用世界表示、机器人状态或浅层probe；均需防止测试泄漏。'

# 16: Meeting takeaway organized by attribution, demonstrated adaptation, next claim.
s=slide('对外的研究表述：已有适配，下一步验证动态分配',
        '贡献链应由实验逐段支撑：可共享 → 可高效执行 → 可按状态分配。',
        'MEETING TAKEAWAY','实证依据见讲者备注；原始 ACS / BUA 归属 BAC，动态预算仍为研究提案。',
        BAC+'\n'+str(LATEST/'RESULTS.json')+'\n当前不是已完成的新算法论文。共享表还缺task-specific对照；FastWAM未校准任务和大规模SR未完成。未来新颖性需与SAG、D3P、DiCache等区分，不能仅声称首次动态缓存。')
rows=[('继承 BAC','利用去噪中的特征冗余；用 ACS 选择更新位置。',BLUE),
      ('我们已做','多任务共享统计 + 整层 residual + 编译执行；\nGlobal50 在优化 Full 上达到 1.37×。',TEAL),
      ('接下来做','从固定 50% 走向状态感知预算；\n证明计算分配的净收益，并完成闭环验证。',ORANGE)]
for i,(tag,body,c) in enumerate(rows):
    yy=240+i*116;s.t(67,yy,210,48,tag,29,c,True)
    s.t(299,yy,910,84,body,27,INK);s.ln(65,yy+99,1214,yy+99,LINE)
s.claim('拟议方向：面向 FastWAM 多任务规划，将共享缓存调度扩展为状态感知的预算分配。')

# Keep details available for collaborator questions without interrupting the argument.
reuse(6,'附录 A｜36 个校准状态如何生成全局统计',
      '12 个任务各取一个校准 episode 的前 / 中 / 后状态；平均跨步 cosine，不平均 residual。',
      'APPENDIX · CALIBRATION')
reuse(7,'附录 B｜ACS 怎样把预算变成执行调度',
      '固定每层允许的更新次数，动态规划最大化从最近更新位置复用的累计相似度。',
      'APPENDIX · ACS')
reuse(12,'附录 C｜视频侧直接复用旧 K/V 的收益有限',
      'FastWAM 当前路径每个 chunk 只做一次视频 prefill；直接降低刷新频率会带来明显动作偏差。',
      'APPENDIX · VIDEO')
reuse(17,'附录 D｜Motus 提供了另一种结构上的迁移证据',
      '联合视频 / 动作 diffusion 需要不同的缓存边界；本次使用全局子模块 ACS。',
      'APPENDIX · MOTUS')

# Additional non-claim evidence for reviewers; preserve the previous artifact hashes.
predecessor=ROOT/'audit_runs/bac_fastwam_presentation_20261025_v2'
(OUT/'predecessor_v2_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in predecessor.iterdir() if p.is_file()},indent=2))
(OUT/'narrative_and_claims.txt').write_text('''v3 narrative: BAC original policy setting and ACS/BUA -> FastWAM transfer questions -> shared calibration and whole-layer adaptation -> measured evidence -> dynamic per-planning-call budget.

Attribution: ACS and BUA are BAC components. The original paper uses task-specific calibration and emphasizes within-task episode similarity; it does not prove that cross-task calibration is impossible.
Implemented adaptation: pooled similarity statistics from 36 states across 12 tasks; whole-layer residual scheduling with ACS, without BUA in Global50; fixed schedules with Compile/CUDA Graph.
Evidence: 409 offline states from other episodes of the same 12 tasks; optimized Full 58.73 ms, Global50 42.95 ms; paired mean first-8x14 action RMSE 0.002904.
Not established: superiority to task-specific tables; matched-cost superiority to submodule BAC; unseen-task FastWAM performance; large-scale closed-loop success preservation.
Proposed next step: observation/world-state or shallow-probe features select a budget from a precomputed schedule bank. First quantify the oracle upper bound, then train/design the selector and evaluate net latency and SR.
Terminology: BAC's components are ACS and BUA. The user's AUC term was queried; AUC is not described as a prerequisite because no such requirement was found in the paper.
''')
