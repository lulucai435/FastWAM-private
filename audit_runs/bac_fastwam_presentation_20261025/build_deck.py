"""Create an editable, self-contained OOXML presentation using only stdlib.

All text, heatmap cells, tables, charts and diagrams are native PowerPoint
shapes. This file only writes inside this presentation's output directory.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import json, zipfile, hashlib, unicodedata, math
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
W,H = 1280,720
C = dict(bg='F6F8FB',white='FFFFFF',ink='14263F',muted='5E6C80',teal='008C82',
         pale='E1F3EF',blue='5474C8',bluep='E9EEFA',orange='BA7022',orangep='FFF0DC',
         border='DCE3ED',light='EDF1F6',red='B04E53',dark='0D2038',dim='A9B8CF')
slides=[]

def width(s,size):
    total=0
    for ch in s:
        if unicodedata.east_asian_width(ch) in 'WF': f=1
        elif ch in 'ilI.,:;!|\' ': f=.30
        elif ch in 'MW@%': f=.88
        elif ch.isupper(): f=.66
        else: f=.55
        total+=f*size
    return total

def wrap(s,size,w):
    result=[]
    for raw in str(s).split('\n'):
        row=''
        for ch in raw:
            if row and width(row+ch,size)>w:
                result.append(row.rstrip()); row=ch.lstrip()
            else: row+=ch
        result.append(row)
    return result

def rect(s,x,y,w,h,fill,stroke=None,radius=False):
    s['els'].append(dict(kind='rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,radius=radius))

def text(s,x,y,w,h,t,size=24,color=None,bold=False,align='left',link=None):
    ls=wrap(t,size,w-4)
    # Explicit paragraphs make the .pptx and HTML preview share line breaks.
    s['els'].append(dict(kind='text',x=x,y=y,w=w,h=h,text=str(t),lines=ls,size=size,
        color=color or C['ink'],bold=bold,align=align,link=link))

def line(s,x,y,w,color=None): rect(s,x,y,w,1.4,color or C['border'])
def tag(s,x,y,label,color=None,bg=None,w=None):
    w=w or width(label,15)+28
    rect(s,x,y,w,29,bg or C['pale'],radius=True)
    text(s,x+12,y+5,w-24,20,label,15,color or C['teal'],True)

def new(title,sub='',section='METHOD',source='',notes='',dark=False):
    s=dict(title=title,sub=sub,section=section,source=source,notes=notes,els=[],dark=dark)
    slides.append(s)
    rect(s,0,0,W,H,C['dark'] if dark else C['bg'])
    rect(s,48,44,5,22,C['teal'])
    text(s,65,43,1100,25,section,15,C['dim'] if dark else C['muted'],True)
    text(s,48,89,1184,65,title,38,C['white'] if dark else C['ink'],True)
    if sub: text(s,50,160,1180,54,sub,20,C['dim'] if dark else C['muted'])
    return s

def panel(s,x,y,w,h,title,body='',accent='teal',size=22):
    rect(s,x,y,w,h,C['white'],radius=True)
    rect(s,x,y,5,h,C[accent])
    text(s,x+24,y+22,w-48,48,title,26,C[accent],True)
    if body: text(s,x+24,y+83,w-48,h-98,body,size)

def band(s,t,y=596,color='teal'):
    rect(s,48,y,1184,58,C['pale'] if color=='teal' else C['orangep'],radius=True)
    text(s,67,y+15,1146,35,t,22,C[color],True)

def table(s,x,y,widths,rows,rh=58,fs=20,highlights=()):
    for i,row in enumerate(rows):
        xx=x
        for j,(v,ww) in enumerate(zip(row,widths)):
            fill=C['ink'] if i==0 else (C['pale'] if i in highlights else (C['white'] if i%2 else C['light']))
            rect(s,xx,y+i*rh,ww-2,rh-2,fill)
            text(s,xx+13,y+i*rh+13,ww-26,rh-14,str(v),fs,
                 C['white'] if i==0 else C['ink'],i==0 or i in highlights)
            xx+=ww

def arrow(s,x,y,w=50,color=None):
    text(s,x,y,w,43,'→',32,color or C['teal'],True,align='center')

def source_path(rel): return str(ROOT/rel)

METHOD='audit_runs/fastwam_joint_budget_20261024_v1/GLOBAL50_METHOD_AND_EVALUATION_ZH.md'
REPORT='audit_runs/fastwam_joint_budget_20261024_v1/REPORT.md'
BACREPORT='audit_runs/full_bac_20261021_v1/attempts/bac_d43394a4-6dc9-4572-a52a-0a7da408b61e/REPORT.md'
PROTO='audit_runs/action_residual_acs_20261019_v1/protocol.py'
MASK='audit_runs/fastwam_joint_budget_20261024_v1/global50.json'
mask=json.loads((ROOT/MASK).read_text())['plans']['global']['mask_step_by_layer']

# 01 — Cover
s=new('BAC × FastWAM','固定缓存已经有效，下一步探索每次规划的动态预算',
      'RESEARCH UPDATE  /  合作者讨论稿',source='实验截止：2026-10-24  ·  整理：2026-10-25',dark=True,
      notes='本报告以 FastWAM 的实际实现和审计结果为主。Global50 是整层 residual ACS 适配，不等于原版 BAC 的完整逐项复现。报告把已有结果、限制和后续提案分开。')
text(s,50,270,800,140,'从固定调度\n到状态感知的计算分配',48,C['white'],True)
rect(s,51,452,730,2,C['teal'])
text(s,52,482,710,70,'方法机制  /  离线证据  /  视频侧探索  /  动态预算',23,C['dim'])
for i,(n,l) in enumerate([('1.37×','完整模型调用加速'),('0.002904','相对优化 Full 的动作 RMSE')]):
    text(s,870,280+i*150,350,78,n,51,'5DDBBF',True)
    text(s,872,355+i*150,350,42,l,19,C['dim'])

# 02 — Outcome first
s=new('已建立一个可测量的缓存加速基线','Global50 在同任务、不同 episode 的观测上降低稳态推理延迟。',
      '01  /  CURRENT EVIDENCE',source='来源：最新 409 状态实验；详见备注中的方法与结果路径。',
      notes=source_path(METHOD)+'\n'+source_path(REPORT)+'\n1.37× 指 58.731/42.948。0.002904 是同状态同初始噪声下相对优化 Full 的前 8×14 动作 RMSE，先逐状态计算再取均值。动态预算尚未实现。')
for x,num,label,body in [(48,'26.9%','完整调用延迟降低','58.73 → 42.95 ms'),(450,'43.5%','动作去噪延迟降低','37.25 → 21.04 ms'),(852,'0.002904','平均动作偏差','Global50 vs 优化 Full')]:
    rect(s,x,248,380,248,C['white'],radius=True)
    text(s,x+24,275,332,78,num,48,C['teal'],True)
    text(s,x+24,369,332,42,label,23,C['ink'],True)
    text(s,x+24,429,332,45,body,21,C['muted'])
band(s,'当前证据：实际加速 + 离线动作一致性；大规模闭环 SR 仍需验证。',570,'orange')

# 03 — Architecture
s=new('FastWAM：一次世界表示，支持多步动作去噪','当前实验路径：每个 action chunk 先做一次视频 prefill，然后执行 10 个动作去噪步。',
      '02  /  ARCHITECTURE',source='来源：FastWAM 冻结推理代码；本实验默认路径。',
      notes=source_path(METHOD)+'\n'+source_path('audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/fastwam.py')+'\n视频 prefill 不等于完整未来视频生成。当前图像 VAE 和视频 prefill 每个 chunk 一次；动作各去噪步读取固定视频 KV。')
panel(s,48,252,240,190,'当前观测','图像 / 状态\n任务指令',size=24)
arrow(s,294,320,52)
panel(s,352,252,280,190,'视频路径','图像 VAE\n一次 video prefill',size=23)
arrow(s,638,320,52)
panel(s,696,252,536,190,'动作去噪 × 10','每步经过 30 层动作专家\n逐步更新 action latent',size=23)
tag(s,375,469,'产生固定的逐层视频 K/V',w=304)
text(s,714,471,480,66,'同一个 chunk 内，各去噪步读取同一份 K/V。',23)
band(s,'Global50 加速动作专家内部；它不减少去噪步数，也不直接跳过视频 prefill。')

# 04 — residual
s=new('缓存的是同层增量，不是整个去噪步','每个 action chunk 重新建立缓存；仅在当前 chunk 内跨去噪步复用。',
      '03  /  RESIDUAL REUSE',source='来源：Global50 方法说明、ActionLoop 实现。',
      notes=source_path(METHOD)+'\n完整执行一个动作层后缓存 residual=输出−输入。复用时用当前输入+最近一次该层的 residual，省去该层 attention、cross-attention 和 FFN。动作 scheduler 的 10 次更新保留；不同层更新位置不同。下方为示意，不是实际调度。')
panel(s,48,239,574,180,'更新缓存','residual = 层输出 − 层输入\n执行 attention、cross-attention、FFN',size=22)
panel(s,646,239,586,180,'复用缓存','当前输出 = 当前输入 + residual\n使用同层最近一次重算的增量',size=22)
text(s,50,449,240,30,'某一层的示意调度',21,C['muted'],True)
labels=['计算','复用 1','复用 1','计算','复用 4','计算']
for i,label in enumerate(labels):
    x=285+i*153
    text(s,x,445,145,32,'第 '+str(i+1)+' 步',18,C['muted'],align='center')
    rect(s,x,487,142,59,C['teal'] if label=='计算' else C['bluep'],radius=True)
    text(s,x,503,142,35,label,21,C['white'] if label=='计算' else C['blue'],True,align='center')
band(s,'各层各自决定“计算 / 复用”；一个去噪步可以复用很多层，也可以只复用少数层。')

# Original BAC versus the selected FastWAM adaptation.
s=new('BAC 提供 ACS 与 BUA；Global50 采用整层 ACS','ACS 选择更新位置；BUA 在部分下游 FFN 更新时，要求选中的上游模块也更新。',
      '04  /  BAC TO FASTWAM',source='来源：BAC 原文 §3、附录 A.6；本项目 Global50 方法与协议。',
      notes='https://arxiv.org/html/2506.13456v1\n'+source_path(METHOD)+'\n原版BAC以同任务不同episode的相似规律为依据，为给定任务推理前计算调度。预算S是预先指定的cache update次数，主实验报告S=7和S=10；ACS优化位置，BUA补充部分更新，因此最终计算量可能因任务或模块不同。Global50是我们采用的整层ACS适配，多个任务共享全局相似度统计，不使用BUA。另有完整子模块ACS+BUA移植实验，后页单独比较。')
table(s,48,237,[254,450,480],[['项目','原版 BAC','FastWAM Global50'],['缓存单位','SA / CA / FFN 子模块','整个动作层的 residual'],['校准范围','为给定任务预计算','12 个任务共享全局统计'],['更新位置','ACS 动态规划','整层 ACS 动态规划'],['误差传播处理','BUA 补充上游更新','未使用 BUA'],['每次规划的预算','选定配置后固定','当前固定使用 Global50']],rh=52,fs=21,highlights=(2,))
band(s,'固定的是执行规则；每次规划都会重新产生本次输入自己的缓存内容。',584)

# 05 — calibration and tables
s=new('一张相似度表，可以生成多张预算调度表','固定的是离线统计；实际 residual 数值始终由当前输入产生。',
      '04  /  OFFLINE CALIBRATION',source='来源：protocol.py / build_schedules；global50.json。',
      notes=source_path(PROTO)+'\n'+source_path(MASK)+'\n36 个校准状态来自 12 个 RoboTwin 任务，每任务一个 episode 的前中后各一状态。对每个状态完整运行，收集每层各去噪步的 residual。平均的是 cosine 矩阵，而不是 residual。Global25、Global50 已测；其他预算是后续候选。')
panel(s,48,253,272,230,'36 个校准状态','12 个任务\n每任务 3 个状态\n完整执行动作去噪',size=22)
arrow(s,326,340,46)
panel(s,378,253,350,230,'全局相似度表','30 层 × 10 步 × 10 步\n逐状态 cosine → 求平均\n描述同层跨步的相似性',size=21)
arrow(s,733,340,46)
panel(s,785,253,447,230,'ACS + 指定预算','Global25 → 调度表 25\nGlobal50 → 调度表 50\n其他比例 → 对应调度表',size=23)
band(s,'执行时只查 10 × 30 的调度表；无需为每个新输入重新校准或运行 ACS。')

# 06 — ACS illustrative
s=new('ACS：固定更新次数，优化更新位置','对每一层分别求解，使缓存来源与被替代 residual 的累计相似度尽可能高。',
      '05  /  HOW ACS WORKS',source='来源：本地 ACS 实现；BAC 官方 optimal_cache_scheduler.py。',
      notes=source_path(PROTO)+'\nhttps://github.com/ky-ji/BAC/blob/main/BACInfer/analysis/optimal_cache_scheduler.py\n这里解释的是我们与官方代码采用的“区间起点作为缓存来源”的评分。给定每层更新次数 m，令 cost(a,b)=sum(S[a,j], j=a..b)。动态规划 D(m,t) 枚举最后一次更新位置 k，取 D(m−1,k−1)+cost(k,t) 的最大值。首步必须更新，回溯得到位置。示意位置 1,4,8 并非实际 Global50 的某一层。')
tag(s,50,231,'示例：10 个去噪步，某层允许更新 3 次',w=490)
for i in range(10):
    x=64+i*116
    active=i in (0,3,7)
    text(s,x,286,105,30,str(i+1),23,C['muted'],align='center')
    rect(s,x,331,104,65,C['teal'] if active else C['bluep'],radius=True)
    text(s,x,350,104,32,'更新' if active else '复用',22,C['white'] if active else C['blue'],True,align='center')
for a,b,label in [(0,2,'使用第 1 步'),(3,6,'使用第 4 步'),(7,9,'使用第 8 步')]:
    x=64+a*116; ww=(b-a+1)*116-12
    line(s,x,417,ww,C['teal']); text(s,x,432,ww,36,label,22,C['teal'],align='center')
text(s,62,500,1155,53,'总分 = S[1,2] + S[1,3] + S[4,5] + S[4,6] + S[4,7] + S[8,9] + S[8,10]',21,C['ink'],True)
band(s,'动态规划寻找最优区间划分；不是把所有“层 × 步”按相似度排序后直接取前 50%。')

# 07 — actual heatmap
s=new('Global50 的真实调度：每步复用数量不同','绿色 = 实际重算；浅蓝 = 复用同层最近的 residual。下面直接读取实验冻结调度。',
      '06  /  ACTUAL SCHEDULE',source='来源：fastwam_joint_budget_20261024_v1/global50.json；真实 10 × 30 mask。',
      notes=source_path(MASK)+'\nGlobal50 的 50% 指首步以外 270 个可跳过层调用中的 135 个，全部 300 个调用的实际跳过比例为 45%。每层更新预算先确定，ACS 优化位置，再修复空步并保持各层预算。所有 10 个去噪步都有至少一层重算。')
gx,gy,cw,ch=108,269,25,27
for j in range(30):
    if j in [0,4,9,14,19,24,29]: text(s,gx+j*cw-4,230,35,24,str(j+1),16,C['muted'],align='center')
for i,row in enumerate(mask):
    text(s,52,gy+i*ch+1,45,25,str(i+1),17,C['muted'],align='center')
    for j,v in enumerate(row): rect(s,gx+j*cw,gy+i*ch,cw-2,ch-2,C['bluep'] if v else C['teal'])
    text(s,874,gy+i*ch,90,24,str(sum(row))+' 层',17,C['blue'])
text(s,51,229,55,25,'步',16,C['muted']); text(s,811,229,45,25,'层',16,C['muted'])
text(s,872,229,110,25,'复用数',16,C['muted'])
rect(s,1000,253,232,290,C['white'],radius=True)
text(s,1022,278,190,64,'135 / 270',31,C['teal'],True)
text(s,1022,344,190,71,'首步之外\n复用 50%',22)
line(s,1022,431,186)
text(s,1022,450,190,70,'全部层调用\n实际跳过 45%',21,C['muted'])
band(s,'Global = 多任务共享调度；50 = 可跳过位置的预算，不是每一步都跳过一半层。')

# 08 — protocol
s=new('校准与评估：同任务，不同 episode','主要数据来自 RoboTwin 记录轨迹；离线输入不受候选动作影响。',
      '07  /  EVALUATION DESIGN',source='来源：Global50 方法说明；早期 ACS 与最新交叉实验协议。',
      notes=source_path(METHOD)+'\n早期校准/验证/测试各36状态，共108。每个任务的3条episode分别用于cal/val/test，每条取前中后。最新409状态来自12条测试episode，间隔8帧取样。模型动作不在环境执行。409状态不是409个独立episode；重复计时也不是新增样本。未验证FastWAM新任务泛化。')
table(s,48,237,[235,400,160,389],[['划分','每任务取样','状态数','用途'],['校准','episode A：前 / 中 / 后','36','相似度统计与 ACS'],['验证','episode B：前 / 中 / 后','36','选择候选配置'],['早期测试','episode C：前 / 中 / 后','36','固定后评估'],['最新测试','12 条测试 episode，每隔 8 帧','409','连续状态的离线回放']],rh=61,fs=20,highlights=(4,))
band(s,'没有执行预测动作 → 离线 RMSE 衡量输出一致性，不能替代闭环成功率 SR。',584,'orange')

# 09 — timings
s=new('Global50：完整调用加速 1.37×','两组均启用动作与视频 Compile + CUDA Graph，以及文本缓存；视频每个 chunk 刷新。',
      '08  /  LATENCY',source='来源：最新 409 状态实验；完整调用采用 wall time，动作部分为独立 CUDA event 测量。',
      notes=source_path(METHOD)+'\n'+source_path(REPORT)+'\n完整调用58.731→42.948ms；动作事件37.2487→21.0403ms。每状态三次计时中位数后对409状态求平均。排除加载、首次编译预热、仿真；模型调用包含动作返回CPU。独立event不能直接与wall各项相加。')
for x,title,vals,cap in [(48,'完整模型调用',[58.731,42.948],'−26.9%  /  1.37×'),(650,'动作去噪部分',[37.2487,21.0403],'−43.5%  /  1.77×')]:
    rect(s,x,237,582,320,C['white'],radius=True)
    text(s,x+24,259,520,40,title,27,C['ink'],True)
    for j,(v,label) in enumerate(zip(vals,['优化 Full','Global50'])):
        yy=331+j*85
        text(s,x+24,yy+10,145,40,label,21)
        rect(s,x+175,yy,280*v/60,44,C['blue'] if j==0 else C['teal'],radius=True)
        text(s,x+184+280*v/60,yy+9,132,40,f'{v:.2f} ms',21,C['ink'],True)
    text(s,x+24,509,520,36,cap,25,C['teal'],True)
band(s,'这是优化后 Full 上的增量收益；不能把编译收益全部归因于 BAC。')

# 10 — full BAC comparison
s=new('完整 BAC 移植没有超过整层 Global50','子模块 ACS + BUA 的动作偏差略低，但在本次已测配置中整层方案更快。',
      '09  /  MECHANISM COMPARISON',source='来源：full_bac_20261021_v1；历史同批对照，不能与最新 58.73 ms 跨批相减。',
      notes=source_path(BACREPORT)+'\n本实验参考BAC v1与固定官方代码，使用多任务36状态全局校准，是FastWAM移植而非DP-T复现。RMSE针对整个32×14动作，基准native Eager Full。m7表示ACS每子模块初始更新7/10；k5为BUA选择5个上游模块，可能补充更新。各配置预算不匹配，不能据此宣称BAC机制本身更差。历史实验视频路径尚未采用最新全部优化。')
table(s,48,239,[400,210,235,339],[['配置','完整调用','动作部分','动作 RMSE'],['优化 Full','92.76 ms','37.77 ms','0.003630'],['整层 Global50','76.11 ms','21.28 ms','0.003983'],['子模块 ACS（m7）','83.31 ms','26.90 ms','0.003814'],['子模块 ACS + BUA','82.70 ms','27.16 ms','0.003865']],rh=60,fs=21,highlights=(2,))
band(s,'预算未严格匹配：此处支持“当前配置选择 Global50”，不支持普遍优越性结论。',584,'orange')

# 11 — error & SR
s=new('动作 RMSE 的基准必须说清楚','比较同一观测、同一初始噪声下的候选动作与 Full 输出；不是与 GT 动作比较。',
      '10  /  QUALITY AND LIMITS',source='来源：最新结果、方法说明；next_wam_20261022_v1 闭环 smoke test。',
      notes=source_path(METHOD)+'\n'+source_path('audit_runs/next_wam_20261022_v1/RESULTS.json')+'\n最新RMSE先对每状态前8动作×14维计算RMSE，再对409状态取算术均值。优化Full本身相对EagerFull有编译数值差异。各RMSE不能线性相减。6个rollout是2任务×3方法×每任务每方法1episode，各方法2/2成功，不能称充分SR验证。')
table(s,48,239,[510,220],[['比较','平均 RMSE'],['Global50 vs 优化 Full','0.002904'],['Global50 vs 原生 Eager Full','0.003565'],['优化 Full vs 原生 Eager Full','0.003428']],rh=64,fs=21,highlights=(1,))
panel(s,806,239,426,278,'闭环证据仍很有限','2 个任务 × 3 种方法\n每任务每方法 1 个 episode\n6 个 rollout 全部成功\n不足以证明 SR 保持不变',accent='orange',size=22)
band(s,'小 RMSE ≠ SR 不变；Full 的非零 RMSE 来自不同执行方式的数值差异。',584,'orange')

# 12 — video experiments
s=new('直接复用旧视频 K/V：只省几毫秒，偏差明显上升','FastWAM 当前视频 prefill 约 6.7 ms / chunk；动作侧已经使用 Global50。',
      '11  /  VIDEO-SIDE EXPLORATION',source='来源：最新视频刷新 × 动作预算交叉实验；所有误差列均相对原生 Full。',
      notes=source_path(REPORT)+'\n启动时前两个chunk均刷新，然后按period刷新。p2实际219/409次刷新，所以不能严格按刷新比例50%计算总时间。当前VAE和显式proprio仍新鲜。跨chunk视频缓存按episode重置，动作residual仍每chunk清空。旧KV导致明显更大动作偏差；尚无学习式更新器或JEPA训练结果。')
table(s,48,239,[340,235,255,354],[['视频刷新设置','调用延迟','平均动作 RMSE','额外节省 vs 每次刷新'],['每个 chunk 刷新','42.95 ms','0.003565','—'],['每 2 个 chunk 刷新','39.86 ms','0.045453','3.09 ms'],['每 3 个 chunk 刷新','38.79 ms','0.076943','4.15 ms'],['每 4 个 chunk 刷新','38.27 ms','0.097371','4.68 ms']],rh=60,fs=21,highlights=(1,))
band(s,'下一步若做视频侧，应验证“低成本获得新鲜表示”，而不仅是延长旧 K/V 的寿命。',584,'orange')

# 13 — unified system story
s=new('系统目标：为一次规划分配两类计算成本','世界表示更新决定条件质量；动作去噪预算决定条件被使用时的近似程度。',
      '12  /  PROPOSED SYSTEM',source='提案：尚未完成学习式世界表示更新或联合动态预算验证。',
      notes=source_path(METHOD)+'\n已验证动作侧固定Global50加速；视频侧仅测直接旧KV复用和简单外推。JEPA式latent预测器可以作为候选世界更新器，但尚未训练，不能作为实验证明。现有交叉实验没有支持稳定的额外误差放大，不能声称两侧必须耦合。系统共同目标为闭环成功率与端到端延迟。')
panel(s,48,238,555,257,'跨 chunk：世界表示更新','当前观测 + 历史世界表示 + 已执行动作\n→ 完整刷新 / 轻量更新\n目标：更便宜地提供新鲜条件',size=22)
panel(s,629,238,603,257,'chunk 内：动作 residual 缓存','当前条件 + 低成本指标\n→ 选择预算 → 调用对应 ACS 表\n目标：在可接受偏差下减少重算',size=22)
tag(s,72,520,'视频轻量更新：待验证',color=C['orange'],bg=C['orangep'],w=305)
tag(s,652,520,'固定 Global50：已有加速证据',w=370)
band(s,'共同评价：闭环 SR + 完整调用延迟；“必须联合调度”目前仍是假设。')

# 14 — dynamic budget
s=new('下一步：让每次规划选择不同缓存预算','ACS 负责“预算给定后如何安排”；外层决策器负责“这次给多少预算”。',
      '13  /  DYNAMIC BUDGET',source='提案示意；25% / 50% 已测，75% 与动态切换收益待测。',
      notes='同一全局相似度表可离线生成多个预算调度。当前Global50每个chunk固定同表。未来可用一个低成本selector选择不同表，保持每个chunk动作residual重新建立。图中动态预算序列是示意，不是实际数据或按任务阶段的已验证结论。若用浅层探测，应把共同前缀与探测成本计入预算并生成兼容的剩余调度。')
text(s,48,246,200,38,'固定 Global50',25,C['ink'],True)
text(s,48,370,200,38,'动态预算示意',25,C['teal'],True)
for i in range(6):
    x=284+i*156
    text(s,x,220,140,28,'chunk '+str(i+1),18,C['muted'],align='center')
    rect(s,x,269,138,64,C['bluep'],radius=True)
    text(s,x,284,138,38,'50%',27,C['blue'],True,align='center')
    val=['50%','75%','25%','Full','50%','75%'][i]
    rect(s,x,390,138,64,C['pale'] if val!='Full' else C['orangep'],radius=True)
    text(s,x,406,138,38,val,27,C['teal'] if val!='Full' else C['orange'],True,align='center')
text(s,284,499,920,64,'低成本状态信号 → 选择预算档位 → 使用预先生成的 ACS 表',25,C['ink'],True)
band(s,'不跨 chunk 复用动作 residual；变化的是预算与规则选择，而不是缓存的生命周期。')

# 15 — related work
s=new('动态计算已有先例，需要明确我们的差异','“策略反复规划”和“关键阶段多算”均非 WAM 独有。',
      '14  /  RELATED WORK',source='原论文：BAC / SAG / D3P / DiCache；完整链接见附录与备注。',
      notes='BAC: https://arxiv.org/html/2506.13456v1\nSAG: https://arxiv.org/html/2601.12894v1\nD3P: https://arxiv.org/abs/2508.06804\nDiCache: https://arxiv.org/abs/2508.17356\nSAG根据观测预测mask，其目标剪枝率固定；A.3在91%目标下报告实际偏离不超过1.6%。不能描述成完全固定mask，也不能描述成像25%/75%这样主动大范围分配预算。D3P用RL联合训练policy和adaptor改变去噪stride。DiCache为图像/视频扩散的浅层probe，未直接验证FastWAM。')
table(s,48,237,[178,350,360,296],[['方法','输入 / 信号','动态变化对象','与我们的关系'],['BAC','离线特征相似度','固定预算内的更新位置','现有调度基础'],['SAG','当前观测 + 训练的 pruner','近固定目标稀疏率下的 mask','直接相关基线'],['D3P','观测 + 去噪中的动作','去噪步长 / 步数','动态算力先例'],['DiCache','浅层跨步特征变化','在线计算 / 复用决策','低成本指标来源']],rh=61,fs=19)
band(s,'候选贡献：可部署的预算选择 + WAM 世界条件 + 闭环收益，而非“动态”这一概念本身。',584)

# 16 — metrics
s=new('先找能预测缓存敏感度的低成本信号','重点判断“本次使用某个预算会增加多少偏差”，而不是只预测抽象的任务难度。',
      '15  /  CANDIDATE SIGNALS',source='候选设计借鉴 DiCache、TeaCache 与 SAG；FastWAM 上尚未验证。',
      notes='DiCache: https://arxiv.org/abs/2508.17356\nTeaCache: https://arxiv.org/abs/2411.19108\nSAG: https://arxiv.org/html/2601.12894v1\n浅层probe可比较第1/2去噪步，但需要对共同计算前缀重新生成预算兼容的调度，并计入GPU同步/图切换等成本。视觉变化小不等于动作不敏感。已有recompute_value实验的特定视频统计特征未在4个heldout任务上稳定胜过action侧特征，不能把视频信号当作现成有效指标。误差预测器需离线Full标签，不在线额外跑Full。')
panel(s,48,239,380,290,'A · 浅层变化','比较相邻去噪步的浅层特征\n归一化 L1 / residual 变化\n探测内部变化，优先测试',size=22)
panel(s,450,239,380,290,'B · 观测变化','视觉表示差异\n关节 / 夹爪状态变化\n便宜，但不直接代表敏感度',size=22)
panel(s,852,239,380,290,'C · 预算误差预测','输入上述低成本特征\n预测各预算相对 Full 的偏差\n选满足误差约束的最快档位',size=22)
band(s,'指标与预算的关系需要校准；探测、选择、图切换的开销必须计入净收益。',584,'orange')

# 17 — next experiment
s=new('下一步实验：先确认空间，再验证指标与闭环','保持现有 Global50 作为基线；每个阶段都有可判断的推进条件。',
      '16  /  NEXT EXPERIMENT',source='研究提案，不代表已提交或已完成的新实验。',
      notes='第一阶段离线oracle只用来判断各状态最合适预算是否有足够差异，不是可部署方法。候选包括Full/25/50及更激进65/75；更高预算必须实测。若只在Full/25/50切换，不能指望平均延迟优于始终Global50，除非测量证据显示其他因素。第二阶段episode与task分开测试，防止同轨迹泄漏；第三阶段比较同平均延迟或同SR的Pareto，增加同平均预算随机分配基线。误差阈值并不自动保证SR。')
for x,n,title,body in [(48,'01','预算空间','逐状态测 Full / 25 / 50 / 65 / 75\n计算离线 oracle 的潜在收益\n判断动态分配是否值得做'),(450,'02','低成本选择','测浅层与观测信号的预测能力\n按 episode / task 隔离评估\n与固定预算、随机分配比较'),(852,'03','真实 rollout','执行预测动作并闭环反馈\n报告 SR、平均与尾部延迟\n统计选择器和探测总开销')]:
    rect(s,x,238,380,318,C['white'],radius=True)
    text(s,x+24,259,330,60,n,42,C['teal'],True)
    text(s,x+24,328,330,42,title,27,C['ink'],True)
    text(s,x+24,391,330,140,body,21)
band(s,'建议先做动作侧预算选择，再判断世界表示更新是否能带来额外的系统收益。',584)

# 18 — Motus appendix
s=new('附录 A｜Motus 支持迁移，但结构与预算口径不同','Motus 视频与动作在同一个去噪循环内联合更新，没有 FastWAM 式全程固定的视频 K/V。',
      'APPENDIX  /  CROSS-BACKBONE',source='来源：motus_bac_20261023_v1/RESULTS.json、PROTOCOL.json。',
      notes=source_path('audit_runs/motus_bac_20261023_v1/RESULTS.json')+'\n'+source_path('audit_runs/motus_bac_20261023_v1/PROTOCOL.json')+'\n校准8任务24状态，评估12任务36状态，其中4任务12状态未参与缓存校准。未见任务不等于未见预训练任务。缓存joint attention三个分支各自gated residual以及video CA/FFN；action与understanding FFN仍算。无BUA、无闭环SR。全16×14动作RMSE对nativeFull，不能和FastWAM前8×14直接比较。')
panel(s,48,239,540,284,'已测结构','全局子模块 ACS，未使用 BUA\n联合 attention + 视频 CA / FFN\n8 个任务校准，12 个任务评估\n含 4 个未参与缓存校准的任务',size=22)
panel(s,612,239,620,284,'结果与限制','去掉最终视频解码：动作保持一致\n在此基线上，组合 ACS50 约 1.44×\n4 个新任务上的平均 RMSE：0.0417\n暂无闭环 SR；不宜概括为“无损迁移”',size=22)
band(s,'迁移对象是缓存思路；视频与动作的耦合结构、缓存粒度和误差尺度需逐模型适配。',584)

# 19 — audit/source index
s=new('附录 B｜结果口径与实验来源','避免把不同批次、不同 baseline 或不同动作长度的数字放在一起解释。',
      'APPENDIX  /  TRACEABILITY',source='所有路径相对 /data/code/FastWAM；完整路径与补充说明在每页讲者备注。',
      notes='最新方法说明：'+source_path(METHOD)+'\n最新REPORT：'+source_path(REPORT)+'\n完整BAC对照：'+source_path(BACREPORT)+'\n调度生成：'+source_path(PROTO)+'\n调度mask：'+source_path(MASK)+'\n闭环smoke：'+source_path('audit_runs/next_wam_20261022_v1/RESULTS.json')+'\nMotus：'+source_path('audit_runs/motus_bac_20261023_v1/RESULTS.json'))
table(s,48,236,[245,330,300,309],[['实验','输入规模','误差口径','关键限制'],['最新 FastWAM','12 任务 / 12 episodes / 409 状态','前 8 × 14；逐状态 RMSE 均值','离线回放；同任务'],['完整 BAC 移植','36 校准状态；分离测试 episode','全 32 × 14；对 Eager Full','旧视频优化路径'],['闭环 smoke','2 任务 × 3 方法，共 6 次','各方法 2 / 2 成功','样本量不足'],['Motus ACS','24 校准 / 36 测试状态','全 16 × 14；对 native Full','无闭环 SR']],rh=60,fs=19)
text(s,62,562,1160,70,'计时：稳态；排除加载、首次编译与预热。重复计时不增加独立样本数。\n主张：已验证加速与离线一致性；尚未验证动态预算、JEPA 更新器或大规模 SR。',21,C['muted'])

# 20 — references
s=new('附录 C｜阅读与复现入口','原论文与官方代码用于机制核对；实验结论以本项目审计结果为准。',
      'APPENDIX  /  REFERENCES',source='资料核对：2026-10-25。链接可点击；详细实验路径见各页讲者备注。',
      notes='主要参考BAC的2025年v1和本地固定官方代码。SAG、DiCache、D3P、TeaCache只作相关工作和候选指标参考，没有宣称它们已在FastWAM中复现。')
refs=[('BAC · Block-wise Adaptive Caching','https://arxiv.org/abs/2506.13456'),('BAC 官方实现','https://github.com/ky-ji/BAC'),('SAG · Sparse ActionGen','https://arxiv.org/abs/2601.12894'),('DiCache · Shallow-layer online probe','https://arxiv.org/abs/2508.17356'),('D3P · Dynamic Denoising Diffusion Policy','https://arxiv.org/abs/2508.06804'),('TeaCache · Timestep-modulated input change','https://arxiv.org/abs/2411.19108')]
for i,(name,url) in enumerate(refs):
    y=229+i*61
    text(s,62,y,650,31,name,22,C['ink'],True,link=url)
    text(s,742,y+2,475,29,url,18,C['blue'],link=url)
    line(s,62,y+43,1150)

# Finish shared furniture.
for i,s in enumerate(slides):
    dark=s['dark']; col=C['dim'] if dark else C['muted']
    line(s,48,674,1184,'33465E' if dark else C['border'])
    text(s,48,686,1095,22,s['source'],12,col)
    text(s,1170,681,62,26,f'{i+1:02d} / {len(slides):02d}',14,col,align='right')

A='http://schemas.openxmlformats.org/drawingml/2006/main'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS=f'xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"'
XML='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
def emu(v): return str(round(v*9525))
def esc(v): return escape(str(v),{'"':'&quot;'})
def solid(col): return f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
def group(): return '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
def shape_xml(e,num,linkid=None):
    textshape=e['kind']=='text'
    nv=f'<p:nvSpPr><p:cNvPr id="{num}" name="{esc(e.get("text",e["kind"])[:80])}"/><p:cNvSpPr'+(' txBox="1"' if textshape else '')+'/><p:nvPr/></p:nvSpPr>'
    geom='roundRect' if e.get('radius') else 'rect'
    fill='<a:noFill/>' if textshape else solid(e['fill'])
    stroke=f'<a:ln w="9525">{solid(e["stroke"])}</a:ln>' if e.get('stroke') else '<a:ln><a:noFill/></a:ln>'
    sp=f'<p:spPr><a:xfrm><a:off x="{emu(e["x"])}" y="{emu(e["y"])}"/><a:ext cx="{emu(e["w"])}" cy="{emu(e["h"])}"/></a:xfrm><a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{fill}{stroke}</p:spPr>'
    tx=''
    if textshape:
        paras=[]; sz=round(e['size']*.75*100); spacing=round(e['size']*1.30*.75*100)
        for l in e['lines']:
            props=f'lang="zh-CN" altLang="en-US" sz="{sz}" b="{1 if e["bold"] else 0}"'
            fonts='<a:latin typeface="Arial"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/>'
            hl=f'<a:hlinkClick r:id="{linkid}"/>' if linkid else ''
            al={'left':'l','center':'ctr','right':'r'}[e['align']]
            paras.append(f'<a:p><a:pPr algn="{al}" marL="0" indent="0"><a:lnSpc><a:spcPts val="{spacing}"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr><a:r><a:rPr {props}>{solid(e["color"])}{fonts}{hl}</a:rPr><a:t>{esc(l)}</a:t></a:r><a:endParaRPr lang="zh-CN" sz="{sz}"/></a:p>')
        tx='<p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>'+''.join(paras)+'</p:txBody>'
    return '<p:sp>'+nv+sp+tx+'</p:sp>'

RELNS='http://schemas.openxmlformats.org/package/2006/relationships'
def rels(entries):
    return XML+f'<Relationships xmlns="{RELNS}">'+''.join(f'<Relationship Id="{rid}" Type="{R}/{typ}" Target="{esc(target)}"'+(' TargetMode="External"' if external else '')+'/>' for rid,typ,target,external in entries)+'</Relationships>'

theme=XML+f'''<a:theme xmlns:a="{A}" name="FastWAM Research"><a:themeElements><a:clrScheme name="Research"><a:dk1><a:srgbClr val="14263F"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="0D2038"/></a:dk2><a:lt2><a:srgbClr val="F6F8FB"/></a:lt2><a:accent1><a:srgbClr val="008C82"/></a:accent1><a:accent2><a:srgbClr val="5474C8"/></a:accent2><a:accent3><a:srgbClr val="BA7022"/></a:accent3><a:accent4><a:srgbClr val="6768D8"/></a:accent4><a:accent5><a:srgbClr val="B04E53"/></a:accent5><a:accent6><a:srgbClr val="5E6C80"/></a:accent6><a:hlink><a:srgbClr val="5474C8"/></a:hlink><a:folHlink><a:srgbClr val="6768D8"/></a:folHlink></a:clrScheme><a:fontScheme name="Research"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/><a:font script="Hans" typeface="Microsoft YaHei"/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/><a:font script="Hans" typeface="Microsoft YaHei"/></a:minorFont></a:fontScheme><a:fmtScheme name="Research"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst>'''+''.join('<a:ln w="9525" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/><a:miter lim="800000"/></a:ln>' for _ in range(3))+'''</a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'''
clrmap='<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
parts={}
parts['_rels/.rels']=rels([('rId1','officeDocument','ppt/presentation.xml',False)])
parts['ppt/theme/theme1.xml']=theme
parts['ppt/slideMasters/slideMaster1.xml']=XML+f'<p:sldMaster {NS}><p:cSld name="Research"><p:spTree>{group()}</p:spTree></p:cSld>{clrmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'
parts['ppt/slideMasters/_rels/slideMaster1.xml.rels']=rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml',False),('rId2','theme','../theme/theme1.xml',False)])
parts['ppt/slideLayouts/slideLayout1.xml']=XML+f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group()}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
parts['ppt/slideLayouts/_rels/slideLayout1.xml.rels']=rels([('rId1','slideMaster','../slideMasters/slideMaster1.xml',False)])
parts['ppt/notesMasters/notesMaster1.xml']=XML+f'<p:notesMaster {NS}><p:cSld><p:spTree>{group()}</p:spTree></p:cSld>{clrmap}<p:notesStyle/></p:notesMaster>'
parts['ppt/notesMasters/_rels/notesMaster1.xml.rels']=rels([('rId1','theme','../theme/theme1.xml',False)])
presrels=[('rId1','slideMaster','slideMasters/slideMaster1.xml',False),('rId2','notesMaster','notesMasters/notesMaster1.xml',False)]
for idx,s in enumerate(slides,1):
    entries=[('rId1','slideLayout','../slideLayouts/slideLayout1.xml',False),('rId2','notesSlide',f'../notesSlides/notesSlide{idx}.xml',False)]
    xmls=[]
    for k,e in enumerate(s['els'],2):
        lid=None
        if e.get('link'):
            lid=f'rId{len(entries)+1}'; entries.append((lid,'hyperlink',e['link'],True))
        xmls.append(shape_xml(e,k,lid))
    parts[f'ppt/slides/slide{idx}.xml']=XML+f'<p:sld {NS}><p:cSld name="{esc(s["title"])}"><p:spTree>{group()}'+''.join(xmls)+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    parts[f'ppt/slides/_rels/slide{idx}.xml.rels']=rels(entries)
    note=s['title']+'\n\n'+s['notes']
    paras=''.join('<a:p><a:r><a:rPr lang="zh-CN" sz="1200"/><a:t>'+esc(l)+'</a:t></a:r></a:p>' for l in note.split('\n'))
    parts[f'ppt/notesSlides/notesSlide{idx}.xml']=XML+f'<p:notes {NS}><p:cSld><p:spTree>{group()}<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes body"/><p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
    parts[f'ppt/notesSlides/_rels/notesSlide{idx}.xml.rels']=rels([('rId1','notesMaster','../notesMasters/notesMaster1.xml',False),('rId2','slide',f'../slides/slide{idx}.xml',False)])
    presrels.append((f'rId{idx+2}','slide',f'slides/slide{idx}.xml',False))
parts['ppt/presentation.xml']=XML+f'<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(1,len(slides)+1))+f'</p:sldIdLst><p:sldSz cx="{emu(W)}" cy="{emu(H)}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>'
parts['ppt/_rels/presentation.xml.rels']=rels(presrels)
ct=[]
for name in parts:
    if name.endswith('.rels'): continue
    if name=='ppt/presentation.xml': typ='presentation.main'
    elif '/slideMasters/' in name: typ='slideMaster'
    elif '/slideLayouts/' in name: typ='slideLayout'
    elif '/notesMasters/' in name: typ='notesMaster'
    elif '/notesSlides/' in name: typ='notesSlide'
    elif '/slides/' in name: typ='slide'
    elif '/theme/' in name:
        ct.append(f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'); continue
    else: continue
    ct.append(f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.{typ}+xml"/>')
parts['[Content_Types].xml']=XML+'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+''.join(ct)+'</Types>'

# XML parsing, package relationships, content and shape geometry checks.
issues=[]
for name,payload in parts.items(): ET.fromstring(payload)
for i,s in enumerate(slides,1):
    for e in s['els']:
        if min(e['x'],e['y'],e['w'],e['h'])<0 or e['x']+e['w']>W+.1 or e['y']+e['h']>H+.1:
            issues.append({'slide':i,'type':'bounds','text':e.get('text','')})
        if e['kind']=='text' and len(e['lines'])*e['size']*1.30>e['h']+6:
            issues.append({'slide':i,'type':'text_height','text':e['text'],'need':len(e['lines'])*e['size']*1.30,'height':e['h']})
assert sum(sum(row) for row in mask)==135
assert len(mask)==10 and all(len(row)==30 and not all(row) for row in mask)
assert not any(mask[0])
deck=OUT/'BAC_FastWAM_20261025.pptx'
with zipfile.ZipFile(deck,'w',zipfile.ZIP_DEFLATED) as z:
    for name,payload in parts.items(): z.writestr(name,payload)

# Lightweight browser preview with the identical scene graph and explicit lines.
def svg_slide(s):
    els=[]
    for e in s['els']:
        if e['kind']=='rect':
            els.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" fill="#{e["fill"]}" rx="{10 if e.get("radius") else 0}"/>')
        else:
            x=e['x']+(e['w']/2 if e['align']=='center' else e['w'] if e['align']=='right' else 0)
            anchor={'left':'start','center':'middle','right':'end'}[e['align']]
            spans=''.join(f'<tspan x="{x}" y="{e["y"]+e["size"]*.99+k*e["size"]*1.30}">{esc(l)}</tspan>' for k,l in enumerate(e['lines']))
            t=f'<text fill="#{e["color"]}" font-size="{e["size"]}" font-weight="{700 if e["bold"] else 400}" text-anchor="{anchor}">{spans}</text>'
            if e.get('link'): t=f'<a href="{esc(e["link"])}" target="_blank">{t}</a>'
            els.append(t)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(s["title"])}">'+''.join(els)+'</svg>'
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BAC × FastWAM</title><style>body{margin:0;background:#182538;font-family:Arial,"Microsoft YaHei","Noto Sans CJK SC","PingFang SC",sans-serif}nav{position:sticky;top:0;background:#0d2038;color:white;padding:12px 24px;z-index:5;display:flex;gap:18px;align-items:center}button,a.btn{border:0;border-radius:5px;background:#008c82;color:white;padding:9px 16px;cursor:pointer;text-decoration:none}main{max-width:1280px;margin:24px auto}section{margin-bottom:28px;box-shadow:0 4px 24px #0004}svg{display:block;width:100%}details{background:white;padding:16px;color:#526278}pre{white-space:pre-wrap;font:15px/1.7 sans-serif}.single section{display:none}.single section.current{display:block}@media print{nav,details{display:none}body{background:white}main{margin:0}section{display:block!important;margin:0;box-shadow:none;break-after:page}@page{size:landscape;margin:0}}</style><nav><b>BAC × FastWAM · 21 页</b><button onclick="mode()">单页 / 总览</button><button onclick="step(-1)">上一页</button><button onclick="step(1)">下一页</button><a class="btn" href="BAC_FastWAM_20261025.pptx">下载 PPTX</a><span>方向键翻页 · F 全屏</span></nav><main>'''
for i,s in enumerate(slides):
    html+=f'<section id="s{i}" class="'+('current' if i==0 else '')+'">'+svg_slide(s)+'<details><summary>讲者备注与来源</summary><pre>'+esc(s['notes'])+'</pre></details></section>'
html+='''</main><script>let idx=0;const ss=[...document.querySelectorAll('section')];function step(d){idx=Math.max(0,Math.min(ss.length-1,idx+d));ss.forEach((s,i)=>s.classList.toggle('current',i===idx));if(!document.body.classList.contains('single'))ss[idx].scrollIntoView({behavior:'smooth',block:'start'});}function mode(){document.body.classList.toggle('single');step(0)}document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='PageDown')step(1);if(e.key==='ArrowLeft'||e.key==='PageUp')step(-1);if(e.key==='f'||e.key==='F')document.documentElement.requestFullscreen?.()});</script></html>'''
(OUT/'preview.html').write_text(html)
(OUT/'slides.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
(OUT/'speaker_notes.txt').write_text('\n\n'.join(f'{i+1:02d}. {s["title"]}\n{s["notes"]}' for i,s in enumerate(slides)))
hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in [METHOD,REPORT,BACREPORT,PROTO,MASK]}
report={'slides':len(slides),'all_text_and_charts_editable':True,'dimensions':[W,H],
    'xml_parts_parsed':len(parts),'mask_reuses':135,'mask_calls':300,'issues':issues,
    'sources':hashes,'pptx_sha256':hashlib.sha256(deck.read_bytes()).hexdigest(),
    'limitations':['PowerPoint/LibreOffice renderer unavailable locally; package/XML and geometry validated.','Preview uses the same layout scene, not a PowerPoint render.'],
    'online_service':'Blank native deck created, but artifact inspection failed before content editing; local PPTX is the completed deliverable.'}
(OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'pptx':str(deck),'bytes':deck.stat().st_size,'slides':len(slides),'layout_issues':issues},ensure_ascii=False,indent=2))
