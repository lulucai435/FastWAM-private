"""Research presentation v3: python-pptx + editable vector scene + SVG.

Rendering is performed separately by a portable LibreOffice installation.
All experiment inputs are read-only; every generated artifact stays in v3.
"""
from pathlib import Path
import json, math, hashlib, re
from xml.sax.saxutils import escape
import numpy as np
from PIL import ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN, MSO_AUTO_SIZE
from pptx.oxml.xmlchemy import OxmlElement

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
OLD=ROOT/'audit_runs/bac_fastwam_presentation_20261025'
LATEST=ROOT/'audit_runs/fastwam_joint_budget_20261024_v1'
CAL=ROOT/'audit_runs/action_residual_acs_20261019_v1/attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/features/calibration'
FONTDIR=Path('/tmp/bac_fastwam_lo/root/usr/share/fonts/opentype/noto')
FONT='Noto Sans CJK SC'
W,H=1280,720
INK='172C43'; MUT='64748B'; TEAL='007F87'; BLUE='315FA8'; ORANGE='BC6826'; RED='B54C55'
PALE='E8F4F3'; BLUEP='E8EFF9'; LINE='D7E0E9'; LIGHT='F5F7FA'; WHITE='FFFFFF'; AMBER='FBF1E6'
FONTS={}
def font(size,bold=False):
    key=(int(size),bold)
    if key not in FONTS:
        FONTS[key]=ImageFont.truetype(str(FONTDIR/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')),int(size),index=2)
    return FONTS[key]
def wrap(t,size,width,bold=False):
    ls=[]
    for raw in str(t).split('\n'):
        row=''
        for ch in raw:
            if row and font(size,bold).getlength(row+ch)>width:
                ls.append(row.rstrip());row=ch.lstrip()
            else:row+=ch
        ls.append(row)
    return ls

class Canvas:
    def __init__(self,title,subtitle='',kind='METHOD',source='',notes='',figure=False):
        self.title=title;self.source=source;self.notes=notes;self.kind=kind;self.els=[];self.figure=figure
        self.box(0,0,W,H,WHITE)
        if not figure:
            self.t(54,35,900,26,'BAC × FASTWAM   /   '+kind,14,MUT,True)
            self.t(54,84,1172,64,title,37,INK,True)
            if subtitle:self.t(56,151,1168,56,subtitle,21,MUT)
    def box(self,x,y,w,h,fill=None,stroke=None,lw=1.4,round=False,dash=False):
        self.els.append(dict(type='box',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,lw=lw,round=round,dash=dash));return self
    def t(self,x,y,w,h,t,size=24,color=INK,bold=False,align='left',link=None):
        ls=wrap(t,size,w-4,bold)
        self.els.append(dict(type='text',x=x,y=y,w=w,h=h,text=str(t),lines=ls,size=size,color=color,bold=bold,align=align,link=link));return self
    def ln(self,x1,y1,x2,y2,color=LINE,lw=1.5,arrow=False,dash=False):
        self.els.append(dict(type='line',x1=x1,y1=y1,x2=x2,y2=y2,color=color,lw=lw,arrow=arrow,dash=dash));return self
    def dot(self,x,y,r,color,stroke=None):
        self.els.append(dict(type='dot',x=x,y=y,r=r,fill=color,stroke=stroke));return self
    def node(self,x,y,w,h,label,fill=LIGHT,stroke=LINE,size=23,color=INK,bold=False):
        self.box(x,y,w,h,fill,stroke)
        ls=wrap(label,size,w-20,bold);th=len(ls)*size*1.30
        self.t(x+10,y+(h-th)/2,w-20,th+5,label,size,color,bold,'center')
    def claim(self,t,color=TEAL):
        self.ln(54,614,1226,614,color,1.3)
        self.t(56,631,1168,46,t,23,color,True)
    def footer(self,i,n):
        self.t(54,691,1110,20,self.source,11,MUT)
        self.t(1170,686,57,26,f'{i:02d}/{n:02d}',14,MUT,align='right')

mask=np.array(json.loads((LATEST/'global50.json').read_text())['plans']['global']['mask_step_by_layer'],dtype=bool)
files=sorted(CAL.glob('state_*/similarities.npz'))
assert len(files)==36
sim=np.mean(np.stack([np.load(p)['cosine'] for p in files]),axis=0,dtype=np.float64)
results=json.loads((LATEST/'RESULTS.json').read_text())['summary']
def val(method,metric='wall_ms'):return results[method][metric]['mean']
deck=[]
def slide(*args,**kwargs):
    s=Canvas(*args,**kwargs);deck.append(s);return s
def label(s,letter,title,x,y,w=550):
    s.t(x,y,32,35,letter,21,TEAL,True);s.t(x+36,y,w-36,38,title,23,INK,True)
def poly(s,pts,color=TEAL,lw=2,arrow=False,dash=False):
    for i in range(len(pts)-1):s.ln(*pts[i],*pts[i+1],color,lw,arrow and i==len(pts)-2,dash)
def legend(s,x,y):
    s.box(x,y,19,19,TEAL);s.t(x+28,y-4,160,30,'重算 / 更新',18,MUT)
    s.box(x+200,y,19,19,BLUEP);s.t(x+228,y-4,190,30,'复用 residual',18,MUT)
def heat(s,array,x,y,cw,ch,lo=.75,hi=1.,binary=False):
    for i,row in enumerate(array):
        for j,v in enumerate(row):
            if binary:c=BLUEP if v else TEAL
            else:
                t=max(0,min(1,(v-lo)/(hi-lo)));a=(238,244,248);b=(0,127,135)
                c=''.join(f'{round(a[k]*(1-t)+b[k]*t):02X}' for k in range(3))
            s.box(x+j*cw,y+i*ch,cw-1,ch-1,c)

# 1 — functional thesis, with one visual instead of summary cards.
s=slide('让每次规划只花必要的计算','BAC 式缓存已经给出可用基线；下一步让缓存预算随规划状态变化。','RESEARCH DISCUSSION',
        '实验截止 2026-10-24 · 版本 v3 · 2026-10-25',
        '主线：功能定义→核心要求→方法流程→真实可视化→下一步。已有：Global50稳态加速与离线一致性。拟议：状态感知预算选择。闭环SR未充分验证。')
s.t(64,241,1100,40,'世界表示   →   动作去噪   →   action chunk   →   环境反馈',28,INK,True)
s.ln(66,310,1214,310,LINE)
s.t(67,344,525,50,'已验证：固定 Global50',30,TEAL,True)
s.t(67,414,525,71,'58.73 → 42.95 ms',43,INK,True)
s.t(69,500,525,60,'完整调用加速 1.37×\n相对优化 Full 的 RMSE：0.002904',23,MUT)
s.ln(618,348,618,558,LINE)
s.t(669,344,535,50,'待验证：动态预算',30,BLUE,True)
for i,v in enumerate(['50%','25%','75%','Full']):
    s.node(671+i*135,429,115,61,v,PALE if v!='Full' else AMBER,None,27,TEAL if v!='Full' else ORANGE,True)
s.t(672,513,538,55,'根据当前状态，选择不同 ACS 表\n示例比例，不是动态实验结果',22,MUT)
s.claim('目标是完整调用与闭环任务的收益；缓存比例本身不是最终指标。')

# 2 — hierarchy and functional definition.
s=slide('先定义加速对象：一次规划，不是一整条轨迹','策略接收当前观测与条件，输出动作序列；一条 rollout 会反复调用策略。','01 · FUNCTION',
        '结构示意；10 步 × 30 层来自本次 FastWAM 配置。',
        '一次policy调用产生32×14动作chunk；主要离线误差比较前8×14。轨迹需要多次规划不是WAM独有。图是功能示意，不是预测视频或GT轨迹。')
label(s,'a','环境时间：反复规划',61,220)
for i in range(4):
    x=90+i*300;s.node(x,280,220,65,f'规划 k+{i}' if i else '规划 k',LIGHT,LINE,25)
    s.t(x,356,220,37,'执行动作 → 新观测',19,MUT,align='center')
    if i<3:s.ln(x+220,312,x+292,312,TEAL,2,True)
s.box(76,422,1134,159,None,BLUE,1.5)
s.t(95,440,335,40,'展开一次动作规划',24,BLUE,True)
for i in range(10):
    x=451+i*72;s.node(x,454,55,49,str(i+1),BLUEP,None,22,BLUE)
    if i<9:s.ln(x+55,479,x+68,479,BLUE,1,True)
s.t(452,526,724,34,'10 个去噪步；每步经过 30 层动作专家',23,MUT)
s.claim('跨 chunk 的世界表示更新，与 chunk 内的 residual 复用，是两个时间尺度。')

# 3 — requirements visually tied to evidence.
s=slide('一个成立的方案，需要同时通过三项检查','近似计算能否省时，必须与动作质量和评估范围一起判断。','02 · REQUIREMENTS',
        '依据：本项目审计协议、最新结果与小规模闭环 smoke test。',
        '质量需要区分与Full的一致性和任务成功；端到端需含selector/probe/图切换；泛化需episode/task隔离。6个rollout不等于大规模SR验证。')
rows=[('01','计算确实减少','在优化后的 Full 上比较完整调用延迟','已验证：58.73 → 42.95 ms',TEAL),('02','动作近似可控','固定输入、固定噪声、明确 Full 基准','已验证：离线动作偏差较小',TEAL),('03','闭环任务保持','实际执行动作，观察长期误差与成功率','待验证：6 次 smoke 不足以证明 SR',ORANGE)]
for i,(n,t,req,evid,col) in enumerate(rows):
    y=231+i*119;s.t(65,y,76,70,n,44,col,True);s.t(159,y+2,320,40,t,29,INK,True)
    s.t(160,y+52,650,40,req,23,MUT);s.t(827,y+15,378,75,evid,23,col,True)
    s.ln(157,y+103,1213,y+103,LINE)
s.claim('当前结论是“加速 + 离线一致性”，而不是“无损闭环加速”。')

# Shared architecture drawing, native elements and connectors.
def architecture(s,english=False):
    s.node(65,260,166,83,'Observation' if english else '当前图像',LIGHT,LINE,23)
    s.node(288,260,184,83,'Image VAE' if english else '图像 VAE',LIGHT,LINE,23)
    s.node(529,260,219,83,'Video prefill\nONCE per chunk' if english else '视频 prefill\n每 chunk 一次',PALE,TEAL,22,TEAL,True)
    s.node(827,260,370,83,'Layer-wise video K/V' if english else '30 层视频 K/V',PALE,TEAL,25,TEAL,True)
    for a,b in [(231,288),(472,529),(748,827)]:s.ln(a,301,b-7,301,TEAL,2,True)
    s.node(65,465,166,81,'Action noise' if english else '动作噪声',LIGHT,LINE,23)
    s.node(288,434,595,143,'Action expert × 30 layers\n10 denoising steps' if english else '动作专家 × 30 层\n执行全部 10 个去噪步',BLUEP,BLUE,29,BLUE,True)
    s.node(970,465,227,81,'Action chunk' if english else '动作 chunk',LIGHT,LINE,25)
    s.ln(231,507,281,507,BLUE,2,True);s.ln(883,507,963,507,BLUE,2,True)
    poly(s,[(1009,343),(1009,383),(582,383),(582,426)],TEAL,2,True)
    s.t(630,353,369,29,'fixed across denoising steps' if english else '整个动作去噪过程保持固定',18,TEAL)
    poly(s,[(737,577),(737,596),(421,596),(421,581)],BLUE,1.5,True)
    s.t(67,361,435,44,'Schematic · current inference path' if english else '代码结构示意；并非未来视频预测结果',18,MUT)
s=slide('FastWAM：先计算世界条件，再反复去噪动作','视频侧不在每个动作去噪步重新运行；动作专家始终读取当前 chunk 的固定 K/V。','03 · IMPLEMENTATION',
        '代码：fastwam.py / infer_action；本实验默认当前帧路径。',
        str(ROOT/'audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/fastwam.py')+'\n视频一次prefill；动作循环10步。默认没有future_video_noise，不宣称生成完整未来视频。')
architecture(s);s.claim('因此 Global50 主要加速动作专家；视频侧需另行测量世界条件的更新成本。')

# 5 — residual mechanics, arrows show the bypass and addition explicitly.
s=slide('复用同层 residual，保留每一步去噪更新','缓存内容是层的总增量：r = 输出 − 输入；复用时用当前输入加上旧增量。','04 · CACHE SEMANTICS',
        '代码：runtime.py / ActionLoop.make_step、ActionLoop.__call__。',
        str(ROOT/'audit_runs/action_residual_acs_20261019_v1/runtime.py')+'\n整层含混合video/action attention、context cross-attention、FFN。复用时x=x+cache[layer]。cache每chunk置None，首步全算；每步scheduler仍执行。以下两行是机制示意。')
label(s,'a','重算位置：得到新的层增量',63,218)
s.node(70,285,142,66,'输入 x',LIGHT,LINE,24)
s.node(278,264,480,105,'Attention  →  Cross-attention  →  FFN',BLUEP,BLUE,23,BLUE,True)
s.node(830,285,143,66,'输出 y',LIGHT,LINE,24)
s.node(1035,275,180,86,'缓存\nr = y − x',PALE,TEAL,23,TEAL,True)
s.ln(212,318,271,318,BLUE,2,True);s.ln(758,318,823,318,BLUE,2,True);s.ln(973,318,1028,318,TEAL,2,True)
label(s,'b','复用位置：当前输入 + 最近一次增量',63,411)
s.node(70,484,142,66,'当前 x′',LIGHT,LINE,24)
s.node(395,477,220,80,'同层缓存 r',PALE,TEAL,25,TEAL,True)
s.dot(756,518,26,WHITE,BLUE);s.t(729,488,54,60,'+',37,BLUE,True,'center')
s.node(905,484,310,66,'近似输出  x′ + r',BLUEP,BLUE,25,BLUE,True)
poly(s,[(212,517),(305,517),(305,576),(756,576),(756,551)],BLUE,2,True)
s.ln(615,518,724,518,TEAL,2,True);s.ln(782,518,898,518,BLUE,2,True)
s.claim('缓存只在当前 chunk 内、同一层跨步复用；跨 chunk 会清空并重新建立。')

# 6 — actual similarity data, not a conceptual heatmap.
s=slide('36 个校准状态，得到一张全局相似度统计','平均的是跨步 cosine 相似度，不是把不同输入的 residual 数值平均后用于推理。','05 · CALIBRATION',
        '真实数据：36 个 similarities.npz；右图为第 1 层的全局平均，色标 0.75–1.00。',
        str(CAL)+'\n36状态=12任务×每任务1个episode的前/中/后状态。每状态有30×10×10相似度。右图由这36个矩阵用float64取均值得到，第1层范围约0.772–1.000。')
label(s,'a','任务 × 轨迹位置',62,220,430)
for i in range(4):
    s.t(66,287+i*54,135,34,['任务 1','任务 2','⋮','任务 12'][i],21,MUT)
    for j,c in enumerate(['前','中','后']):
        if i!=2:s.node(202+j*76,280+i*54,55,37,c,LIGHT,LINE,19)
        else:s.t(202+j*76,287+i*54,55,30,'⋮',21,MUT,align='center')
s.t(67,519,360,56,'完整运行 → 每层记录 residual\n12 × 3 = 36 个状态',22,INK)
s.ln(449,393,551,393,TEAL,2,True)
s.t(441,323,133,58,'逐状态 cosine\n再求平均',19,TEAL,align='center')
label(s,'b','第 1 层：真实跨步相似度',601,220,610)
heat(s,sim[0],654,283,28,28)
for i in [0,4,9]:
    s.t(623,281+i*28,25,30,str(i+1),17,MUT,align='center');s.t(654+i*28,568,28,24,str(i+1),16,MUT,align='center')
s.t(685,248,240,28,'去噪步 j',18,MUT,align='center')
for i in range(50):heat(s,np.array([[.75+i*.25/49]]),974,558-i*5.5,22,6)
s.t(1006,280,175,30,'1.00',18,MUT);s.t(1006,533,175,30,'0.75',18,MUT)
s.t(1032,363,183,112,'共 30 张\n10 × 10 矩阵\n多任务共享',23,TEAL,True)
s.claim('相似度表固定后，不同预算可生成不同执行调度；新输入不重新做完整校准。')

# 7 — ACS mechanics.
s=slide('ACS：预算确定“算几次”，动态规划确定“在哪算”','每层独立选择更新位置，使被复用特征与最近缓存来源的总相似度尽可能高。','06 · ACS',
        '算法：本地 protocol.py 与 BAC 官方调度代码；以下为机制示意，不是实际 Global50。',
        str(ROOT/'audit_runs/action_residual_acs_20261019_v1/protocol.py')+'\nhttps://github.com/ky-ji/BAC/blob/main/BACInfer/analysis/optimal_cache_scheduler.py\n区间分数C(a,b)=sum_j S[a,j]；DP对最后区间起点枚举。逐层预算固定；空步修复保持预算。此图示例允许3次更新，起点为1,4,8。')
s.t(64,228,1145,34,'演示预算：某层 10 个去噪步，允许更新 3 次',24,INK,True)
for j in range(10):
    x=82+j*115;s.t(x,292,95,34,str(j+1),22,MUT,align='center')
    s.node(x,343,95,66,'更新' if j in [0,3,7] else '复用',TEAL if j in [0,3,7] else BLUEP,None,23,WHITE if j in [0,3,7] else BLUE,True)
for a,b,label_ in [(0,2,'缓存来源：第 1 步'),(3,6,'缓存来源：第 4 步'),(7,9,'缓存来源：第 8 步')]:
    x=82+a*115;ww=(b-a+1)*115-20;s.ln(x,435,x+ww,435,TEAL,2);s.ln(x,428,x,443,TEAL);s.ln(x+ww,428,x+ww,443,TEAL);s.t(x,454,ww,38,label_,21,TEAL,align='center')
s.t(68,530,1140,55,'区间得分 = Σ S[缓存来源, 被替代步]     →     动态规划寻找最高总分的划分',25,INK,True)
s.claim('相似度是代理目标：ACS 不直接优化动作 RMSE，也不保证闭环成功率。')

# 8 — actual mask and count bars.
def schedule_figure(s,english=False):
    x,y,cw,ch=100,267,26,27
    for j in [0,4,9,14,19,24,29]:s.t(x+j*cw-2,230,32,25,str(j+1),16,MUT,'',align='center')
    for i in range(10):s.t(61,y+i*ch+1,27,27,str(i+1),17,MUT,align='center')
    heat(s,mask,x,y,cw,ch,binary=True)
    s.t(54 if english else 62,225,52 if english else 38,28,'Step' if english else '步',16,MUT)
    s.t(399,195,190,28,'Action layers' if english else '动作层',20,MUT,align='center')
    s.t(934,225,280,30,'Reused layers / step' if english else '每步复用层数',20,MUT)
    for i,n in enumerate(mask.sum(axis=1)):
        s.box(942,y+i*ch+4,float(n)*6.2,17,BLUE)
        s.t(951+float(n)*6.2,y+i*ch-1,53,27,str(n),17,BLUE)
    if english:
        s.box(113,568,19,19,TEAL);s.t(142,561,200,30,'Recompute',19,MUT)
        s.box(354,568,19,19,BLUEP);s.t(383,561,200,30,'Reuse residual',19,MUT)
    else:legend(s,112,566)
s=slide('Global50 的真实执行表，不是每步各跳过一半','首步全部重算；其余各步可以复用不同数量的层，实际表中没有整步全部跳过。','07 · ACTUAL SCHEDULE',
        '真实数据：global50.json；10 × 30 mask；绿色重算，浅蓝复用。',
        str(LATEST/'global50.json')+'\n135/270可跳过调用复用；占总300调用45%。每层允许更新次数可不同。右侧条形是mask每行True数。')
schedule_figure(s);s.claim('Global50：135 / 270 个可跳过位置复用；占全部 300 次层调用的 45%。')

# 9 — evaluation provenance schematic.
s=slide('离线动作一致性，与闭环成功率分开评价','最新实验使用 12 条测试 episode 的 409 个观测状态；预测动作没有改变下一次观测。','08 · EVALUATION',
        'RoboTwin：校准 / 验证 / 早期测试各 36 状态；最新离线回放 409 状态。',
        str(LATEST/'GLOBAL50_METHOD_AND_EVALUATION_ZH.md')+'\n同12任务不同episode，不代表FastWAM未见任务泛化。记录轨迹提供输入，Full提供动作比较基准；不是相对GT动作RMSE。闭环2任务×3方法×1episode=6rollout均成功，样本不足。')
label(s,'a','离线：比较模型输出',61,220)
s.node(69,302,241,95,'记录轨迹中的观测\n同一初始动作噪声',LIGHT,LINE,22)
s.node(394,267,205,64,'优化 Full',LIGHT,LINE,25)
s.node(394,413,205,64,'Global50',PALE,TEAL,25,TEAL,True)
poly(s,[(310,348),(351,348),(351,300),(387,300)],INK,1.6,True)
poly(s,[(351,348),(351,446),(387,446)],TEAL,1.6,True)
s.node(682,331,212,89,'动作输出差异\nRMSE',BLUEP,BLUE,24,BLUE,True)
poly(s,[(599,300),(644,300),(644,357),(675,357)],INK,1.6,True)
poly(s,[(599,446),(644,446),(644,394),(675,394)],TEAL,1.6,True)
s.ln(937,249,937,552,LINE)
s.t(978,263,241,45,'b  闭环 smoke',24,INK,True)
s.t(979,338,242,157,'2 个任务\n3 种方法\n共 6 次 rollout 成功',24,INK)
s.t(979,504,240,58,'不足以证明\n大规模 SR 不变',22,ORANGE,True)
s.t(70,530,820,44,'主要误差：前 8 × 14 动作，逐状态 RMSE 后对 409 状态取平均。',21,MUT)
s.claim('同任务、不同 episode 上可共享调度；未验证 FastWAM 的未校准任务泛化。')

# 10 — actual quantitative chart.
def latency_plot(s,x,y,w=510,h=270,english=False):
    methods=['full_p1','global25_p1','global50_p1'];labs=['Full','Global25','Global50'];cols=[MUT,BLUE,TEAL]
    for tick in [0,20,40,60]:
        yy=y+h-tick/65*h;s.ln(x,yy,x+w,yy,LINE,1);s.t(x-52,yy-13,43,27,str(tick),16,MUT,align='right')
    for i,(m,l,c) in enumerate(zip(methods,labs,cols)):
        xx=x+39+i*166;v=val(m);hh=v/65*h;s.box(xx,y+h-hh,88,hh,c)
        s.t(xx-23,y+h-hh-39,135,31,f'{v:.2f}',22,c,True,align='center');s.t(xx-20,y+h+14,130,31,l,20,INK,align='center')
    s.t(x,y-54,w,36,'Model call latency (ms)' if english else '完整模型调用延迟 / ms',23,INK,True)
s=slide('在优化后的 Full 上，Global50 仍带来 1.37× 加速','视频每个 chunk 刷新；三组都已启用动作与视频 Compile + CUDA Graph，以及文本缓存。','09 · PRIMARY RESULT',
        '最新 409 状态；延迟为每状态 3 次计时中位数后取均值；动作 RMSE 对优化 Full。',
        str(LATEST/'RESULTS.json')+'\n'+str(LATEST/'GLOBAL50_METHOD_AND_EVALUATION_ZH.md')+'\n主图58.7306/50.936/42.948ms。paired optimizedFull RMSE Global25 .00235999、Global50 .0029044832。event动作37.25→21.04ms是独立插桩，不与wall直接相加。')
latency_plot(s,108,285,500,252)
s.ln(677,230,677,566,LINE)
s.t(730,239,474,40,'与优化 Full 的动作偏差',25,INK,True)
for i,(label_,v,c) in enumerate([('Global25',.00235999,BLUE),('Global50',.0029044832,TEAL)]):
    yy=336+i*97;s.t(735,yy-9,142,40,label_,23,INK,True);s.box(888,yy,210*v/.0035,30,c);s.t(888,yy+40,265,38,f'{v:.6f}',23,c,True)
s.t(730,548,480,40,'动作去噪：37.25 → 21.04 ms',24,TEAL,True)
s.claim('完整调用降低 26.9%；动作部分降低约 43.5%。这不是把去噪步数减半。')

# 11 — BAC mechanisms at old matched execution stack, scatter rather than full table.
s=slide('更细的缓存粒度，没有自动换来更低延迟','同批 FastWAM 移植比较：完整 BAC 偏差略低，整层 Global50 更快；预算未严格匹配。','10 · ABLATION',
        '历史同批实验 full_bac_20261021_v1；全 32 × 14 动作 RMSE 对原生 Eager Full。',
        str(ROOT/'audit_runs/full_bac_20261021_v1/attempts/bac_d43394a4-6dc9-4572-a52a-0a7da408b61e/REPORT.md')+'\nFull92.7564/.0036303；whole50 76.1065/.0039834；ACS m7k0 83.3111/.0038142；ACS+BUA m7k5 82.7043/.0038646。历史视频路径未采用最新全部优化，所以不与58.73跨批比较。')
x0,y0,pw,ph=150,529,655,252
for tick in [75,80,85,90,95]:
    xx=x0+(tick-73)/24*pw;s.ln(xx,265,xx,y0,LINE,1);s.t(xx-20,y0+14,55,25,str(tick),17,MUT)
for tick in [.0036,.0038,.0040]:
    yy=y0-(tick-.00355)/.0005*ph;s.ln(x0,yy,x0+pw,yy,LINE,1);s.t(54,yy-14,84,30,f'{tick:.4f}',17,MUT,align='right')
pts=[('Full',92.7564,.0036303,MUT),('Global50',76.1065,.0039834,TEAL),('ACS',83.3111,.0038142,BLUE),('ACS + BUA',82.7043,.0038646,ORANGE)]
for name,v,r,c in pts:
    xx=x0+(v-73)/24*pw;yy=y0-(r-.00355)/.0005*ph;s.dot(xx,yy,7,c)
    if name=='ACS':s.t(xx+18,yy+5,180,35,name,21,c,True)
    elif name=='ACS + BUA':s.t(xx+18,yy-38,190,35,name,21,c,True)
    else:s.t(xx+14,yy-35,178,35,name,23,c,True)
s.t(219,581,520,27,'完整调用延迟 / ms（越左越快）',20,MUT,align='center')
s.t(55,218,714,32,'动作 RMSE（越低越接近原生 Full）',22,INK,True)
s.t(877,281,334,51,'为什么保留 Global50？',25,TEAL,True)
s.t(879,359,330,160,'整层跳过的计算更多\n调度结构更简单\n已测配置中延迟最低',24,INK)
s.claim('这支持当前工程配置选择；不证明整层方法在等预算、等 SR 下普遍更优。',ORANGE)

# 12 — video error and speed side-by-side.
s=slide('旧视频 K/V 复用：省时有限，动作偏差明显上升','FastWAM 的视频 prefill 约 6.7 ms / chunk；直接复用只省去这一次计算。','11 · VIDEO BOTTLENECK',
        '最新交叉实验：动作固定 Global50；p 表示视频刷新周期；误差对原生 Full。',
        str(LATEST/'REPORT.md')+'\n启动前2chunk刷新，因此p2实际219/409次刷新。当前VAE与显式proprio新鲜。p1/p2/p3/p4延迟42.948/39.860/38.794/38.266；RMSE8 .003565/.045453/.076943/.097371。无JEPA训练结果。')
label(s,'a','完整调用延迟 / ms',71,223)
label(s,'b','动作 RMSE，相对原生 Full',687,223)
for panelx,metric,maxv,fmt in [(112,'wall_ms',50,'.2f'),(730,'rmse8',.11,'.4f')]:
    s.ln(panelx,532,panelx+460,532,MUT,1.4)
    for i in range(4):
        v=val(f'global50_p{i+1}',metric);hh=v/maxv*225;xx=panelx+20+i*113
        s.box(xx,532-hh,69,hh,TEAL if i==0 else (BLUE if metric=='wall_ms' else ORANGE))
        s.t(xx-18,492-hh,109,34,format(v,fmt),21,INK,True,align='center');s.t(xx-10,551,91,31,f'p={i+1}',20,MUT,align='center')
s.t(90,269,487,32,'p=2 仅额外节省 3.09 ms',22,TEAL,True)
s.claim('视频侧需要研究“低成本获得新鲜世界表示”，不能只延长旧条件的使用时间。',ORANGE)

# 13 — proposed deployable selector; shared graph makes it one system.
s=slide('拟议系统：状态决定预算，ACS 决定执行位置','提前生成调度表库；在线选择一次，再执行对应的编译 / CUDA Graph 路径。','12 · PROPOSED METHOD',
        '方法提案示意：尚未实现动态选择器；75% 为后续候选档位。',
        '世界条件可作为selector输入，使世界表示与动作计算选择通过同一动作质量目标联系。Full仅用于离线生成监督标签，在线不额外完整跑一遍。若在第2步浅层probe后选择，则需统一计算前缀并重生成兼容suffix调度，计入probe与图切换成本。视频轻量更新器和JEPA尚未训练。')
s.node(66,262,242,93,'当前观测 / 世界表示\n机器人状态',LIGHT,LINE,22)
s.node(66,445,242,93,'可选：早期浅层探测\n必须计入成本',LIGHT,LINE,22)
s.node(390,337,243,104,'低成本预算选择器\n预测缓存敏感度',PALE,TEAL,23,TEAL,True)
poly(s,[(308,309),(349,309),(349,365),(383,365)],TEAL,2,True)
poly(s,[(308,491),(349,491),(349,410),(383,410)],TEAL,2,True)
s.box(711,243,221,305,None,BLUE,1.5);s.t(726,254,192,41,'ACS 调度表库',23,BLUE,True,'center')
for i,v in enumerate(['Full','Global25','Global50','Global75*']):s.node(735,310+i*52,173,39,v,BLUEP,None,21,BLUE)
s.ln(633,389,704,389,TEAL,2,True)
s.node(1000,337,213,104,'动作去噪\n按选定表执行',BLUEP,BLUE,24,BLUE,True)
s.ln(932,389,993,389,BLUE,2,True)
s.t(391,492,255,65,'输出：本次规划的预算\n例：25% / 50% / 75%',20,MUT)
s.t(969,495,251,66,'每个 chunk 重建 residual\n不是跨 chunk 复用动作缓存',18,MUT)
s.claim('固定表库保留部署效率；动态预算的净收益，需要用真实闭环和完整延迟验证。')

# 14 — proposed signals, no fake validation curve.
s=slide('候选指标应预测“预算造成的偏差”，而不是抽象难度','先验证指标与缓存误差的关系，再决定是否引入轻量训练。','13 · LOW-COST SIGNALS',
        '候选设计借鉴 DiCache / TeaCache / SAG；当前没有 FastWAM 动态预算实验结果。',
        'DiCache https://arxiv.org/abs/2508.17356；TeaCache https://arxiv.org/abs/2411.19108；SAG https://arxiv.org/abs/2601.12894。此前recompute_value实验的特定视频统计未在4个heldout任务上稳定优于action侧特征；不是世界特征都无效的结论。视觉变化小不代表精细接触不敏感。')
for x,num,title,formula,meaning in [(65,'A','浅层去噪变化','||h₂ − h₁||₁ / (||h₁||₁ + ε)','探测模型内部变化\n优先测试'),(474,'B','观测与状态变化','Δ world feature  +  Δ proprio','获取便宜\n但不直接代表动作敏感度'),(883,'C','各预算的误差预测','ê(b | current state)','离线用 Full 生成标签\n在线选择可接受的最快档位')]:
    s.t(x,238,70,59,num,42,TEAL,True);s.t(x,311,330,44,title,27,INK,True)
    s.ln(x,374,x+330,374,LINE);s.t(x,402,330,70,formula,23,BLUE,True)
    s.t(x,503,330,78,meaning,23,MUT)
s.claim('评估对象是预测能力与闭环净收益；不能把“变化小 → 可多缓存”直接当作事实。',ORANGE)

# 15 — next experiment, precise comparisons.
s=slide('下一步先验证收益空间，再验证指标与闭环','固定 Global50 是起点；动态方法必须在相同平均计算量或相近 SR 下获得收益。','14 · EXPERIMENT PLAN',
        '研究计划；不是已提交的新实验。',
        'Oracle只作离线上限，不能部署。预算含Full/25/50及更激进65/75；若只选Full/25/50，不能期待比始终Global50更快。按episode隔离，增加heldout任务；闭环评估含selector/probe同步开销和图切换。匹配平均预算随机分配是必要对照。')
for x,n,title,body in [(68,'1','测预算上限','Full / 25 / 50 / 65 / 75\n逐状态找最快可接受预算\n检查状态间是否真有差异'),(488,'2','测选择指标','浅层 / 观测 / 轻量预测器\n按 episode 与任务隔离\n对比固定与随机分配'),(907,'3','做闭环验证','实际执行动作\n报告 SR 与延迟分布\n计入选择器全部成本')]:
    s.dot(x+27,269,27,TEAL);s.t(x,244,54,52,n,28,WHITE,True,'center')
    s.t(x,328,313,44,title,29,INK,True);s.t(x,410,313,145,body,23,MUT)
s.ln(161,269,451,269,TEAL,2,True);s.ln(580,269,870,269,TEAL,2,True)
s.claim('若 oracle 几乎总选同一预算，就应先重新审视动态预算的必要性。')

# 16 — appendix: original BAC scope and related work.
s=slide('附录 A｜与 BAC、SAG 等工作的准确关系','需要贡献的是 WAM 上可验证、可部署的系统收益，而不是“动态”这一概念。','RELATED WORK',
        '原论文与官方代码；来源链接见讲者备注、references.txt。',
        'BAC https://arxiv.org/abs/2506.13456：每任务离线调度，ACS+BUA，预算指定。SAG https://arxiv.org/html/2601.12894v1：观测预测mask，固定目标剪枝率；A.3以91%为目标报告偏离不超过1.6%。D3P https://arxiv.org/abs/2508.06804：RL根据观测与去噪动作选择stride。DiCache https://arxiv.org/abs/2508.17356：浅层probe在线决定缓存。')
headers=['工作','调度依据','动态变化对象','对我们的启发'];xs=[68,259,652,1031];ws=[175,377,363,183]
for x,w,t in zip(xs,ws,headers):s.t(x,229,w,40,t,22,INK,True)
s.ln(66,278,1213,278,INK)
rows=[('BAC','离线相似度 + 指定预算','每个任务的固定更新位置','方法基线'),('Global50','多任务平均相似度 + 50%','当前也是固定表','整层适配'),('SAG','观测条件的训练式 pruner','近固定稀疏率下的 mask','直接对照'),('D3P','观测 + 去噪中的动作','去噪步长与总步数','动态算力'),('DiCache','浅层跨步特征变化','当前步的计算 / 复用','指标来源')]
for i,row in enumerate(rows):
    yy=302+i*58
    for x,w,t in zip(xs,ws,row):s.t(x,yy,w,45,t,20,TEAL if i==1 else INK,i==1)
    s.ln(66,yy+46,1213,yy+46,LINE)
s.claim('同任务重复规划不是 WAM 独有；SAG 已经做到观测感知的缓存位置调整。',ORANGE)

# 17 — appendix: Motus.
s=slide('附录 B｜Motus 验证了另一种结构上的缓存机会','视频与动作在同一个 diffusion 循环联合更新；不能直接套用固定视频 K/V 的接口。','CROSS-BACKBONE',
        'motus_bac_20261023_v1：24 校准状态 / 36 测试状态；未进行闭环 SR。',
        str(ROOT/'audit_runs/motus_bac_20261023_v1/RESULTS.json')+'\n8任务校准，12任务测试，其中4任务12状态未参与缓存校准。combined_acs_m5 no_decode 1047.135ms vs native no_decode1506.686ms=1.4389x；unseen meanRMSE .041707 全16×14。不是预训练未见任务。ACS无BUA，动作FFN仍新算。')
s.node(69,272,239,104,'视频 latent\n动作 latent',LIGHT,LINE,25)
s.node(391,253,491,143,'联合 Attention\n+ 视频 Cross-attention / FFN',BLUEP,BLUE,27,BLUE,True)
s.node(967,272,245,104,'分别更新\n视频 / 动作 latent',LIGHT,LINE,23)
s.ln(308,325,384,325,BLUE,2,True);s.ln(882,325,960,325,BLUE,2,True)
poly(s,[(1089,376),(1089,426),(188,426),(188,382)],BLUE,1.6,True)
s.t(70,484,580,87,'省去末端视频解码后，再用组合 ACS50\n相对 no-decode Full 加速约 1.44×',25,TEAL,True)
s.t(736,484,475,94,'4 个未校准任务：RMSE ≈ 0.0417\n16 × 14 口径；不能直接与 FastWAM 比\n暂无闭环成功率结论',21,MUT)
s.claim('可迁移的是缓存思路；结构、粒度、预算口径与动作误差尺度需要逐模型确认。')

# 18 — appendix: evidence audit and scope.
s=slide('附录 C｜证据与口径索引','每个结论都有对应实验；示意图、测量结果与未来方法分别标注。','EVIDENCE AUDIT',
        '完整路径、指标定义与来源保存于 speaker_notes.txt、evidence_manifest.json。',
        str(LATEST/'GLOBAL50_METHOD_AND_EVALUATION_ZH.md')+'\n'+str(LATEST/'RESULTS.json')+'\n'+str(ROOT/'audit_runs/full_bac_20261021_v1/attempts/bac_d43394a4-6dc9-4572-a52a-0a7da408b61e/REPORT.md')+'\n'+str(ROOT/'audit_runs/next_wam_20261022_v1/RESULTS.json'))
items=[('真实数据','36 个校准相似度矩阵；Global50 冻结 mask；审计计时与输出误差',TEAL),('结构示意','根据 infer_action / ActionLoop 绘制；没有伪装成真实预测或 GT 视频',BLUE),('提案示意','预算选择器、动态比例与轻量世界更新尚未验证',ORANGE),('误差口径','最新前 8×14；旧 BAC 全 32×14；Motus 全 16×14，均需明确 Full 基准',INK),('版本与检查','旧版保留；v3 使用 python-pptx；LibreOffice 转 PDF 后逐页检查',MUT)]
for i,(lab,body,c) in enumerate(items):
    yy=231+i*70;s.t(67,yy,180,42,lab,25,c,True);s.t(271,yy,940,50,body,22,INK);s.ln(66,yy+57,1214,yy+57,LINE)
s.claim('可陈述：固定 Global50 已有效加速；待验证：动态预算与规模化闭环效果。')

exec((OUT/'story_v3.py').read_text(), globals())

for i,s in enumerate(deck,1):s.footer(i,len(deck))

# Independent paper figures, same visual grammar, English labels.
figs=[]
f=Canvas('FastWAM action inference',figure=True,source='Model schematic: audited FastWAM infer_action path.',notes='Figure is a model schematic, not a prediction or dataset example.')
f.t(62,48,1160,52,'FastWAM: fixed world conditions, iterative action denoising',32,INK,True)
architecture(f,True)
f.t(65,651,1150,37,'Residual reuse accelerates the action expert while retaining every scheduler update.',23,TEAL,True)
figs.append(('fig01_fastwam_architecture',f))
f=Canvas('Global50 execution schedule',figure=True,source='Measured schedule: global50.json',notes='True skip mask. 135/270 eligible calls reused; 45% of all300 calls.')
f.t(62,48,1160,52,'Global50: a shared schedule with non-uniform per-step reuse',32,INK,True)
schedule_figure(f,True)
f.t(65,646,1160,43,'135 / 270 eligible calls reused  |  45% of all layer calls  |  first step fully computed',23,TEAL,True)
figs.append(('fig02_global50_schedule',f))
f=Canvas('Latency and output fidelity',figure=True,source='Offline RoboTwin replay: 12 tasks, 12 episodes, 409 states.',notes='Wall time: per-state median of3 then mean. RMSE: per-state8×14 vs optimizedFull then mean. Bothpathscompiledgraph;freshvideoeverychunk.')
f.t(62,48,1160,52,'Global50 improves latency over an already optimized Full baseline',31,INK,True)
latency_plot(f,116,268,503,265,True)
f.t(719,222,493,39,'Action RMSE vs optimized Full',25,INK,True)
for i,(lab,n,c) in enumerate([('Global25',.00235999,BLUE),('Global50',.0029044832,TEAL)]):
    yy=345+i*112;f.t(726,yy-11,153,36,lab,24,INK,True);f.box(901,yy,210*n/.0035,32,c);f.t(899,yy+43,250,37,f'{n:.6f}',24,c,True)
f.t(66,647,1150,40,'26.9% lower model-call latency (1.37×)  |  Quality measured offline; large-scale SR unverified',23,TEAL,True)
figs.append(('fig03_latency_fidelity',f))

def rgb(c):return RGBColor.from_string(c)
def px(v):return Inches(v/96)
def export_pptx(scenes,path):
    prs=Presentation();prs.slide_width=px(W);prs.slide_height=px(H)
    prs.core_properties.title='BAC × FastWAM — research discussion v3'
    prs.core_properties.subject='Method, evidence, and dynamic caching budgets'
    for scene in scenes:
        sl=prs.slides.add_slide(prs.slide_layouts[6])
        for e in scene.els:
            if e['type']=='text':
                sh=sl.shapes.add_textbox(px(e['x']),px(e['y']),px(e['w']),px(e['h']));tf=sh.text_frame
                tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
                tf.auto_size=MSO_AUTO_SIZE.NONE
                tf._txBody.bodyPr.set('anchorCtr','0')
                tf.vertical_anchor=MSO_ANCHOR.TOP
                for k,l in enumerate(e['lines']):
                    p=tf.paragraphs[0] if k==0 else tf.add_paragraph();p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[e['align']]
                    p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=Pt(e['size']*.75*1.30)
                    r=p.add_run();r.text=l;r.font.name=FONT;r.font.size=Pt(e['size']*.75);r.font.bold=bool(e['bold']);r.font.color.rgb=rgb(e['color'])
                    rp=r._r.get_or_add_rPr();ea=OxmlElement('a:ea');ea.set('typeface',FONT);rp.append(ea)
                    if e.get('link'):r.hyperlink.address=e['link']
            elif e['type']=='line':
                sh=sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,px(e['x1']),px(e['y1']),px(e['x2']),px(e['y2']))
                sh.line.color.rgb=rgb(e['color']);sh.line.width=Pt(e['lw']*.75)
                if e['arrow']:
                    ar=OxmlElement('a:tailEnd');ar.set('type','triangle');ar.set('w','sm');ar.set('len','sm');sh.line._get_or_add_ln().append(ar)
                if e['dash']:
                    da=OxmlElement('a:prstDash');da.set('val','dash');sh.line._get_or_add_ln().append(da)
            else:
                if e['type']=='dot':x,y,w,h=e['x']-e['r'],e['y']-e['r'],e['r']*2,e['r']*2;typ=MSO_SHAPE.OVAL
                else:x,y,w,h=e['x'],e['y'],e['w'],e['h'];typ=MSO_SHAPE.ROUNDED_RECTANGLE if e['round'] else MSO_SHAPE.RECTANGLE
                sh=sl.shapes.add_shape(typ,px(x),px(y),px(w),px(h))
                if e.get('fill'):sh.fill.solid();sh.fill.fore_color.rgb=rgb(e['fill'])
                else:sh.fill.background()
                if e.get('stroke'):sh.line.color.rgb=rgb(e['stroke']);sh.line.width=Pt(e.get('lw',1.4)*.75)
                else:sh.line.fill.background()
                if e.get('dash'):
                    da=OxmlElement('a:prstDash');da.set('val','dash');sh.line._get_or_add_ln().append(da)
            # Explicitly suppress the default theme's shape/connector shadow.
            for style in sh._element.xpath('./p:style'):
                sh._element.remove(style)
            sp=sh._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}spPr')
            if sp is not None:
                sp.append(OxmlElement('a:effectLst'))
        sl.notes_slide.notes_text_frame.text=scene.title+'\n\n'+scene.notes+'\n\nSource: '+scene.source
    prs.save(path)

def svg(scene):
    es=[]
    for e in scene.els:
        if e['type']=='text':
            x=e['x']+(e['w']/2 if e['align']=='center' else e['w'] if e['align']=='right' else 0)
            a={'left':'start','center':'middle','right':'end'}[e['align']]
            ts=''.join(f'<tspan x="{x}" y="{e["y"]+e["size"]*1.04+i*e["size"]*1.30}">{escape(l)}</tspan>' for i,l in enumerate(e['lines']))
            es.append(f'<text font-family="{FONT},sans-serif" font-size="{e["size"]}" font-weight="{700 if e["bold"] else 400}" fill="#{e["color"]}" text-anchor="{a}">{ts}</text>')
        elif e['type']=='line':
            mark=f' marker-end="url(#arrow-{e["color"]})"' if e['arrow'] else ''
            dash=' stroke-dasharray="6 5"' if e['dash'] else ''
            es.append(f'<line x1="{e["x1"]}" y1="{e["y1"]}" x2="{e["x2"]}" y2="{e["y2"]}" stroke="#{e["color"]}" stroke-width="{e["lw"]}"{mark}{dash}/>')
        elif e['type']=='dot':es.append(f'<circle cx="{e["x"]}" cy="{e["y"]}" r="{e["r"]}" fill="#{e["fill"]}" stroke="{("#"+e["stroke"]) if e.get("stroke") else "none"}"/>')
        else:
            fill='#'+e['fill'] if e.get('fill') else 'none';stroke='#'+e['stroke'] if e.get('stroke') else 'none'
            es.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" rx="{8 if e["round"] else 0}" fill="{fill}" stroke="{stroke}" stroke-width="{e["lw"]}"/>')
    defs=''.join(f'<marker id="arrow-{c}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L8,4 L0,8 Z" fill="#{c}"/></marker>' for c in [INK,MUT,TEAL,BLUE,ORANGE,LINE])
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720"><title>{escape(scene.title)}</title><desc>{escape(scene.source)}</desc><defs>{defs}</defs>'+''.join(es)+'</svg>'

issues=[]
for i,s in enumerate(deck+[f for _,f in figs]):
    for e in s.els:
        if e['type']=='text':
            if len(e['lines'])*e['size']*1.3>e['h']+5:issues.append({'slide':i+1,'issue':'text-height','text':e['text'],'need':len(e['lines'])*e['size']*1.3,'height':e['h']})
            if e['y']+e['h']>H or e['x']+e['w']>W:issues.append({'slide':i+1,'issue':'bounds','text':e['text']})

export_pptx(deck,OUT/'BAC_FastWAM_v3.pptx')
export_pptx([f for _,f in figs],OUT/'figures'/'paper_figures.pptx')
for i,s in enumerate(deck,1):(OUT/'figures'/f'slide_{i:02d}.svg').write_text(svg(s))
for name,f in figs:(OUT/'figures'/f'{name}.svg').write_text(svg(f))
(OUT/'speaker_notes.txt').write_text('\n\n'.join(f'{i:02d}. {s.title}\n{s.notes}\nSource: {s.source}' for i,s in enumerate(deck,1)))
(OUT/'references.txt').write_text('BAC: https://arxiv.org/abs/2506.13456\nBAC code: https://github.com/ky-ji/BAC\nSAG: https://arxiv.org/abs/2601.12894\nDiCache: https://arxiv.org/abs/2508.17356\nD3P: https://arxiv.org/abs/2508.06804\nTeaCache: https://arxiv.org/abs/2411.19108\n')
np.savez_compressed(OUT/'figures'/'figure_data.npz',global_similarity=sim,mask_step_by_layer=mask)
sources=[LATEST/'RESULTS.json',LATEST/'global50.json',LATEST/'GLOBAL50_METHOD_AND_EVALUATION_ZH.md',ROOT/'audit_runs/action_residual_acs_20261019_v1/protocol.py',ROOT/'audit_runs/action_residual_acs_20261019_v1/runtime.py',ROOT/'audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/fastwam.py',ROOT/'audit_runs/full_bac_20261021_v1/attempts/bac_d43394a4-6dc9-4572-a52a-0a7da408b61e/REPORT.md',ROOT/'audit_runs/next_wam_20261022_v1/RESULTS.json',ROOT/'audit_runs/motus_bac_20261023_v1/RESULTS.json']+files
evidence={'version':'v3','skill':{'requested':'/public/home/lulucai/.agents/skills/research-paper-writing/SKILL.md','available':False,'fallback':'User-provided six-step SOP; no claim of having read the missing skill.'},'toolchain':'python-pptx; same-scene SVG; LibreOffice PDF rendering','slides':len(deck),'paper_figures':len(figs),'layout_precheck':issues,
          'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
          'old_version_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OLD.iterdir() if p.is_file()},
          'asset_types':{'architecture':'code-based schematic','residual':'mechanism schematic','similarity':'real calibration measurements','schedule':'real frozen mask','timing':'audited measurements','dynamic_budget':'unvalidated proposal'},
          'rendering_pending':True}
(OUT/'evidence_manifest.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
(OUT/'scene_data.json').write_text(json.dumps([dict(title=s.title,els=s.els) for s in deck],ensure_ascii=False))
print(json.dumps({'slides':len(deck),'paper_figures':len(figs),'layout_issues':issues},ensure_ascii=False,indent=2))
