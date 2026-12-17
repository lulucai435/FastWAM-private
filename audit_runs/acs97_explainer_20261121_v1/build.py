from pathlib import Path
import sys,json,math,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import fitz
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image,ImageDraw
W,H=1280,720
INK='172C43';MUT='60758A';TEAL='00858A';BLUE='426CB2';PALE='E8F4F2';LIGHT='F0F4F8';WHITE='FFFFFF';ORANGE='B66B2C';RED='B34B52'
AUD=ROOT.parent
refs={
 'bac':'BAC official: ky-ji/BAC · optimal_cache_scheduler.py / diffusion_cache_wrapper.py',
 'impl':'acs_allocation_20261101_v1/schedule_solver.py · corrected_budget_frontier_20261108_v1/prepare_schedules.py',
 'mask':'corrected_budget_frontier_20261108_v1/SCHEDULES.json · terminal_plain_b97',
 'sr':'corrected_budget_sr_20261109_v1/results/REPORT_ZH.md',
 'repair':'cache_repair_rollout_20261030_v2/results/REPORT_ZH.md',
 'frontier':'corrected_budget_frontier_20261108_v1/REPORT_ZH.md',
}
slides=[]
fontpath=ROOT/'fonts/NotoSansCJKsc-Regular.otf'
font=fitz.Font(fontfile=str(fontpath))
def wrap(text,size,width):
 result=[]
 for raw in str(text).split('\n'):
  row=''
  for c in raw:
   if row and font.text_length(row+c,fontsize=size)>width:
    result.append(row);row=c
   else:row+=c
  result.append(row)
 return result
class S:
 def __init__(self,title,sub='',source='',notes=''):
  self.e=[];self.title=title;self.source=source;self.notes=notes;slides.append(self)
  self.box(0,0,W,H,WHITE);self.text(55,30,1170,'FASTWAM × ACS  /  从复用原理到总预算 97',15,MUT)
  self.text(55,77,1170,title,35,INK,True)
  self.text(57,137,1165,sub,21,MUT)
 def box(self,x,y,w,h,color=LIGHT):self.e.append(('box',x,y,w,h,color))
 def text(self,x,y,w,text,size=24,color=INK,bold=False):
  lines=wrap(text,size,w);self.e.append(('text',x,y,w,len(lines)*size*1.4+4,lines,size,color,bold))
 def card(self,x,y,w,h,title,body,color=TEAL):
  self.box(x,y,w,h,LIGHT);self.text(x+22,y+20,w-44,title,25,color,True);self.text(x+22,y+77,w-44,body,23)
 def claim(self,text):
  self.box(55,607,1170,2,TEAL);self.text(57,627,1165,text,23,TEAL,True)
 def table(self,x,y,widths,rows,rowh=61,size=23):
  for i,row in enumerate(rows):
   xx=x
   for w,t in zip(widths,row):
    assert len(wrap(t,size,w-24))*size*1.4+13 < rowh, (self.title,t,rowh)
    self.box(xx,y+i*rowh,w-2,rowh-2,PALE if i==0 else LIGHT)
    self.text(xx+12,y+i*rowh+13,w-24,t,size,TEAL if i==0 else INK,i==0);xx+=w

def grid(s,mask,x,y,cw=32,ch=29):
 for t,row in enumerate(mask):
  s.text(x-43,y+t*ch+3,40,str(t+1),17,MUT)
  for l,skip in enumerate(row):s.box(x+l*cw,y+t*ch,cw-2,ch-2,LIGHT if skip else TEAL)
 for l in [0,4,9,14,19,24,29]:s.text(x+l*cw,y-27,40,str(l+1),17,MUT)

def schedule(s,rows,y=235):
 s.table(60,y,[170]+[99]*10,[['去噪步']+[str(i) for i in range(1,11)]]+rows,rowh=65,size=21)

s=S('先从 FastWAM 的 300 次动作层计算开始','你已了解 FastWAM；这里要解释的是动作去噪过程中如何省计算。')
s.card(60,235,350,245,'10 次去噪','每个 inference 生成一个 action chunk；去噪调度仍执行 10 步。')
s.card(465,235,350,245,'每步经过 30 层','完整执行时，每个动作层在每次去噪都重新计算。')
s.card(870,235,350,245,'300 个计算位置','10 × 30 = 300\n后面说的 97，只统计其中重新计算的位置。')
s.claim('97 是 fresh 动作层调用数；世界侧编码及其他固定开销另计。')

s=S('怎么复用？保存同一层的 residual 更新量','在某次去噪重新计算时，保存 r = h_out − h_in。','action_residual_acs_20261019_v1/runtime.py:38')
s.card(60,225,550,270,'第 3 次去噪：重新计算','第 8 层执行完整计算\n\nr[8,cache] = h_out(3) − h_in(3)')
s.card(670,225,550,270,'第 4 次去噪：复用','第 8 层使用当前输入\n\nh_out(4) = h_in(4) + r[8,cache]')
s.text(70,530,1140,'若第 5 步仍复用，继续用第 3 步缓存；直到第 8 层下次刷新才替换。',23)
s.claim('复用最近一次 fresh 的更新量；每层独立缓存，每个新 inference 清空重建。')

s=S('每一层都有 10 个 r，也都有自己的表','离线完整推理：收集每层在 10 次去噪中的 residual 张量。',refs['bac'])
s.table(65,220,[190,550,410],[['层 / 模块','完整校准时收集','用于选择刷新位置'],['第 1 层','r[1,1], r[1,2], …, r[1,10]','一张 10 × 10 相似度表'],['第 2 层','r[2,1], r[2,2], …, r[2,10]','另一张 10 × 10 表'],['…','…','…'],['第 30 层','r[30,1], …, r[30,10]','自己的 10 × 10 表']],rowh=62,size=22)
s.claim('r 是完整张量，包含动作 token 和通道；相似度才是标量。')
s.notes='BAC 的实际缓存模块通常为 SA、CA、FFN 残差子模块。此处为便于理解使用我们 FastWAM 整层缓存粒度。'

s=S('相似度表怎么标定，又怎么用于部署？','36 个校准状态 = 12 个任务 × 每任务 1 条 episode × 早 / 中 / 晚 3 个 inference 状态。','cache_cliff_20261029_v1/schedules.py:236 · action_residual_acs_20261019_v1/README.md')
s.table(65,215,[230,900],[['离线步骤','产物'],['1. 完整推理','Full300 → 30 层 × 10 个 residual → 30 张 10 × 10 表'],['2. 聚合 36 个状态','逐元素平均 → 一份共享的 30 × 10 × 10 相似度数据'],['3. 给定预算求解','同一份相似度，可求出不同预算的 10 × 30 刷新 mask'],['在线部署','直接执行 mask；每次 inference 建立自己的 residual 缓存']],rowh=65,size=23)
s.claim('部署不再计算相似度得分；36 是状态数，不是 36 条完整 rollout。')
s.notes='原108状态按episode_rank0/1/2分为calibration/validation/test，各36。12任务均参与校准；后续开发状态已暴露。不能声称未见任务泛化。缓存r不跨样本复用。'

s=S('表里的一个数表示：旧更新量能替代当前更新量吗？','S(i,j) = cos(r_i, r_j)；每层分别计算。',refs['bac'])
s.card(65,230,545,265,'例如 S(3,6)','第 6 步如果复用第 3 步的 r，\n它与第 6 步完整计算的 r 有多相似？\n\n分数越高，代理目标认为复用越合适。')
s.card(665,230,550,265,'离线标定 → 在线执行','离线：完整推理、统计相似度、求调度表。\n\n在线：按表决定 fresh 或 reuse。')
s.claim('这张表来自校准数据；部署时并不先完整计算全部 300 次再决定跳过。')

s=S('原 ACS：先给 4 次额度，再选 4 个刷新步','4 次包含第一次；后面 9 步再选 3 次。下方刷新位置为示意。',refs['bac'])
schedule(s,[['第 1 层','算','复','算','复','复','复','算','复','复','算'],['第 2 层','算','复','复','算','复','算','复','复','算','复']],240)
s.text(65,480,1150,'如果 30 层都分到 4 次，则总成本为 30 × 4 = 120 次。\n各层使用自己的相似度表，次数相同也可以选出不同时间。',25)
s.claim('ACS 在额度已经给定的条件下，优化“在哪几步重新计算”。')

s=S('怎样给一套刷新安排打分？','示例：在第 1、4、7、10 步刷新。这里只是教学示意。',refs['bac'])
schedule(s,[['刷新 / 复用','算','复','复','算','复','复','算','复','复','算'],['缓存来源步','1','1','1','4','4','4','7','7','7','10']],210)
s.text(70,450,1140,'得分 = [S(1,1)+S(1,2)+S(1,3)] + [S(4,4)+S(4,5)+S(4,6)]\n            + [S(7,7)+S(7,8)+S(7,9)] + S(10,10)',24)
s.claim('每段都复用段首的 r；把各位置与其缓存来源的相似度加起来。')

s=S('ACS 用动态规划寻找总分最高的分段','相同更新次数下，比较所有允许的刷新安排。',refs['bac'])
s.card(65,225,545,275,'已给定','某模块的相似度表 S\n更新次数 M（含首步）\n\n每个模块单独求解刷新步集合 U。')
s.card(665,225,550,275,'优化目标','在 |U| = M 的条件下，\n最大化整个去噪过程的相似度总分。\n\n动态规划避免逐个暴力比较所有组合。')
s.claim('原 ACS 本身就是约束优化；“求最大值”并不是我们的新增点。')

s=S('原 BAC 怎么分次数？ACS 统一额度，BUA 再修正','官方接口用同一个 num_caches 为各缓存模块加载 ACS 调度。',refs['bac'])
s.table(65,225,[300,820],[['阶段','含义'],['ACS','给 SA、CA、FFN 等模块同样的 M；每个模块独立选时间。'],['BUA','对部分上游模块追加刷新位置，缓解跨模块误差传播。'],['最终执行','部分模块的实际次数可能增加；不能说完整 BAC 永远平均。']],rowh=77,size=23)
s.claim('我们主要参考 residual 复用与 ACS；当前 whole-layer 97 没有照搬完整 BUA。')

s=S('我们最初的 global75：各层先分到 3 或 4 次','第一次完整 30 次；其余 270 个位置中，名义跳过约 75%。',refs['mask'])
s.text(90,235,1100,'23 层 × 3 次  +  7 层 × 4 次  =  97 次',40,TEAL,True)
s.card(65,345,545,200,'原先的流程','先用固定规则分配各层额度，\n再逐层用 ACS 选择刷新时间。')
s.card(665,345,550,200,'global 的含义','跨任务共享校准表；\n不表示已经自由优化各层额度。')
s.claim('即使总成本是 97，固定额度也限制了可选择的刷新布局。')

s=S('为什么把“每层算几次”也交给优化？','动机：不同层多获得一次刷新，可能带来不同的相似度收益。',refs['impl'])
s.table(95,230,[330,350,420],[['假设示例','3 次 → 4 次的得分提高','预算分配倾向'],['第 1 层','+0.001','收益较小'],['第 2 层','+0.080','收益较大']],rowh=78,size=25)
s.text(100,515,1080,'总预算有限时，让各层竞争计算额度；不预先要求次数接近。',27)
s.claim('这是一种代理目标上的动机；不能直接等同于真实 SR 的边际收益。')

s=S('怎么实现？每层列出不同成本的刷新方案','每个方案有两个数：计算次数 cost，以及本层相似度得分 score。',refs['impl'])
s.table(65,210,[220,440,180,290],[['候选（示意）','刷新步 U','cost','score'],['A','1、10','2','按本层相似度表算'],['B','1、4、10','3','按本层相似度表算'],['C','1、7、10','3','按本层相似度表算'],['D','1、3、7、10','4','按本层相似度表算']],rowh=66,size=23)
s.claim('2 次、3 次、4 次等方案都参与选择，因此次数也成为待优化变量。')

s=S('联合求解：每层选一个方案，总成本恰好 97','把所有层的选择放进同一个混合整数线性规划（MILP）。',refs['impl'])
s.card(65,225,545,285,'目标函数','最大化 30 层所选方案的 score 总和\n\nmax sum_l score_l(U_l)')
s.card(665,225,550,285,'主要约束','每层恰好选一个刷新方案\n所有层的总计算次数 = 97\n\nsum_l |U_l| = 97')
s.text(70,545,1140,'同时满足首步、末步及逐步覆盖等条件；次数是所选方案自然带出的结果。',22)
s.claim('改变的是优化变量与可行域；MILP 是求解工具，不是独立的核心创新。')

bank=json.loads((AUD/'corrected_budget_frontier_20261108_v1/SCHEDULES.json').read_text())
arm=next(a for a in bank['arms'] if a['name']=='terminal_plain_b97')
s=S('真实 terminal97：97 次具体花在这些位置','横轴：动作层 1–30；纵轴：去噪步 1–10。深色为重算，浅色为复用。',refs['mask'])
grid(s,arm['mask'],105,245,31,27)
s.text(1060,227,160,'每步次数',20,MUT)
for i,n in enumerate(arm['calls_per_step']):s.text(1080,245+i*27,100,str(n),19,TEAL,True)
s.text(105,555,1100,'30 + 3 + 1 + 1 + 1 + 3 + 22 + 5 + 1 + 30 = 97',27,TEAL,True)
s.claim('首步与末步全刷新；每层额度自由分配，最终为 2、3 或 4 次。')

s=S('第二步前 3 层：历史公共前缀，不是已证实的精度保护','旧设计：先算首步 30 层 + 第二步前 3 层，再用中间特征选择后续预算。',refs['impl'])
s.table(65,220,[380,750],[['terminal97 约束','来源 / 作用'],['首步 30 层刷新','建立每层缓存'],['末步 30 层刷新','根据末段敏感性诊断加入的保护设计'],['第二步前 3 层刷新','为动态选择器保留公共 33 次前缀'],['每步至少 1 层刷新','沿用的逐去噪步覆盖约束']],rowh=66,size=23)
s.claim('当前初始世界分类器没有使用该动作前缀；取消此约束的消融正在单独进行。')
s.notes='前缀消融目录 terminal97_prefix_ablation_20261121_v1。截止制作时不把未完成GPU结果当结论。旧terminal97真实mask保持展示。'

s=S('已有证据：同样预算，刷新布局很重要','这两组实验的样本和指标不同，分别解释。',refs['repair']+'；'+refs['frontier'])
s.card(65,225,545,295,'138 次不变：闭环成功率','同 240 个场景\n原 global60：181/240 = 75.42%\nexchange：211/240 = 87.92%\n\n交换一对刷新位置：+12.50 个百分点')
s.card(665,225,550,295,'97 次不变：离线动作误差','同 24 个开发状态，前 8 动作 RMSE\n原 global75：0.062792\nterminal97：0.004086\n\n平均 RMSE 降低约 93.5%')
s.claim('整套调度改进有效；自由额度与末步保护的独立贡献仍需消融。')

s=S('97 已可用，但还没有追平 165 的成功率','同 12 个任务 × 10 个原始场景；这是静态预算闭环结果。',refs['sr']+'；'+refs['frontier'])
s.table(65,220,[380,250,250,250],[['方案','fresh 调用','成功数','SR'],['完整模型','300','105 / 120','87.50%'],['global50','165','108 / 120','90.00%'],['terminal97','97','102 / 120','85.00%']],rowh=70,size=24)
s.text(75,535,1120,'97 比 165 少 41.2% 动作层重算；同机 8 状态：动作循环约 1.65×，完整 plan 约 1.14×。',23)
s.claim('完整 plan 的固定开销仍在；不能把动作层计算比例直接当作端到端加速。')

s=S('请评价这一改进，再讨论下一步动态预算','当前贡献候选：总预算下联合分配各层额度与刷新位置，并加入末步保护。',refs['impl'])
s.card(65,220,545,325,'已做到 / 还要评价','沿用 ACS 的相似度目标\n扩展各层额度与时间的联合优化\n在已标定的 12 个任务共享调度\n\n需要拆分消融、完整 BAC 对照，\n评价方法新意与适用范围。')
s.card(665,220,550,325,'下一步：每次 plan 用多少预算','现在：固定一次 inference 花 97 次。\n\n目标：一个 rollout 的不同 plan\n根据状态选择 97 / 165。\n\n局部升预算已有救回案例；\n可靠的在线选择信号仍在探索。')
s.claim('静态调度回答“给定预算怎么花”；动态预算回答“这次值得花多少”。')

# Render editable PPT and matching PDF from the same scene descriptions.
prs=Presentation();prs.slide_width=Inches(W/96);prs.slide_height=Inches(H/96)
pdf=fitz.open();issues=[];sources=[]
for i,s in enumerate(slides,1):
 s.text(55,690,1110,s.source,11,MUT);s.text(1182,686,70,f'{i:02}/{len(slides):02}',14,MUT)
 ps=prs.slides.add_slide(prs.slide_layouts[6]);page=pdf.new_page(width=W,height=H);page.insert_font(fontname='cjk',fontfile=str(fontpath))
 for e in s.e:
  kind,x,y,w,h,*rest=e
  if x<0 or y<0 or x+w>W+.1 or y+h>H+.1:issues.append({'slide':i,'element':e})
  if kind=='box':
   c=rest[0];sh=ps.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(c);sh.line.fill.background()
   page.draw_rect(fitz.Rect(x,y,x+w,y+h),color=None,fill=tuple(int(c[j:j+2],16)/255 for j in (0,2,4)))
  else:
   lines,size,c,bold=rest;shape=ps.shapes.add_textbox(Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));tf=shape.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
   for j,line in enumerate(lines):
    p=tf.paragraphs[0] if j==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(size*.75);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(c);p.space_after=Pt(0);p.line_spacing=Pt(size*1.4*.75)
    for run in p.runs:
     rpr=run._r.get_or_add_rPr();ea=OxmlElement('a:ea');ea.set('typeface','Microsoft YaHei');rpr.append(ea)
    page.insert_text((x,y+size+j*size*1.4),line,fontname='cjk',fontsize=size,color=tuple(int(c[k:k+2],16)/255 for k in (0,2,4)))
 ps.notes_slide.notes_text_frame.text=s.notes+'\n来源：'+s.source+'\nBAC原文：https://arxiv.org/html/2506.13456v2\n官方代码：https://github.com/ky-ji/BAC/blob/main/BACInfer/analysis/optimal_cache_scheduler.py'
 sources.append({'slide':i,'title':s.title,'source':s.source,'notes':s.notes})
assert not issues,issues
ppt=ROOT/'FastWAM_ACS97_原理与改进.pptx';prs.save(ppt)
pdf.save(ROOT/'FastWAM_ACS97_原理与改进.pdf')
(ROOT/'rendered').mkdir(exist_ok=True)
for i,page in enumerate(pdf):page.get_pixmap(matrix=fitz.Matrix(.75,.75)).save(ROOT/'rendered'/f'slide_{i+1:02}.png')
for start in range(0,len(slides),6):
 imgs=[Image.open(ROOT/'rendered'/f'slide_{i+1:02}.png').convert('RGB').resize((640,360)) for i in range(start,min(start+6,len(slides)))]
 sheet=Image.new('RGB',(1280,math.ceil(len(imgs)/2)*360),'#d8dfe5')
 for j,img in enumerate(imgs):sheet.paste(img,((j%2)*640,(j//2)*360))
 sheet.save(ROOT/'rendered'/f'contact_{start//6+1}.jpg')
loaded=Presentation(ppt);assert len(loaded.slides)==len(slides)
assert max(len(sl.shapes) for sl in loaded.slides)>300
(ROOT/'CONTENT_AND_SOURCES.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
(ROOT/'VALIDATION.json').write_text(json.dumps(dict(slides=len(slides),layout_issues=issues,pptx_reopened=True,editable_vectors=True,pdf='Same-source vector PDF preview; LibreOffice unavailable; not a PowerPoint-engine rendering',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ppt,ROOT/'FastWAM_ACS97_原理与改进.pdf']}),ensure_ascii=False,indent=2)+'\n')
print('BUILT',len(slides),ppt)
