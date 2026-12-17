from pathlib import Path
import sys,json,hashlib,math,zipfile
ROOT=Path(__file__).resolve().parent; AUD=ROOT.parent; OLD=AUD/'acs97_explainer_20261121_v1'
sys.path.insert(0,str(OLD/'deps'))
import fitz,numpy as np
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image
W,H=1600,900
INK='172C43';MUT='64778A';TEAL='007F87';BLUE='426CB2';PALE='E7F3F2';LIGHT='EFF3F7';WHITE='FFFFFF';AMBER='FBF0DF';ORANGE='B66B2C';LINE='C7D3DE'
fontpath=OLD/'fonts/NotoSansCJKsc-Regular.otf';font=fitz.Font(fontfile=str(fontpath)); slides=[];checks=[]
def wrap(t,sz,w):
 lines=[]
 for raw in str(t).split('\n'):
  row=''
  for c in raw:
   if row and font.text_length(row+c,fontsize=sz)>w:lines.append(row);row=c
   else:row+=c
  lines.append(row)
 return lines
class S:
 def __init__(self,title,sub,source):
  self.e=[];self.title=title;self.source=source;self.notes='';slides.append(self)
  self.box(0,0,W,H,WHITE);self.text(55,23,1480,'FASTWAM × BAC / ACS  ·  总预算 97 的原理与改进',17,MUT)
  self.text(55,65,1490,title,37,INK,True);self.text(57,120,1490,sub,23,MUT)
 def box(self,x,y,w,h,c=LIGHT): self.e.append(('box',x,y,w,h,c))
 def text(self,x,y,w,t,sz=25,c=INK,bold=False):
  ls=wrap(t,sz,w);self.e.append(('text',x,y,w,len(ls)*sz*1.3+3,ls,sz,c,bold))
 def line(self,x1,y1,x2,y2,c=LINE,width=2,arrow=False):self.e.append(('line',x1,y1,x2,y2,c,width,arrow))
 def node(self,x,y,w,h,label,c=TEAL,sz=20,tc=WHITE):
  self.box(x,y,w,h,c);ls=wrap(label,sz,w-8);self.text(x+4,y+(h-len(ls)*sz*1.3)/2,w-8,label,sz,tc,True)
 def table(self,x,y,widths,rows,rh=50,sz=21):
  for i,row in enumerate(rows):
   xx=x
   for w,t in zip(widths,row):
    assert len(wrap(t,sz,w-20))*sz*1.3+14<rh,(self.title,t)
    self.box(xx,y+i*rh,w-2,rh-2,PALE if i==0 else LIGHT);self.text(xx+10,y+i*rh+8,w-20,t,sz,TEAL if i==0 else INK,i==0);xx+=w
 def foot(self,text):self.box(55,809,1490,2,TEAL);self.text(58,822,1484,text,20,TEAL,True)

def row30(s,x,y,step,mask,cache=False):
 s.text(55,y+12,70,('t' if step=='t' else f't={step}'),23,TEAL,True)
 pitch=46;bw=36;bh=58
 for l in range(30):
  skip=mask[l];s.node(x+l*pitch,y,bw,bh,str(l+1),LIGHT if skip else TEAL,17,INK if skip else WHITE)
  if l<29:s.line(x+l*pitch+bw,y+bh/2,x+(l+1)*pitch-2,y+bh/2,LINE,1.5,True)
 s.text(x+30*pitch+2,y+12,80,'输出',19,MUT)
 return [x+l*pitch+bw/2 for l in range(30)]

bank=json.loads((AUD/'corrected_budget_frontier_20261108_v1/SCHEDULES.json').read_text());arm=next(a for a in bank['arms'] if a['name']=='terminal_plain_b97');mask=np.asarray(arm['mask'],bool)
sim=np.load(AUD/'global_dynamic_cache_20261025_v1/similarity.npy')

s=S('① 从一次去噪的 30 层，得到每层跨 10 步的相似度表','图中一排是一次去噪；离线完整推理把这排重复 10 次，逐层记录 r[l,t] = h_out[l,t] − h_in[l,t]。','来源：action_residual_acs_20261019_v1/runtime.py；cache_cliff_20261029_v1/schedules.py:236')
s.text(110,169,1380,'一次去噪 t：当前动作隐状态依次流过 30 个完整动作层',22,TEAL,True)
centers=row30(s,110,207,'t',[False]*30)
s.text(110,275,1380,'每个方框都有自己的输入 h_in、输出 h_out 与 residual；这里只放大第 8 层。',21,MUT)
x8=centers[7];s.line(x8,265,x8,326,TEAL,3,True)
s.box(65,335,890,115,PALE);s.text(85,351,850,'第 8 层：  h_in[8,t]  →  F_8(·, t, 世界信息)  →  h_out[8,t]',27,INK,True);s.text(85,400,850,'保存 r[8,t] = h_out[8,t] − h_in[8,t]，覆盖整组动作 token 与通道。',23)
s.line(510,451,510,485,TEAL,3,True);s.text(65,478,890,'跨 10 次去噪采集（每一个 r 都是张量）',24,TEAL,True)
for t in range(10):s.node(65+t*89,529,80,62,f'r[8,{t+1}]',LIGHT,19,INK)
s.line(958,560,1055,560,TEAL,3,True)
s.text(1068,321,470,'第 8 层的 10 × 10 相似度表',25,TEAL,True)
s.text(1068,360,470,'S_8(i,j) = cos(r[8,i], r[8,j])',23)
for i in range(10):
 for j in range(10):
  v=float(sim[7,i,j]);k=max(0,min(1,(v-.94)/.06));c=''.join(f'{round(a+(b-a)*k):02X}' for a,b in zip((234,243,246),(0,127,135)));s.box(1123+j*23,400+i*19,21,17,c)
s.text(1068,594,470,'行：缓存来源步 i；列：目标步 j。',18,MUT)
s.text(1068,620,470,'色块为共享校准表的真实数值示例。',17,MUT)
s.box(65,644,1470,133,LIGHT);s.text(87,659,1420,'36 个状态 = 12 个任务 × 每任务 1 条 episode × 早 / 中 / 晚 3 个 inference 状态',26,INK,True)
s.text(87,704,1420,'每个状态得到 30 张表 → 36 份逐元素平均 → 共享 S，形状为 30 × 10 × 10。',25)
s.text(87,746,1420,'相似度标定是离线工作；36 是状态数，不是 36 条完整 rollout。',20,MUT)
s.foot('每层使用自己的表。部署只执行离线求出的 mask；residual 缓存每次 inference 清空重建。')
s.notes='BAC缓存粒度是SA/CA/FFN等残差子模块。本图为FastWAM整层适配。热图使用真实36状态平均第8层sim，旁边公式定义单样本到平均过程。原108状态按episode_rank分cal/val/test，各36，12任务全部参与校准。'

s=S('② 相同相似度目标：固定各层额度 → 固定全局总预算','U_l：第 l 层的刷新步集合；a_l(t)：不晚于 t 的最近刷新步。刷新位置得分为 S_l[t,t] = 1。','来源：BAC 官方 optimal_cache_scheduler.py；acs_allocation_20261101_v1/schedule_solver.py')
s.box(55,181,720,580,LIGHT);s.box(805,181,740,580,PALE)
s.text(80,201,660,'原 ACS：给定 M_l，分别求每层时间',29,BLUE,True)
s.text(830,201,680,'我们的 terminal97：额度与时间一起求',29,TEAL,True)
s.text(80,265,660,'目标：max_{U_l}  Σ_t S_l[a_l(t), t]',28,INK,True)
s.text(80,322,660,'约束：|U_l| = M_l；1 ∈ U_l',27)
s.text(80,372,660,'M_l 包含第一次刷新。每个模块用自己的表。',23)
s.text(80,437,660,'怎么求：把去噪序列切成 M_l 个缓存区间',24,BLUE,True)
s.text(80,480,660,'区间 [i,j] 得分：Φ_l(i,j) = Σ_{t=i…j} S_l(i,t)',24)
s.text(80,527,660,'动态规划寻找总分最高的 M_l 段。\n每段起点就是刷新步 → 得到 U_l。',25)
s.text(80,634,660,'示例 M_l = 4：\nU_l = {1,4,7,10}，中间步使用最近段首缓存。',24)
s.text(830,265,680,'目标：max_{U_1…U_30}  Σ_l Σ_t S_l[a_l(t),t]',26,INK,True)
s.text(830,325,680,'预算：Σ_l |U_l| = 97',28,TEAL,True)
s.text(830,379,680,'全部约束：\n• 每层 1、10 ∈ U_l（首步与末步全刷新）\n• l = 1,2,3 时，2 ∈ U_l（历史公共前缀）\n• 每个 t，至少一层满足 t ∈ U_l',24)
s.text(830,548,680,'怎么求：枚举各层允许的刷新模式，\n每层选一个，以 MILP 联合满足总预算和覆盖约束。',25)
s.text(830,658,680,'输出仍是一张执行表：\nX[t,l] = 1[t ∈ U_l]；1 = 重算，0 = 复用。',24)
s.foot('两者都是约束优化；BAC 按 SA/CA/FFN 子模块，这里以 FastWAM 整层类比。BUA 可追加刷新。')
s.notes='BAC官方按同一num_caches为SA/CA/FFN子模块加载调度，之后BUA可追加上游刷新，因此不能声称完整BAC最终次数绝对一致。图中以FastWAM整层类比。相似度目标最优不意味着动作质量/SR最优。第二步3层不是BAC必要约束，是历史33prefix设计。'

s=S('③ 从相似度到执行表：每层选一个模式，合起来恰好 97 次','每个候选模式 p 都有成本 c[l,p] 与得分 q[l,p]；选定后，刷新位置直接写成二值 mask。','来源：schedule_solver.py:57–185；corrected_budget_frontier_20261108_v1/SCHEDULES.json（terminal_plain_b97）')
for x,w,title,body in [(60,330,'输入','共享 S：30 × 10 × 10'),(440,330,'枚举','每层允许的刷新步集合 U'),(820,330,'联合求解','每层选一个，满足总成本 97'),(1200,335,'输出','X：10 步 × 30 层')]:
 s.box(x,185,w,90,PALE);s.text(x+13,194,w-26,title,24,TEAL,True);s.text(x+13,237,w-26,body,19)
 if x<1200:s.line(x+w+5,229,x+w+42,229,TEAL,2.5,True)
s.text(65,302,720,'第 8 层的部分允许候选（真实校准得分）',24,INK,True)
patterns=[(1,10),(1,4,10),(1,7,10),(1,3,8,10)]
def score(u):
 u=[t-1 for t in u];return sum(float(sim[7,a,a:b].sum()) for a,b in zip(u,u[1:]+[10]))
rows=[['模式 p / 刷新步 U','cost','score']]+[[','.join(map(str,u)),str(len(u)),f'{score(u):.5f}'] for u in patterns]
s.table(65,347,[390,120,200],rows,47,21)
s.text(65,599,720,'z[l,p] ∈ {0,1}：是否为第 l 层选择模式 p',24,TEAL,True)
s.text(65,642,720,'max  Σ_l Σ_p q[l,p] · z[l,p]\n每层选一个：Σ_p z[l,p] = 1\n总成本：Σ_l Σ_p c[l,p] · z[l,p] = 97',25)
s.text(65,750,720,'首 / 末 / 前缀条件由候选模式保证；逐步覆盖另加约束。',20,MUT)
s.text(843,304,700,'真实 terminal97：深色重算，浅色复用',24,TEAL,True)
x,y,cw,ch=885,377,20.5,31
for l in range(30):s.text(x+l*cw-1,y-28,cw+2,str(l+1),12,MUT)
for t in range(10):
 s.text(843,y+t*ch+3,38,str(t+1),20,MUT)
 for l in range(30):s.box(x+l*cw,y+t*ch,cw-1,ch-2,LIGHT if mask[t,l] else TEAL)
 s.text(1510,y+t*ch+3,50,str(int((~mask[t]).sum())),20,TEAL,True)
s.text(1503,337,66,'次数',17,MUT)
s.text(843,713,690,'30 + 3 + 1 + 1 + 1 + 3 + 22 + 5 + 1 + 30 = 97',22,TEAL,True)
s.text(843,755,690,'每层最终获得 2、3 或 4 次；同一总预算下整体选择。',21)
s.foot('当前优化的是校准相似度代理目标。枚举与 MILP 是求解方式；97 不包含世界侧等固定开销。')
s.notes='p表仅展示第8层4个可行模式，不表示只枚举4个；实际完整枚举每层所有满足mandatory的模式。layer8实际选中1,3,8,10，表中最后一行。已有旧global75为固定23层3次+7层4次。'

s=S('④ 真正执行：连续两次去噪，各层只读写自己的缓存','真实 terminal97：第 1 步 30 层全算；第 2 步只重算第 1、2、3 层，第 4–30 层复用。','来源：action_residual_acs_20261019_v1/runtime.py:38；terminal_plain_b97 真实 mask')
s.text(110,173,1400,'第 1 步：F_l(h_in, 世界信息, t=1) → h_out；缓存 r[l] ← h_out − h_in',24,TEAL,True)
cs=row30(s,110,225,1,mask[0].tolist())
for l,cx in enumerate(cs):
 s.line(cx,283,cx,339,TEAL,1.4,True);s.node(cx-18,343,36,42,f'r{l+1}',PALE,13,TEAL)
 s.line(cx,386,cx,454,ORANGE if l<3 else BLUE,1.4,l>=3)
 if l<3:
  s.line(cx-7,411,cx+7,425,ORANGE,2);s.line(cx+7,411,cx-7,425,ORANGE,2)
s.text(55,350,50,'缓存',18,MUT)
row30(s,110,460,2,mask[1].tolist())
s.text(110,535,1400,'第 2 步仍从左到右传播当前隐状态；每层使用的 h_in 来自本步上一层。',23)
s.box(65,592,705,174,PALE);s.text(85,606,665,'层 1–3：fresh → 替换自己的缓存',25,TEAL,True)
s.text(85,651,665,'h_out[l,2] = F_l(h_in[l,2], 世界信息, 2)\nr[l] ← h_out[l,2] − h_in[l,2]',24)
s.box(805,592,730,174,LIGHT);s.text(825,606,690,'层 4–30：reuse → 缓存保持第 1 步的值',25,BLUE,True)
s.text(825,651,690,'h_out[l,2] = h_in[l,2] + r[l,1]\n复用更新量；不能直接把旧 h_out[l,1] 当输出。',24)
s.foot('第二步前 3 层来自历史 33 次公共前缀；取消约束的 24 状态消融：RMSE 0.004219 → 0.004268。')
s.notes='每次inference cache=[None]*30。fresh更新r，reuse将当前hin与该层最近fresh的r逐元素相加。首步缓存用浅绿色小块展示；前3条橙色带叉说明该缓存不被复用，而是本步fresh替换。前缀消融是20261121同状态离线RMSE，不是SR。'

# Editable PowerPoint and a same-source PDF preview.
prs=Presentation();prs.slide_width=Inches(W/96);prs.slide_height=Inches(H/96);pdf=fitz.open()
for i,s in enumerate(slides,1):
 s.text(55,875,1440,s.source,11,MUT);s.text(1505,869,65,f'{i}/4',16,MUT)
 ps=prs.slides.add_slide(prs.slide_layouts[6]);page=pdf.new_page(width=W,height=H);page.insert_font(fontname='cjk',fontfile=str(fontpath))
 for e in s.e:
  kind=e[0]
  if kind=='line':
   _,x,y,x2,y2,c,lw,arrow=e
   sh=ps.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x/96),Inches(y/96),Inches(x2/96),Inches(y2/96));sh.line.color.rgb=RGBColor.from_string(c);sh.line.width=Pt(lw*.75)
   color=tuple(int(c[k:k+2],16)/255 for k in (0,2,4));page.draw_line((x,y),(x2,y2),color=color,width=lw)
   if arrow:
    ln=sh._element.spPr.get_or_add_ln();a=OxmlElement('a:tailEnd');a.set('type','triangle');ln.append(a)
    angle=math.atan2(y2-y,x2-x);size=7;pts=[(x2,y2),(x2-size*math.cos(angle-.4),y2-size*math.sin(angle-.4)),(x2-size*math.cos(angle+.4),y2-size*math.sin(angle+.4))];page.draw_polyline(pts+[pts[0]],color=color,fill=color,width=1)
   continue
  _,x,y,w,h,*rest=e
  assert x>=0 and y>=0 and x+w<=W+1 and y+h<=H+1,(i,e)
  if kind=='box':
   c=rest[0];sh=ps.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(c);sh.line.fill.background();page.draw_rect(fitz.Rect(x,y,x+w,y+h),color=None,fill=tuple(int(c[j:j+2],16)/255 for j in (0,2,4)))
  else:
   lines,sz,c,bold=rest;sh=ps.shapes.add_textbox(Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));tf=sh.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
   for j,line in enumerate(lines):
    assert all(font.has_glyph(ord(ch)) for ch in line if not ch.isspace()),line
    p=tf.paragraphs[0] if j==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(sz*.75);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(c);p.space_after=Pt(0);p.line_spacing=Pt(sz*1.3*.75)
    for run in p.runs:
     ea=OxmlElement('a:ea');ea.set('typeface','Microsoft YaHei');run._r.get_or_add_rPr().append(ea)
    page.insert_text((x,y+sz+j*sz*1.3),line,fontname='cjk',fontsize=sz,color=tuple(int(c[k:k+2],16)/255 for k in (0,2,4)))
 ps.notes_slide.notes_text_frame.text=s.notes+'\n'+s.source+'\nhttps://arxiv.org/html/2506.13456v2\nhttps://github.com/ky-ji/BAC/blob/main/BACInfer/analysis/optimal_cache_scheduler.py'
ppt=ROOT/'FastWAM_ACS97_紧凑图解.pptx';prs.save(ppt);pdf.save(ROOT/'FastWAM_ACS97_紧凑图解.pdf',deflate=True,garbage=4)
(ROOT/'rendered').mkdir(exist_ok=True)
imgs=[]
for i,p in enumerate(pdf):
 p.get_pixmap(matrix=fitz.Matrix(.8,.8)).save(ROOT/'rendered'/f'slide_{i+1:02}.png');imgs.append(Image.open(ROOT/'rendered'/f'slide_{i+1:02}.png').convert('RGB').resize((800,450)))
sheet=Image.new('RGB',(1600,900),'#'+WHITE)
for i,im in enumerate(imgs):sheet.paste(im,((i%2)*800,(i//2)*450))
sheet.save(ROOT/'rendered/contact.jpg')
with zipfile.ZipFile(ppt) as z:assert z.testzip() is None
p2=Presentation(ppt);assert len(p2.slides)==4
(ROOT/'CONTENT_AND_SOURCES.json').write_text(json.dumps([dict(title=s.title,source=s.source,notes=s.notes) for s in slides],ensure_ascii=False,indent=2)+'\n')
(ROOT/'VALIDATION.json').write_text(json.dumps(dict(slides=4,editable_vector=True,zip_integrity=True,reopened=True,bounds_passed=True,table_fit_passed=True,missing_glyphs=[],pdf='Same-source preview; not rendered by Office',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ppt,ROOT/'FastWAM_ACS97_紧凑图解.pdf']}),ensure_ascii=False,indent=2)+'\n')
print('BUILT',ppt)
