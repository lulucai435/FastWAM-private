from pathlib import Path
import json,sys,hashlib,zipfile,math,csv
ROOT=Path(__file__).resolve().parent;A=ROOT.parent;OLD=A/'acs97_explainer_20261121_v1'
sys.path.insert(0,str(OLD/'deps'))
import fitz
from PIL import Image
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
W,H=1600,900
INK='172C43';MUT='64778A';TEAL='007F87';BLUE='426CB2';PALE='E7F3F2';LIGHT='EFF3F7';WHITE='FFFFFF';AMBER='FBF0DF';ORANGE='B66B2C';RED='A54B41'
fontpath=OLD/'fonts/NotoSansCJKsc-Regular.otf';font=fitz.Font(fontfile=str(fontpath));slides=[]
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
  self.box(0,0,W,H,WHITE);self.text(45,18,1500,'FASTWAM  /  动态预算探索：从局部救回到相似度假说',16,MUT)
  self.text(45,53,1510,title,34,INK,True);self.text(47,105,1500,sub,21,MUT)
 def box(self,x,y,w,h,c=LIGHT):self.e.append(('box',x,y,w,h,c))
 def text(self,x,y,w,t,sz=25,c=INK,bold=False):
  ls=wrap(t,sz,w);self.e.append(('text',x,y,w,len(ls)*sz*1.3+3,ls,sz,c,bold))
 def img(self,path,x,y,w,h):
  im=Image.open(path);k=min(w/im.width,h/im.height);ww=im.width*k;hh=im.height*k;self.e.append(('img',x+(w-ww)/2,y+(h-hh)/2,ww,hh,str(path)))
 def table(self,x,y,widths,rows,rh=43,sz=20):
  for i,row in enumerate(rows):
   xx=x
   for w,t in zip(widths,row):
    assert len(wrap(t,sz,w-18))*sz*1.3+10<rh,(self.title,t)
    self.box(xx,y+i*rh,w-2,rh-2,PALE if i==0 else LIGHT);self.text(xx+9,y+i*rh+5,w-18,t,sz,TEAL if i==0 else INK,i==0);xx+=w
 def foot(self,t):self.box(45,817,1510,2,TEAL);self.text(47,829,1500,t,19,TEAL,True)
 def card(self,x,y,w,title,body,h=150,c=PALE):
  self.box(x,y,w,h,c);self.text(x+18,y+12,w-36,title,27,TEAL,True);self.text(x+18,y+61,w-36,body,23)
D=json.loads((ROOT/'TASK_ANALYSIS.json').read_text()); base=A/'full_trajectory_similarity_20261121_v1';rawimg=base/'raw_table_comparison/all_plans_similarity.png';qimg=base/'score97_plot/all_tasks_score97.png';upimg=base/'score97_plot/all_tasks_first165_then97.png'
assert sum(r['baseline_success'] for r in D)==102 and sum(len(r['rescue_scenes']) for r in D)==7
assert sum(r['second']>r['first'] for r in D)==12 and sum(r['first_min'] for r in D)==4 and sum(r['first']<r['later_mean'] for r in D)==11
s=S('① 原目标是逐 plan 分配预算；先验证“局部加算能否救回”','简单 inference 用 97，困难 inference 用 165，希望在整条 rollout 上兼顾成功率与耗时。','plan1_value_discovery_20261122_v2/COHORT.json；rescue_case_analysis_20261123_v1/REPORT_ZH.md')
s.card(50,160,470,'目标','每次 plan 根据当前状态选预算；\n改进 ACS 负责执行预算。')
s.card(565,160,470,'遇到的瓶颈','动作变化、世界信息等信号已探索；\n尚未得到可靠的在线选择规则。')
s.text(1050,179,460,'于是先问一个更小的问题',29,ORANGE,True);s.text(1050,231,460,'已知 97 失败时，只增加少量 plan 的计算，结局会不会变？',26)
s.card(50,354,470,'固定 97：102 / 120 成功','12 个任务 × 每任务 10 个初始场景\n剩余 18 条失败进入干预实验。',176)
s.card(565,354,470,'只把 plan 1 改成 165','其余 plan 均为 97\n仅在首 plan 增加 68 次 fresh block。',176)
s.card(1080,354,470,'7 条救回，11 条仍失败','7 / 18 = 38.9% 的原失败被救回\n救回分布在 task 3、9、10、11。',176,c=AMBER)
s.text(60,579,1460,'发现：很早的一次计算改变，就能让后续闭环走向不同结局。',31,TEAL,True)
s.text(60,640,1455,'接着提出假说：首个 plan 的跨去噪残差相似度较低，是否更不适合缓存复用？\n于是查看每任务逐 plan 相似度，并进一步干预相似度低的 task 5。',27)
s.foot('原 102 条成功轨迹未完整测试首 plan 升级：不能把 102 + 7 = 109 写成动态策略实测 SR。')
s.notes='本PPT为已有证据总结，不训练分类器、不新跑GPU实验。97/165均指动作block fresh调用数，不等于含世界侧固定开销的端到端时延；闭环终止时刻还会影响总耗时。首plan从1起算，scene从0起算。'

s=S('② 每任务相似度与首 plan 救回：能看到对应关系，但不是一条规律','左侧相似度来自每任务 1 条数据集轨迹；右侧来自该任务 10 个闭环初始场景，两批状态并不相同。','full_trajectory_similarity_20261121_v1/raw_table_comparison/ALL_PLANS_RAW_SIMILARITY.csv；COHORT.json')
cn=['调整瓶子','锤击方块','方块排序','按闹钟','交接方块','挂杯子','开笔记本','开微波炉','放置 A 到 B','摆汉堡薯条','扔瓶子','堆三块积木']
rows=[['task / 任务','全程均值','首 plan','97 成功','首 plan 救回 / 失败数','救回 scene']]
for r,n in zip(D,cn):
 f=len(r['fail_scenes']);rr=len(r['rescue_scenes']);rows.append([f"{r['task']}  {n}",f"{r['mean']:.6f}",f"{r['first']:.6f}",f"{r['baseline_success']}/10",f'{rr}/{f}' if f else '不适用：无原失败',','.join(map(str,r['rescue_scenes'])) if rr else '—'])
s.table(50,157,[286,192,192,170,360,300],rows,43,21)
s.text(60,739,1470,'task 3 全程均值最高却救回 3 条；task 10 首点最低且救回 2 条；task 5 全程均值最低但首点并非最低。',23,TEAL,True)
s.foot('task 5 的“全程平均最低”不能直接解释“首 plan 升级 0/4 救回”；这仍是待检验的机制假说。')
s.notes='表为任务层面描述性并列，不做救回标签训练或阈值拟合。相似度全程均值是该任务一条轨迹的plan均值，不是多场景任务总体平均。原失败场景：t3 0/1/4/6；t4 3；t5 1/2/8/9；t6 5；t7 5/7；t9 4；t10 0/4/6/9；t11 9。'

s=S('③ 原始相似度：首次 plan 普遍低于第二次，但并非总是最低','每个输入都有 30 张 10 × 10 表；每层取 45 个非对角步对均值，再对 30 层平均。','raw_table_comparison/ALL_PLANS_RAW_SIMILARITY.csv；all_plans_similarity.png')
s.img(rawimg,25,143,915,652)
s.card(966,157,580,'12 / 12','第二次输入的相似度高于第一次。',135)
s.card(966,310,580,'4 / 12','第一次是整条轨迹的最低点。',135)
s.card(966,463,580,'11 / 12','第一次低于其余输入的平均值；\n唯一例外是 task 5。',145)
s.text(982,638,545,'task 5：全程均值 0.904696；\n首点 0.907692；最低点在输入 30。\n后期低谷拉低了它的全程均值。',25)
s.foot('12 条数据集轨迹，共 457 个离线输入；不是固定 97 闭环失败轨迹，也不是失败场景相似度的直接证据。')
s.notes='原始相似度图完整嵌入。离线每8帧采样，统一seed42，Full300残差构造表。不能将这里的输入30映射成另一个闭环失败scene的plan30。'

s=S('④ 固定 97 score：同一执行表在不同状态上的匹配程度','保持相同预算、相同执行表，观察它沿轨迹的相似度代理得分变化。','score97_plot/all_tasks_score97.png；PLANS.csv；RAW_VS_SCORE_CORRELATION.json')
s.img(qimg,25,143,915,652)
s.text(973,166,565,'Q97(s) = Σ层 Σ步 S_l[a_l(t), t]',29,TEAL,True)
s.text(973,223,565,'共 300 项：97 个刷新项为 1，\n203 个复用项读取缓存来源步的相似度。',26)
s.card(965,338,580,'与原始相似度趋势接近','两者来自相同残差表；\n并不是两份独立的机制证据。',161)
s.text(978,535,548,'task 5 后期 score 较低，提出了另一个问题：\n若在这些低谷或下降之前多算，能否挽救失败？',26)
s.text(978,663,548,'注意：score 衡量残差方向的近似；\n它并未直接评价动作是否能完成任务。',24,ORANGE,True)
s.foot('同预算的 score 差异可以描述缓存匹配难度；低 score 是否意味着升级收益，必须通过闭环干预检验。')
s.notes='完整嵌入用户指定Image #2。使用旧固定97（有每去噪步至少1层刷新约束），不是最新去覆盖约束执行表。原始相似度与score相关性不能证明因果。'

s=S('⑤ 首 plan 改为 165：score 上升，但不能据此解释救回','这张图只对相同保存状态重新计分：首点换 165 表，后续点继续用原 97 表。','score97_plot/all_tasks_first165_then97.png；FIRST165_THEN97.json')
s.img(upimg,25,143,915,652)
s.text(974,162,570,'项数始终是 300；\n增加的是直接得到 1 的刷新项。',28,TEAL,True)
s.text(976,257,560,'Q97 = 97 + Σ 203 个复用项\nQ165 = 165 + Σ 135 个复用项',27)
s.card(965,372,580,'更高预算，自带 score 优势','更多位置刷新，后续缓存也可能更新。\n因此橙点普遍升高不意外。',171,c=AMBER)
s.text(980,577,550,'task 5 首点：\n296.345 → 299.314（+2.969）\n但原失败 scene 1 / 2 / 8 / 9\n首 plan 升级全部仍失败。',25)
s.foot('这不是首 plan 升级后的闭环 score 曲线。图上后续点相同，是因为状态被固定，不代表实际轨迹不变。')
s.notes='完整嵌入用户指定Image #1。Full-path相似度表对两张固定执行表计分；不声称165动作实际残差路径与Full完全一致。首点增益是离线近似得分，不等价SR或动作改善。'

s=S('⑥ Task 5：从低谷、下降起点到平稳段，闭环干预大多未救回','原 120 中挂杯 scene 1 / 2 / 8 / 9 均固定 97 失败；本轮沿这些实际失败轨迹重新扫描相似度。','mug_similarity_rescue_20261122_v1；mug_similarity_onset_20261122_v1；mug_fixed_p12_14_20261122_v1/results')
rows=[['探索','升级窗口设计','结果'],['首 plan','4 个 scene 均只把 plan 1 变为 165','0 / 4 救回'],['低谷与附近','低谷单点、前一 plan、低谷 ±1；普通位置对照','20 条干预全部失败'],['下降起点','起点单点、起点连续 3 次、起点持续至原低谷','12 项对照全部失败'],['平稳段对照','单点、连续 3 次、与下降段等长窗口','12 项中仅 scene 2 的 12–14 成功'],['统一 plan 12–14','把成功窗口补测到 scene 1 / 8 / 9','新增 3 条均失败；scene 2 复用成功']]
s.table(50,161,[240,780,480],rows,66,23)
s.text(59,590,1480,'下降起点 → 原低谷：scene 1 为 37–46；scene 2 为 38–44；scene 8 为 26–29；scene 9 为 41–50。',24)
s.text(59,641,1480,'平稳段的 3 次升级窗口：scene 1 为 3–5；scene 2 为 12–14（成功）；scene 8 为 16–18；scene 9 为 4–6。',24)
s.box(50,699,1500,87,AMBER);s.text(68,715,1460,'这组结果没有支持“相似度越低越该升预算”。task 5 并非完全救不回：较早实验中 scene 8 仅升 plan 7 也成功。',25,ORANGE,True)
s.foot('均为已暴露失败场景上的开发实验；并非逐 plan 穷举。24 项起点/平稳对照含 1 项复用，统一窗口含 1 项复用。')
s.notes='低谷20条不含4条固定97复现。起点/平稳24项中scene8 onset_single p26复用先前ordinary_single，所以共23条新运行。统一p12–14共4项，其中scene2复用发现样本，其余3条新运行。不能把这些计数当独立场景数或总体SR。'

s=S('⑦ 同一 task、不同 scene、不同窗口：预算收益没有简单单调性','scene 2 提供了一个更细的反例：平稳段连续 3 次有效，但单次或延长窗口都无效。','mug_similarity_onset_20261122_v1/results/REPORT_ZH.md；rescue_case_analysis_20261123_v1/WINDOW_EXTENSION_CONTRASTS.json')
rows=[['同一挂杯 scene 2','预算序列','结果'],['固定 97','全部 plan = 97','失败：113 plans'],['只升 plan 12','12 = 165，其余 97','失败：113 plans'],['升 plan 12–14','12、13、14 = 165，其余 97','成功：40 plans / 317 actions'],['升 plan 12–18','12 至 18 = 165，其余 97','失败：113 plans']]
s.table(50,166,[360,710,430],rows,63,25)
s.card(50,516,725,'成功窗口处于什么阶段？','plan 12–14 已持杯搬运，准备中间放置；\n不是首次接触前。最终差异在后续挂放稳定性。',160)
s.card(815,516,735,'增加预算不保证收益更大','12–14 与 12–18 分支前 14 个 plan 动作相同；\nplan 15 仍同输入，追加升级后才开始分岔。',160,c=AMBER)
s.text(63,708,1460,'成功分支平均 102.1 次 fresh block / plan：97 + 3 × 68 / 40。\n这是单个案例的计算量；尚不是跨任务在线策略的速度—SR 结果。',25,TEAL,True)
s.foot('挂杯延长分支在 plan 15–18 都追加升级，因此不能把其最终失败只归因于 plan 15 一次。')
s.notes='全97失败900动作、113plans；成功317动作40plans，3高37低，总fresh4084。这里只使用案例已记录值，不新增实验、不用标签拟合分类器。两分支前缀动作hash已在WINDOW_EXTENSION_CONTRASTS核对。'

s=S('⑧ 目前得到的是局部救回证据，尚缺可靠的在线预算依据','这条探索路线已经把问题从“多算会不会有用”，推进到“对哪个状态、何时开始、何时停止”。','本页综合前述数据；完整文件与SHA256见 CONTENT_AND_SOURCES.json / SOURCE_PINS.json')
s.card(50,167,735,'已证实的观察','① 原 18 条失败中，仅升首 plan 救回 7 条。\n② 12 条数据集轨迹均首点低于第二点。\n③ task 5 某些局部窗口有效，更多预算不单调更好。',237)
s.card(815,167,735,'仍未证实的解释','① 首 plan 相似度较低就是 7 条救回的原因。\n② task 5 全程相似度低解释首 plan 0/4 救回。\n③ 相似度低谷能可靠定位值得升预算的 plan。',237,c=AMBER)
s.text(63,449,1470,'更准确的当前故事',31,TEAL,True)
s.text(63,510,1460,'改进 ACS 提供低成本的固定 97 基础；局部提高至 165 确实能改变部分失败结局。\n相似度揭示了状态差异，却尚未成为有效的预算规则。task 5 的反例进一步表明：\n需要解释计算变化如何影响后续动作与物体状态，而不只是寻找最低分。',28)
s.box(50,674,1500,115,LIGHT);s.text(69,690,1460,'下一步讨论重点：把同一场景的成功 / 失败预算分支对齐，追踪首次物理事件差异。\n提出机制后，再冻结规则并在新场景验证；不拿少量救回标签反复挑选分类器。',25)
s.foot('最终目标不变：在一个 rollout 内逐 plan 调预算，用真实闭环 SR 和端到端耗时判断是否取得平衡。')
s.notes='本稿保留用户探索脉络，但把观测与机制猜测明确分开。未把原102成功与新7救回拼接成动态策略总体实测成功率。'

prs=Presentation();prs.slide_width=Inches(W/96);prs.slide_height=Inches(H/96);pdf=fitz.open();boundchecks=[]
for i,s in enumerate(slides,1):
 s.text(45,876,1440,s.source,10,MUT);s.text(1504,871,70,f'{i}/{len(slides)}',15,MUT)
 ps=prs.slides.add_slide(prs.slide_layouts[6]);page=pdf.new_page(width=W,height=H);page.insert_font(fontname='cjk',fontfile=str(fontpath))
 for e in s.e:
  kind,x,y,w,h,*rest=e;assert x>=0 and y>=0 and x+w<=W+1 and y+h<=H+1,(i,e)
  if kind=='box':
   c=rest[0];sh=ps.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(c);sh.line.fill.background();page.draw_rect(fitz.Rect(x,y,x+w,y+h),color=None,fill=tuple(int(c[j:j+2],16)/255 for j in (0,2,4)))
  elif kind=='img':
   p=rest[0];ps.shapes.add_picture(p,Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));page.insert_image(fitz.Rect(x,y,x+w,y+h),filename=p)
  else:
   lines,sz,c,bold=rest;sh=ps.shapes.add_textbox(Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96));tf=sh.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
   for j,line in enumerate(lines):
    assert all(font.has_glyph(ord(ch)) for ch in line if not ch.isspace()),line
    p=tf.paragraphs[0] if j==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(sz*.75);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(c);p.space_after=Pt(0);p.line_spacing=Pt(sz*1.3*.75)
    for run in p.runs:
     ea=OxmlElement('a:ea');ea.set('typeface','Microsoft YaHei');run._r.get_or_add_rPr().append(ea)
    page.insert_text((x,y+sz+j*sz*1.3),line,fontname='cjk',fontsize=sz,color=tuple(int(c[k:k+2],16)/255 for k in (0,2,4)))
 ps.notes_slide.notes_text_frame.text=s.notes+'\n来源（均相对于 /data/code/FastWAM/audit_runs/）：\n'+s.source
ppt=ROOT/'FastWAM_动态预算与局部救回_证据总结.pptx';prs.save(ppt);pdf.save(ROOT/'FastWAM_动态预算与局部救回_证据总结.pdf',deflate=True,garbage=4)
(ROOT/'rendered').mkdir(exist_ok=True);sheet=Image.new('RGB',(1600,1800),'white')
for i,p in enumerate(pdf):
 path=ROOT/'rendered'/f'slide_{i+1:02}.png';p.get_pixmap(matrix=fitz.Matrix(1,1)).save(path);im=Image.open(path).convert('RGB').resize((800,450));sheet.paste(im,((i%2)*800,(i//2)*450))
sheet.save(ROOT/'rendered/contact.jpg')
with zipfile.ZipFile(ppt) as z:assert z.testzip() is None;media=[z.read(n) for n in z.namelist() if n.startswith('ppt/media/')]
assert len(Presentation(ppt).slides)==8
for f in [qimg,upimg,rawimg]:assert f.read_bytes() in media, f
sources=[base/'raw_table_comparison/ALL_PLANS_RAW_SIMILARITY.csv',base/'PLANS.csv',A/'plan1_value_discovery_20261122_v2/COHORT.json',A/'rescue_case_analysis_20261123_v1/REPORT_ZH.md',A/'rescue_case_analysis_20261123_v1/WINDOW_EXTENSION_CONTRASTS.json',rawimg,qimg,upimg]+[A/d/'results/REPORT_ZH.md' for d in ['mug_similarity_rescue_20261122_v1','mug_similarity_onset_20261122_v1','mug_fixed_p12_14_20261122_v1']]
(ROOT/'SOURCE_PINS.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},ensure_ascii=False,indent=2)+'\n')
(ROOT/'CONTENT_AND_SOURCES.json').write_text(json.dumps([dict(page=i+1,title=s.title,source=s.source,notes=s.notes) for i,s in enumerate(slides)],ensure_ascii=False,indent=2)+'\n')
(ROOT/'VALIDATION.json').write_text(json.dumps(dict(slides=8,zip_integrity=True,reopened=True,shape_bounds_passed=True,table_fit_passed=True,missing_glyphs=[],all_three_original_images_embedded_byte_identical=True,PDF_preview='Same-source rendering; not rendered by Office',source_data_rows=457,original_cohort=120,original_low_success=102,plan1_rescued=7),ensure_ascii=False,indent=2)+'\n')
print(ppt)
