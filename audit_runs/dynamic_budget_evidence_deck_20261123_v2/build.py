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
s=S('① 动态预算：先验证“少数 plan 多算，能不能救回”','目标：每次 plan 按需要选择 97 / 165，在整条 rollout 上兼顾成功率与时间。','COHORT.json；rescue_case_analysis_20261123_v1/REPORT_ZH.md')
s.card(50,165,470,'固定 97','102 / 120 成功\n18 条失败进入干预实验。',155)
s.card(565,165,470,'只升首 plan','plan 1 用 165，其余用 97\n每条轨迹仅增加 68 次 block 计算。',155)
s.card(1080,165,470,'救回 7 条','7 / 18 原失败转为成功\n11 条仍失败。',155,c=AMBER)
s.text(60,365,1460,'尚未找到可靠的预算信号 → 先验证局部升预算的潜力 → 再分析为什么有效',28,TEAL,True)
s.table(60,435,[490,470,520],[['首 plan 救回任务','救回 / 原失败','救回 scene'],['task 3 · 按闹钟','3 / 4','0、4、6'],['task 9 · 摆汉堡薯条','1 / 1','4'],['task 10 · 扔瓶子','2 / 4','4、6'],['task 11 · 堆三块积木','1 / 1','9']],59,25)
s.foot('这是 18 条原失败的干预结果；原 102 条成功未全部测试升级，不能据此宣称动态策略实测 109 / 120。')
s.notes='完整探索与来源见v1。其他原失败task4 1条、task5 4条、task6 1条、task7 2条首次升级均未救回。未训练分类器。block计算次数不是端到端时间，在线预算信号与速度—SR平衡仍未验证。'

s=S('② 首 plan 相似度普遍偏低；task 5 的低谷更多出现在后期','12 个任务各取 1 条数据集轨迹，共 457 个输入；与救回实验不是同一批状态。','ALL_PLANS_RAW_SIMILARITY.csv；score97_plot/all_tasks_score97.png；COHORT.json')
s.img(qimg,25,145,845,655)
s.text(895,148,650,'原始相似度：12/12 首点低于第 2 点；\n11/12 首点低于后续均值（例外：task 5）。',24,TEAL,True)
rows=[['task','全程均值','首 plan','救回/原失败']]
for r in D:
 f=len(r['fail_scenes']);rows.append([str(r['task']),f"{r['mean']:.4f}",f"{r['first']:.4f}",f"{len(r['rescue_scenes'])}/{f}" if f else '无原失败'])
s.table(895,233,[95,170,170,205],rows,38,21)
s.text(900,746,635,'task 5 全程均值最低，但首点并非最低；\n不能据此解释它为何首 plan 0/4 救回。',22,ORANGE,True)
s.foot('左图为固定 97 score，右表为原始相似度：两者趋势接近，但不是两份独立证据。')
s.notes='完整嵌入指定Image #2。原始相似度每层平均45个非对角去噪步对，再平均30层。首点是全轨迹最低4/12。任务顺序0调整瓶子1锤击方块2方块排序3按闹钟4交接方块5挂杯6开笔记本7开微波炉8放A到B9摆汉堡薯条10扔瓶子11堆三块积木。score是同一97执行表在Full残差表上的300项得分。表中全程均值只代表该任务一条样本轨迹，不是任务总体统计。'

s=S('③ 首 plan 升至 165，score 明显提高；这还不能解释救回','同一批保存状态离线计分：仅首点使用 165 执行表，后续仍按 97 计分。','score97_plot/all_tasks_first165_then97.png；FIRST165_THEN97.json')
s.img(upimg,25,143,915,652)
s.card(965,175,580,'更多计算，本来就容易得高分','总项数仍为 300；\n刷新项直接为 1，复用项读取相似度。',170)
s.text(985,390,540,'97：97 个刷新 + 203 个复用\n165：165 个刷新 + 135 个复用',28)
s.card(965,514,580,'task 5 的对照','首点 score：296.345 → 299.314\n但 scene 1、2、8、9 首 plan 升级均失败。',175,c=AMBER)
s.foot('这张图不是升级后的闭环轨迹；score 提高，不等于动作更好或任务能成功。')
s.notes='完整嵌入指定Image #1。后续点完全相同因为输入固定，真实干预会改变未来环境状态。两种预算均在Full-path残差表计分，不是各自闭环运行后的相似度。新增刷新还会改变之后复用所读的缓存。'

s=S('④ Task 5：试过低谷与下降起点，多数无效；局部窗口仍能救回','原失败 scene 1 / 2 / 8 / 9：沿各自的固定 97 失败轨迹分析，再重跑预算干预。','mug_similarity_rescue / mug_similarity_onset / mug_fixed_p12_14_20261122_v1；rescue_case_analysis_20261123_v1')
s.table(50,165,[430,620,450],[['升级位置','测试设计','结果'],['首 plan','4 个失败 scene，仅升 plan 1','0 / 4 救回'],['相似度低谷及附近','单点、前一点、连续 3 次及对照','20 条均失败'],['下降起点','单点、连续 3 次、持续至低谷','12 项均失败'],['平稳段','单点、连续 3 次、等长窗口','12 项中 1 项成功'],['统一 plan 12–14','将成功窗口补测到 scene 1 / 8 / 9','新增 3 条均失败']],62,24)
s.card(50,577,735,'唯一平稳段成功：scene 2','只升 plan 12：失败\n升 plan 12–14：成功；延长到 12–18：失败',151)
s.card(815,577,735,'并非 task 5 都救不回','更早实验：scene 8 只升 plan 7 也成功。\n有效窗口随初始场景变化。',151,c=AMBER)
s.text(60,759,1470,'已有局部救回的证据，但“相似度低就升预算”尚未成为可靠规则。',29,TEAL,True)
s.foot('当前问题：如何识别值得升预算的状态，以及何时恢复 97；更多计算不保证更高成功率。')
s.notes='并非逐plan穷举。起点/平稳共24项含1项复用；统一12–14的新3条与scene2复用结果合计4场景。原102成功不混入该失败场景探索。scene2 p12–14已持杯搬运准备中间放置；成功40plans317actions平均102.1fresh/plan。延长p12–18与p12–14前14plan动作相同，p15输入仍同；不能把失败仅归因于p15，因p15–18都增预算。所有结果是开发场景干预，不是冻结在线策略的整体SR。'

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
ppt=ROOT/'FastWAM_动态预算与救回_4页简版.pptx';prs.save(ppt);pdf.save(ROOT/'FastWAM_动态预算与救回_4页简版.pdf',deflate=True,garbage=4)
(ROOT/'rendered').mkdir(exist_ok=True);sheet=Image.new('RGB',(1600,900),'white')
for i,p in enumerate(pdf):
 path=ROOT/'rendered'/f'slide_{i+1:02}.png';p.get_pixmap(matrix=fitz.Matrix(1,1)).save(path);im=Image.open(path).convert('RGB').resize((800,450));sheet.paste(im,((i%2)*800,(i//2)*450))
sheet.save(ROOT/'rendered/contact.jpg')
with zipfile.ZipFile(ppt) as z:assert z.testzip() is None;media=[z.read(n) for n in z.namelist() if n.startswith('ppt/media/')]
assert len(Presentation(ppt).slides)==4
for f in [qimg,upimg]:assert f.read_bytes() in media, f
sources=[base/'raw_table_comparison/ALL_PLANS_RAW_SIMILARITY.csv',base/'PLANS.csv',A/'plan1_value_discovery_20261122_v2/COHORT.json',A/'rescue_case_analysis_20261123_v1/REPORT_ZH.md',A/'rescue_case_analysis_20261123_v1/WINDOW_EXTENSION_CONTRASTS.json',rawimg,qimg,upimg]+[A/d/'results/REPORT_ZH.md' for d in ['mug_similarity_rescue_20261122_v1','mug_similarity_onset_20261122_v1','mug_fixed_p12_14_20261122_v1']]
(ROOT/'SOURCE_PINS.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},ensure_ascii=False,indent=2)+'\n')
(ROOT/'CONTENT_AND_SOURCES.json').write_text(json.dumps([dict(page=i+1,title=s.title,source=s.source,notes=s.notes) for i,s in enumerate(slides)],ensure_ascii=False,indent=2)+'\n')
(ROOT/'VALIDATION.json').write_text(json.dumps(dict(slides=4,zip_integrity=True,reopened=True,shape_bounds_passed=True,table_fit_passed=True,missing_glyphs=[],both_requested_images_embedded_byte_identical=True,PDF_preview='Same-source rendering; not rendered by Office',source_data_rows=457,original_cohort=120,original_low_success=102,plan1_rescued=7),ensure_ascii=False,indent=2)+'\n')
print(ppt)
