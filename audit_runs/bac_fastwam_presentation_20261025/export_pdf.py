"""Render the PPT's shared scene graph as a searchable PDF with embedded CJK.

Run with PYTHONPATH=/tmp/bac_fastwam_pdf_deps python export_pdf.py.
No changes to the original presentation or experiment files.
"""
from pathlib import Path
import json
import hashlib
import pymupdf as fitz
from PIL import Image, ImageOps, ImageDraw

OUT = Path(__file__).resolve().parent
slides = json.loads((OUT / 'slides.json').read_text())
fonts = {'cjk': fitz.Font('cjk'), 'normal': fitz.Font('helv'), 'bold': fitz.Font('hebo')}
doc = fitz.open()
adjustments = []
missing = set()

def color(c):
    return tuple(int(c[i:i+2],16)/255 for i in (0,2,4))

def runs(line, bold):
    result = []
    latin = 'bold' if bold else 'normal'
    for ch in line.replace('\u2212', '-'):
        name = latin if fonts[latin].has_glyph(ord(ch)) else 'cjk'
        if not fonts[name].has_glyph(ord(ch)):
            missing.add(ch)
        if result and result[-1][0] == name:
            result[-1] = (name,result[-1][1]+ch)
        else:
            result.append((name,ch))
    return result

def run_width(r, size):
    return sum(fonts[name].text_length(t,fontsize=size) for name,t in r)

for idx,s in enumerate(slides):
    page = doc.new_page(width=1280,height=720)
    page.insert_font(fontname='CJKEmbedded',fontbuffer=fonts['cjk'].buffer)
    for e in s['els']:
        box = fitz.Rect(e['x'],e['y'],e['x']+e['w'],e['y']+e['h'])
        if e['kind']=='rect':
            page.draw_rect(box,color=color(e['stroke']) if e.get('stroke') else None,
                           fill=color(e['fill']),width=1,radius=.08 if e.get('radius') else None)
            continue
        lines = [runs(t,e['bold']) for t in e['lines']]
        size = e['size']
        max_width = max((run_width(r,size) for r in lines),default=0)
        if max_width > e['w']-3:
            size *= (e['w']-3)/max_width
            adjustments.append({'slide':idx+1,'text':e['text'], 'original_size':e['size'],'pdf_size':size})
        for j,r in enumerate(lines):
            tw = run_width(r,size)
            x = e['x'] + (e['w']-tw)/2 if e['align']=='center' else e['x']+e['w']-tw if e['align']=='right' else e['x']
            y = e['y']+e['size']*.99+j*e['size']*1.30
            for name,t in r:
                fn={'cjk':'CJKEmbedded','normal':'helv','bold':'hebo'}[name]
                c = color(e['color'])
                # Keep CJK outlines crisp; PDF text stroke widths are font-scaled.
                mode = 0
                page.insert_text((x,y),t,fontname=fn,fontsize=size,color=c,fill=c,
                                 render_mode=mode,border_width=.34 if mode else .05)
                x += fonts[name].text_length(t,fontsize=size)
        if e.get('link'):
            page.insert_link({'kind':fitz.LINK_URI,'from':box,'uri':e['link']})

doc.set_metadata({'title':'BAC × FastWAM：固定缓存验证与动态预算探索',
                  'subject':'21页中文研究汇报；实验结果、方法、动态预算与评估边界',
                  'author':'FastWAM research discussion',
                  'creator':'PPT shared-layout PDF export',
                  'keywords':'BAC, FastWAM, Global50, ACS, 动态缓存预算'})
doc.set_toc([[1,f'{i+1:02d}  {s["title"]}',i+1] for i,s in enumerate(slides)])
doc.subset_fonts()
pdf = OUT/'BAC_FastWAM_20261025.pdf'
doc.save(pdf,garbage=4,deflate=True)
doc.close()

check = fitz.open(pdf)
assert len(check)==21
assert not missing, f'Missing glyphs: {missing}'
text='\n'.join(p.get_text() for p in check)
for token in ['Global50','58.73','42.95','0.002904','动态','相似度']:
    assert token in text, f'Text extraction failed: {token}'
preview = OUT/'pdf_preview'
preview.mkdir(exist_ok=True)
thumbs=[]
for i,page in enumerate(check):
    pix=page.get_pixmap(matrix=fitz.Matrix(.4,.4),alpha=False)
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im=ImageOps.expand(im,border=2,fill='#CDD5DF')
    thumbs.append(im)
    if i in [0,6,7,9,10,15,16]:
        page.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False).save(preview/f'slide_{i+1:02d}.png')
sheet=Image.new('RGB',(3*516,7*292),'#DCE3ED')
for i,im in enumerate(thumbs): sheet.paste(im,((i%3)*516,(i//3)*292))
sheet.save(preview/'contact_sheet.jpg',quality=88)
report={'pages':len(check),'width':1280,'height':720,'missing_glyphs':list(missing),
        'searchable_text_checked':True,'all_pages_rasterized':True,
        'embedded_fonts':[list(f) for f in check[0].get_fonts()],
        'fit_adjustments':adjustments,'bytes':pdf.stat().st_size,
        'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'source':'Same editable scene graph used to generate the PPTX; not LibreOffice conversion.'}
(OUT/'pdf_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'pdf':str(pdf),'pages':len(check),'bytes':pdf.stat().st_size,
                  'missing_glyphs':list(missing),'fit_adjustments':len(adjustments)},ensure_ascii=False))
