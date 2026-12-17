from pathlib import Path
import json,importlib.util
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;A=R.parent
spec=importlib.util.spec_from_file_location('video_helpers',A/'all_rescue_mechanisms_20261120_v1/cold_start_events.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=json.loads((R/'CATALOG.json').read_text())['rows']
frames={'R12':[0,8,24,40,48,56,80,399],'R13':[80,88,96,104,112,128,160,192,224,256,280,300,316,400,600,899],'R14':[0,80,160,240,320,400,480,560,640,720,800,1000,1300,1699]}
meta=[]
for r in rows:
 if r['id'] not in frames:continue
 p=r['representative'];wanted=frames[r['id']]
 low,lm=m.extract(p['low_video'],set(wanted));high,hm=m.extract(p['high_video'],set(wanted))
 outputs=[]
 for start in range(0,len(wanted),4):
  part=wanted[start:start+4];w,h=400,300;img=Image.new('RGB',(2*w,(h+28)*len(part)+40),'white');d=ImageDraw.Draw(img)
  d.text((5,5),f"{r['id']} {r['task']} scene{r['scene']} | LEFT fixed97 | RIGHT boost{p['plans1']}",fill='black')
  for j,f in enumerate(part):
   y=40+j*(h+28)
   for col,bank in enumerate([low,high]):
    d.text((col*w+5,y+5),f'frame {f} | action-index alignment',fill='black')
    if f in bank:img.paste(bank[f].crop((0,0,320,240)).resize((w,h)),(col*w,y+28))
    else:d.text((col*w+5,y+60),'VIDEO ENDED - no continuation',fill='black')
  out=R/'evidence'/f"{r['id']}_{start//4:02d}.jpg";img.save(out);outputs.append(str(out))
 meta.append(dict(id=r['id'],frames=wanted,metadata=[lm,hm],sheets=outputs))
 print('EXTRACTED',r['id'],len(outputs),flush=True)
(R/'VIDEO_EVIDENCE.json').write_text(json.dumps(meta,indent=2)+'\n')
