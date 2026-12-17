"""Extract matched command-index video frames for first-plan rescue analysis."""
from pathlib import Path
import hashlib
import json
import argparse

import imageio_ffmpeg
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'low97_rescue_20261112_v2/runs'
CASES=[('click_alarmclock',0,0,2),('click_alarmclock',4,21,23),
       ('place_burger_fries',4,0,2),('put_bottles_dustbin',4,0,2),
       ('stack_blocks_three',9,0,2)]
DETAIL_FRAMES={
    'place_burger_fries':[96,104,112,120,122,124,126,128,136,160,204,499],
    'put_bottles_dustbin':[580,600,608,616,624,632,640,680,720,800,833,1699],
    'stack_blocks_three':[304,312,320,324,328,332,336,360,400,420,1199],
}


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(video, requested):
    reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24')
    metadata=next(reader)
    images={}
    for index, frame in enumerate(reader):
        if index in requested:
            images[index]=Image.frombytes('RGB',metadata['size'],frame)
        if index>=max(requested):break
    reader.close()
    return images,metadata


def montage(low,high,frames,out,title):
    width,height=640,480
    canvas=Image.new('RGB',(width*2,(height+32)*len(frames)+44),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((10,10),title+' | LEFT fixed97 / RIGHT only plan1=165',fill='black')
    for row,index in enumerate(frames):
        y=44+row*(height+32)
        for col,images in enumerate((low,high)):
            if index in images:
                canvas.paste(images[index],(col*width,y+28))
                text=f'frame={index}; after {index} commands; next plan={index//8+1}'
            else:text=f'frame={index}: video ended (no fabricated continuation)'
            draw.text((col*width+8,y+6),text,fill='black')
    canvas.save(out)


def head_montage(low,high,frames,out,title):
    """Only enlarge the head camera; original camera evidence remains in early/later sheets."""
    width,height=480,360
    canvas=Image.new('RGB',(width*2,(height+30)*len(frames)+30),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((5,5),title+' | LEFT fixed97 / RIGHT only plan1=165',fill='black')
    for row,index in enumerate(frames):
        y=30+row*(height+30)
        for col,images in enumerate((low,high)):
            draw.text((col*width+5,y+5),f'frame {index}; after command {index}',fill='black')
            if index in images:
                canvas.paste(images[index].crop((0,0,320,240)).resize((width,height)),(col*width,y+30))
            else:
                draw.text((col*width+5,y+60),'video ended; no continuation',fill='black')
    canvas.save(out)


def details():
    evidence=ROOT/'evidence/cold_start';evidence.mkdir(parents=True,exist_ok=True)
    for case in read(ROOT/'cold_start_sources.json'):
        task=case['task']
        if task not in DETAIL_FRAMES:continue
        requested=DETAIL_FRAMES[task]
        li,_=extract(case['baseline_video'],set(requested))
        hi,_=extract(case['upgrade_video'],set(requested))
        for start in range(0,len(requested),3):
            head_montage(li,hi,requested[start:start+3],
                evidence/f'{task}_event{start//3}.jpg',f'{task} scene{case["scene"]}')
    print('DETAIL_EXTRACTED')


def main():
    evidence=ROOT/'evidence/cold_start';evidence.mkdir(parents=True,exist_ok=True)
    records=[]
    for task,scene,low_id,high_id in CASES:
        paths=[SOURCE/task/'search/episodes'/f'{case:04d}.json' for case in (low_id,high_id)]
        low,high=map(read,paths)
        assert low['canonical_scene_id']==high['canonical_scene_id']==scene
        assert low['pair_sha256']==high['pair_sha256']
        assert not low['success'] and high['success']
        assert all(p['budget']==97 for p in low['plans'])
        assert [i for i,p in enumerate(high['plans']) if p['budget']==165]==[0]
        assert low['plans'][0]['input_sha256']==high['plans'][0]['input_sha256']
        early=list(range(0,81,8))
        later=sorted(set([96,128,160,192,224,256,320,400,500,600,700,800,1000,1200,1600,
                          high['steps']-1,low['steps']-1]))
        later=[x for x in later if 80<x<low['steps']]
        requested=set(early+later)
        li,lm=extract(low['video_path'],requested)
        hi,hm=extract(high['video_path'],requested)
        prefix=f'{task}_scene{scene}'
        for start in range(0,len(early),4):
            montage(li,hi,early[start:start+4],evidence/f'{prefix}_early{start//4}.jpg',prefix)
        for start in range(0,len(later),4):
            montage(li,hi,later[start:start+4],evidence/f'{prefix}_later{start//4}.jpg',prefix)
        records.append(dict(task=task,scene=scene,baseline=str(paths[0]),upgrade=str(paths[1]),
            baseline_sha256=sha(paths[0]),upgrade_sha256=sha(paths[1]),baseline_steps=low['steps'],upgrade_steps=high['steps'],
            baseline_video=low['video_path'],upgrade_video=high['video_path'],video_metadata=[lm,hm],
            first_input_equal=True,upgraded_plans1=[1],evidence_prefix=prefix))
    (ROOT/'cold_start_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    print('EXTRACTED',len(records))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--details',action='store_true')
    args=parser.parse_args()
    details() if args.details else main()
