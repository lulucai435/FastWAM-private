"""Extract front-camera samples from paired experimental records for offline review."""
import csv
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root/'review_failures68.csv').open()))

def extract(row):
    video = cv2.VideoCapture(row['video68'])
    n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    result = Image.new('RGB', (8*157, 131), 'white')
    draw = ImageDraw.Draw(result)
    draw.text((1,115), row['task']+' #'+row['scene']+' / '+str(n),fill='black')
    for i, f in enumerate([0,.12,.22,.32,.44,.58,.76,.99]):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(f*(n-1)))
        ok, frame = video.read()
        assert ok
        h,w = frame.shape[:2]
        front = cv2.resize(frame[:h//2,:w//2], (155,114))
        result.paste(Image.fromarray(cv2.cvtColor(front,cv2.COLOR_BGR2RGB)), (157*i, 0))
    video.release()
    return result

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(rows),9):
            page = Image.new('RGB',(157*8,131*9),'white')
            for j, strip in enumerate(pool.map(extract,rows[i:i+9])):
                page.paste(strip,(0,131*j))
            page.save(root/f'failures_{i//9+1}.jpg',quality=90)
