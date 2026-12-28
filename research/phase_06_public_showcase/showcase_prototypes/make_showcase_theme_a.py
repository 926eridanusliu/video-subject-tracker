"""Theme A (electric blue and lemon): 18.8-second product demo.

The editor is explicitly an accelerated illustration. Its detection box uses the
actual v17 checkpoint in the detector's 960px coordinate space; the output shot
uses decoded frames of the original export, cropped only for presentation.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'data/runs/b330b8122670'
SOURCE = ROOT / 'data/uploads/b330b8122670.mov'
EXPORT = RUN / 'export_930a57e26d7d.mp4'
TIMELINE = RUN / 'inference/timeline.csv'
CONFIG = RUN / 'inference/version_config.json'
OUT = ROOT / 'website/review/theme_a/assets/cat_showcase.webm'
POSTER = ROOT / 'website/review/theme_a/assets/cat_showcase_poster.jpg'
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
W, H, FPS = 1600, 900, 30
DELIVERY = (1280, 720)
START_FINAL = 10.5
TOTAL = START_FINAL + 250 / 30
# Crop the empty ground above and below the cat, preserving the full width.
CROP = (0, 200, 720, 920)
CHECKPOINT = 3.0
PHOTO = (810, 152, 1510, 852)
RESULT_PHOTO = (760, 50, 1540, 830)
DARK = '#163A87'
NAVY = '#315CC5'
TEAL = '#315CC5'
MINT = '#F0E722'
YELLOW = '#F0E722'
WHITE = '#ffffff'
BLACK = '#102447'
GRAY = '#4C6589'
PAPER = '#EDF4FF'
LINE = '#CBDCF3'
TRACK_COLOR = '#F0E722'

@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=2 if bold else 0)


def txt(d, xy, s, size, color=DARK, bold=False, anchor='lt'):
    d.text(xy, s, fill=color, font=font(size, bold), anchor=anchor)


def box(d, coords, color, radius=18, outline=None, width=2):
    d.rounded_rectangle(tuple(round(x) for x in coords), radius=radius, fill=color, outline=outline, width=width)


def ease(k):
    k = min(1., max(0., k))
    return k*k*(3-2*k)


def mix(a,b,k):
    return a+(b-a)*ease(k)


def point(a,b,k):
    return (mix(a[0],b[0],k),mix(a[1],b[1],k))


def check(d, x, y, color=TEAL, r=15):
    d.line([(x-r*.52,y),(x-r*.13,y+r*.39),(x+r*.66,y-r*.50)], fill=color, width=5, joint='curve')


def cursor(d, p, dt=-1):
    # Canonical desktop pointer: straight vertical left edge, diagonal tip,
    # then a narrow stem. The tip is the actual click location.
    x,y=map(round,p)
    if 0<=dt<.42:
        r=round(11+34*dt/.42)
        d.ellipse((x-r,y-r,x+r,y+r),outline='#5381EC',width=max(2,round(5*(1-dt/.42))))
    shape=[(0,0),(0,43),(12,32),(24,57),(33,53),(21,28),(41,28)]
    d.polygon([(x+a+3,y+b+4) for a,b in shape],fill='#5E7395')
    coords=[(x+a,y+b) for a,b in shape]
    d.polygon(coords,fill=WHITE)
    d.line(coords+[coords[0]],fill=BLACK,width=3,joint='curve')


def btn(d, coords, label, color=NAVY, fg=WHITE):
    box(d,coords,color,14)
    x1,y1,x2,y2=coords
    txt(d,((x1+x2)/2,(y1+y2)/2),label,30,fg,True,'mm')


def progress(d,x,y,w,p,color=TEAL):
    box(d,(x,y,x+w,y+12),'#D5E5F9',6)
    if p>0: box(d,(x,y,x+max(12,w*p),y+12),color,6)


def dashed_circle(d,x,y,r,color=WHITE):
    for a in range(0,360,18):
        d.arc((x-r,y-r,x+r,y+r),a,a+9,fill=BLACK,width=5)
        d.arc((x-r,y-r,x+r,y+r),a,a+9,fill=color,width=2)


def label(d,x,y,s='一起玩耍',size=30):
    tw=d.textlength(s,font=font(size,True))
    box(d,(x-17,y-16,x+tw+17,y+size+15),'#102447',10,YELLOW,2)
    txt(d,(x,y),s,size,WHITE,True)


class Decoder:
    def __init__(self,p):
        self.c=cv2.VideoCapture(str(p))
        if not self.c.isOpened(): raise RuntimeError(f'Cannot open {p}')
        self.fps=self.c.get(cv2.CAP_PROP_FPS)
        self.count=int(self.c.get(cv2.CAP_PROP_FRAME_COUNT))
        self.i=-1; self.image=None
    def frame(self,t):
        i=max(0,min(self.count-1,round(t*self.fps)))
        if i<self.i or i>self.i+12:
            self.c.set(cv2.CAP_PROP_POS_FRAMES,i); self.i=i-1
        while self.i<i:
            okay,f=self.c.read()
            if not okay: raise RuntimeError(f'Decode failed at {i}')
            self.image=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));self.i+=1
        return self.image
    def close(self): self.c.release()


def photo(im, frame, coords, radius=25):
    """Crop normalised source coordinates, then fill the square without stretching."""
    fw,fh=frame.size
    crop=tuple(round(v*s) for v,s in zip(CROP,(fw/720,fh/1280,fw/720,fh/1280)))
    x1,y1,x2,y2=coords
    size=(x2-x1,y2-y1)
    pic=frame.crop(crop).resize(size,Image.Resampling.LANCZOS)
    mask=Image.new('L',size,0);ImageDraw.Draw(mask).rounded_rectangle((0,0,size[0]-1,size[1]-1),radius,fill=255)
    im.paste(pic,(x1,y1),mask)


def actual_box():
    rules=json.loads(CONFIG.read_text())['rules']
    side=rules['frame_max_side']; scale=min(1,side/1280)
    with TIMELINE.open(newline='') as f:
        row=next(r for r in csv.DictReader(f) if int(r['frame_index'])==round(CHECKPOINT*30))
    assert 'T001' in row['online_track_ids'].split(';')
    track=next(t for t in json.loads(row['tracks_json']) if t['track_id']=='T001' and t['visible'])
    # The cp is definitely in the detector's 540 x 960 resized image.
    dw,dh=round(720*scale),round(1280*scale)
    v=track['box_xyxy']; xx=(v[0]*720/dw,v[2]*720/dw); yy=(v[1]*1280/dh,v[3]*1280/dh)
    assert 0<=xx[0]<xx[1]<=720 and 0<=yy[0]<yy[1]<=1280
    x1,y1,x2,y2=PHOTO; sw=(x2-x1)/(CROP[2]-CROP[0]);sh=(y2-y1)/(CROP[3]-CROP[1]);
    mapped=(x1+(xx[0]-CROP[0])*sw,y1+(yy[0]-CROP[1])*sh,x1+(xx[1]-CROP[0])*sw,y1+(yy[1]-CROP[1])*sh)
    assert x1<=mapped[0]<mapped[2]<=x2 and y1<=mapped[1]<mapped[3]<=y2
    return mapped


TRACK=actual_box()
CX,CY=(TRACK[0]+TRACK[2])/2,(TRACK[1]+TRACK[3])/2


def track_overlay(d):
    x1,y1,x2,y2=TRACK
    d.rectangle((x1,y1,x2,y2),outline='#102447',width=7)
    d.rectangle((x1,y1,x2,y2),outline=TRACK_COLOR,width=3)
    # Bright handles emphasize the measured edges without making the box heavier.
    for x,y,sx,sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        d.line([(x+sx*24,y),(x,y),(x,y+sy*24)],fill=TRACK_COLOR,width=6,joint='curve')
    box(d,(x1,y1-41,x1+178,y1-6),BLACK,8)
    txt(d,(x1+12,y1-23),'T001  推荐主体',19,TRACK_COLOR,True,'lm')


def background(dark=False):
    # Subtle two-tone gradient to keep the real footage the point of focus.
    a=np.array([249,252,255] if dark else [248,251,255],float); b=np.array([209,228,252] if dark else [230,239,252],float)
    ramp=np.linspace(0,1,H)[:,None,None]
    pixels=np.broadcast_to(a+(b-a)*ramp,(H,W,3)).astype(np.uint8)
    return Image.fromarray(pixels)


LIGHT_BG=background(); RESULT_BG=background(True)


def header(d,stage):
    d.ellipse((59,38,100,79),outline=TEAL,width=5)
    d.ellipse((71,50,88,67),fill=TEAL)
    txt(d,(119,60),'视频主体跟随',30,DARK,True,'lm')
    txt(d,(60,108),'操作示意 · 已加速',18,GRAY,False,'lm')
    labels=('导入视频','模型分析','添加文字','导出成片')
    for i,s in enumerate(labels):
        x=588+235*i
        active=i==stage
        if active: box(d,(x,31,x+222,88),NAVY,28)
        else: box(d,(x,31,x+222,88),WHITE,28,LINE,2)
        txt(d,(x+22,59),f'{i+1:02d}',21,MINT if active else TEAL,True,'lm')
        txt(d,(x+66,59),s,24,WHITE if active else DARK,True,'lm')
    d.line((60,125,1510,125),fill=LINE,width=2)


def panel(im,t,stage,raw,rendered):
    d=ImageDraw.Draw(im)
    box(d,(59,151,775,852),WHITE,26,LINE,2)
    preview_t = (0.65 + (t - 1.65) * .8 if stage == 0 else
                 min(CHECKPOINT, 2.09 + (t - 3.45) * .93) if stage == 1 else
                 CHECKPOINT if stage == 2 else
                 CHECKPOINT + (t - 8.35))
    photo(im, rendered.frame(preview_t) if stage == 3 else raw.frame(preview_t), PHOTO)
    d=ImageDraw.Draw(im)
    box(d,(PHOTO[0]+15,PHOTO[1]+15,PHOTO[0]+188,PHOTO[1]+55),BLACK,16)
    txt(d,(PHOTO[0]+101,PHOTO[1]+35),'位置预览' if stage==2 else '导出预览' if stage==3 else '原始素材',20,WHITE,True,'mm')
    if stage==0:
        txt(d,(100,199),'导入视频',58,DARK,True)
        txt(d,(102,276),'选择你的原始素材。',29,GRAY)
        box(d,(101,353,732,480),PAPER,16,LINE,2)
        thumb=raw.frame(CHECKPOINT).crop(CROP).resize((88,88));im.paste(thumb,(120,373));d=ImageDraw.Draw(im)
        txt(d,(232,376),'cat.mov',32,DARK,True)
        txt(d,(232,428),'8.3 秒 · MOV',22,GRAY)
        if t>=2.80:
            box(d,(101,542,732,617),'#E5EEFF',15)
            check(d,143,580);txt(d,(175,580),'已导入，准备分析',27,TEAL,True,'lm')
        else:
            btn(d,(101,542,732,617),'导入视频')
        p=point((640,711),(418,580),(t-1.78)/.7)
        cursor(d,p,t-2.53)
    elif stage==1:
        txt(d,(100,199),'自动找到主体',58,DARK,True)
        txt(d,(102,276),'检测画面，推荐可跟随的对象。',28,GRAY)
        if t<4.43:
            btn(d,(101,354,732,426),'开始分析')
            p=point((660,539),(417,390),(t-3.46)/.36)
            cursor(d,p,t-3.85)
            if t>=3.85:
                k=ease((t-3.85)/.58)
                txt(d,(104,486),'正在分析视频…',26,GRAY)
                progress(d,104,535,626,k)
                # Short scan effect over the imported video.
                y=PHOTO[1]+58+(PHOTO[3]-PHOTO[1]-100)*k
                d.line((PHOTO[0]+14,y,PHOTO[2]-14,y),fill=TRACK_COLOR,width=4)
        else:
            box(d,(101,357,732,478),'#E5EEFF',18,'#BDD2FB')
            d.ellipse((127,386,177,436),fill=TEAL);check(d,152,411,WHITE)
            txt(d,(197,384),'发现 1 个可选主体',29,TEAL,True)
            txt(d,(197,432),'T001 · 猫',22,DARK)
            track_overlay(d)
            txt(d,(102,535),'点击候选框即可添加文字',25,GRAY)
            cursor(d,point((417,390),(TRACK[2]-18,TRACK[1]+35),(t-4.62)/.55),t-5.12)
    elif stage==2:
        txt(d,(100,199),'加上你的文字',58,DARK,True)
        box(d,(101,289,732,354),'#E5EEFF',14)
        check(d,136,321);txt(d,(169,321),'T001 · 猫',26,TEAL,True,'lm')
        txt(d,(101,397),'文字内容',22,GRAY,True)
        box(d,(101,432,732,510),PAPER,13,TEAL,2)
        chars=max(0,min(4,math.ceil((t-5.95)/.22)))
        val='一起玩耍'[:chars]
        txt(d,(124,471),val,32,DARK,True,'lm')
        if t<6.85:
            caret=124+d.textlength(val,font=font(32,True))+5
            if int(t*5)%2==0:d.line((caret,451,caret,491),fill=TEAL,width=3)
            cursor(d,point((643,373),(315,470),(t-5.38)/.45),t-5.89)
            track_overlay(d)
        else:
            txt(d,(101,572),'拖动圆环，调整文字方向',25,GRAY,True)
            txt(d,(102,626),'360°  自由定位',43,TEAL,True)
            # Show the interaction clearly at a fixed genuine detection checkpoint.
            # This preview is illustrated; the final video below is the actual export.
            a=mix(-math.pi/2,0,(t-6.98)/.8)
            rx=218; ry=177
            dashed_circle(d,CX,CY,160)
            hx=CX+160*math.cos(a);hy=CY+160*math.sin(a)
            d.ellipse((hx-13,hy-13,hx+13,hy+13),fill=YELLOW,outline=BLACK,width=3)
            track_overlay(d)
            lx=min(PHOTO[2]-173,max(PHOTO[0]+24,CX+rx*math.cos(a)))
            ly=max(PHOTO[1]+70,min(PHOTO[3]-65,CY+ry*math.sin(a)))
            label(d,lx,ly)
            cursor(d,(hx,hy),t-7.03)
    else:
        txt(d,(100,199),'导出成片',58,DARK,True)
        txt(d,(102,276),'将跟随文字直接合成到视频。',28,GRAY)
        if t<9.05:
            btn(d,(101,355,732,436),'导出 MP4',YELLOW,BLACK)
            cursor(d,point((645,520),(417,396),(t-8.36)/.48),t-8.91)
        elif t<9.65:
            txt(d,(102,373),'正在导出…',32,DARK,True)
            progress(d,102,444,628,ease((t-9.05)/.6))
        else:
            box(d,(101,354,732,530),'#E5EEFF',20)
            d.ellipse((128,388,189,449),fill=TEAL);check(d,159,418,WHITE,20)
            txt(d,(211,379),'导出成功',38,TEAL,True)
            txt(d,(211,445),'cat_with_text.mp4',24,DARK)
            txt(d,(103,585),'接下来，看看真实成片。',27,GRAY)
    # Independent stage footer, clear of the content and the photo.
    txt(d,(100,804),'本机处理 · 保留选择权',19,GRAY)


def result(im,t,rendered,hook=False):
    d=ImageDraw.Draw(im)
    ft=3.55+t if hook else t-START_FINAL
    box(d,(748,38,1552,842),'#5381EC',42)
    photo(im,rendered.frame(ft),RESULT_PHOTO,34)
    d=ImageDraw.Draw(im)
    box(d,(62,55,295,112),'#315CC5',25)
    d.ellipse((83,75,99,91),fill=MINT)
    txt(d,(113,83),'真实导出效果',24,WHITE,True,'lm')
    if hook:
        txt(d,(65,229),'让文字',87,DARK,True)
        txt(d,(65,349),'跟着主体走。',76,'#5381EC',True)
        txt(d,(67,501),'自动识别  ·  自由定位  ·  一键导出',27,'#345887',True)
        box(d,(65,654,589,737),YELLOW,20)
        txt(d,(327,696),'19 秒，看它如何完成',31,BLACK,True,'mm')
    else:
        txt(d,(65,227),'你的创意，',73,DARK,True)
        txt(d,(65,335),'跟着画面走。',73,'#5381EC',True)
        txt(d,(67,480),'猫移动，文字也随之移动。',30,'#345887')
        txt(d,(67,540),'实际 v17 导出 · 局部放大',23,'#345887')
        if t>=14.0:
            box(d,(65,649,649,731),YELLOW,20)
            txt(d,(91,690),'试试你的视频',30,BLACK,True,'lm')
            txt(d,(602,690),'→',30,BLACK,True,'mm')
            txt(d,(68,765),'video.ariana0926.com',26,DARK,True)
    txt(d,(760,859),'Riverarvi / Wikimedia Commons · CC BY-SA 4.0',17,'#4C6589',False,'lm')
    # A small bottom timing line emphasizes a continuous video, not slides.
    f=min(1.,max(0., t/TOTAL))
    d.rectangle((0,894,W,899),fill='#D0E2FA');d.rectangle((0,894,max(1,int(W*f)),899),fill='#5381EC')


def frame(t,raw,rendered):
    if t<1.65 or t>=START_FINAL:
        im=RESULT_BG.copy();result(im,t,rendered,t<1.65);return im
    im=LIGHT_BG.copy();d=ImageDraw.Draw(im)
    stage=0 if t<3.45 else 1 if t<5.35 else 2 if t<8.35 else 3
    header(d,stage);panel(im,t,stage,raw,rendered)
    return im


def main():
    raw,rendered=Decoder(SOURCE),Decoder(EXPORT)
    try:
        if '--contact-sheet' in sys.argv:
            times=[.35,2.30,3.92,4.7,5.5,6.64,7.13,7.8,8.85,9.85,12.0,16.7]
            sheet=Image.new('RGB',(1600,900*3//2),'#999')
            for i,t in enumerate(times):
                tile=frame(t,raw,rendered).resize((400,225),Image.Resampling.LANCZOS)
                ImageDraw.Draw(tile).rectangle((0,0,62,23),fill=BLACK)
                txt(ImageDraw.Draw(tile),(4,4),f'{t:.2f}s',14,WHITE,True)
                sheet.paste(tile,((i%4)*400,(i//4)*235))
            sheet=sheet.crop((0,0,1600,3*235));sheet.save('/tmp/cat-showcase-theme-a-contact.jpg',quality=92)
            print('Mapped detection box:',TRACK)
            return
        OUT.parent.mkdir(parents=True,exist_ok=True)
        temp=OUT.with_name('cat_showcase.new.webm')
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'VP80'),FPS,DELIVERY)
        if not writer.isOpened():raise RuntimeError('VP8 encoder unavailable')
        total=round(TOTAL*FPS)
        try:
            for i in range(total):
                t=i/FPS;im=frame(t,raw,rendered)
                if i==round(.85*FPS): im.resize(DELIVERY,Image.Resampling.LANCZOS).save(POSTER,quality=90,optimize=True)
                im=im.resize(DELIVERY,Image.Resampling.LANCZOS)
                writer.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
                if i%FPS==0: print(f'{t:.0f}/{TOTAL:.1f}s',flush=True)
        finally:writer.release()
        capture=cv2.VideoCapture(str(temp)); n=round(capture.get(cv2.CAP_PROP_FRAME_COUNT)); capture.release()
        if n!=total:raise RuntimeError(f'Expected {total} frames, got {n}')
        temp.replace(OUT)
        print(f'{OUT}: {n/FPS:.3f}s, {n} frames, {OUT.stat().st_size:,} bytes')
    finally: raw.close();rendered.close()


if __name__=='__main__':main()
