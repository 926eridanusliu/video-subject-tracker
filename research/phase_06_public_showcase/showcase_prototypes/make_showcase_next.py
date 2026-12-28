"""26.5s candidate: same real text renderer as the local editor, actual v17/v41 outputs.

Workflow animation is an explicitly labeled reconstruction, not timing evidence.
Both end clips are real exports; tracks come from unmodified saved inference logs.
"""
from __future__ import annotations
import sys, math
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw
from make_showcase_theme_a import (ROOT, W,H,FPS,DELIVERY, DARK,NAVY,YELLOW,WHITE,BLACK,GRAY,PAPER,LINE,
    Decoder, font, txt, box, ease, mix, point, check, cursor, progress, LIGHT_BG, RESULT_BG)
sys.path.insert(0,str(ROOT))
from render import read_timeline,track_box_at,make_panel,panel_position,output_dimensions

REVIEW=ROOT/'website/review/showcase_next'
ASSETS=REVIEW/'assets'
OUT=ASSETS/'showcase.webm'
POSTER=ASSETS/'showcase_poster.jpg'
TOTAL=26.5
BLUE='#5381EC'
CAT=ROOT/'data/uploads/b330b8122670.mov'
BASKET=ROOT/'data/uploads/ba5ce7ba1101.mp4'
CAT_TL=ROOT/'data/runs/b330b8122670/inference/timeline.csv'
BASKET_TL=ROOT/'data/runs/ba5ce7ba1101/inference/timeline.csv'
CAT_STYLE={'font_size':56,'text_color':'#163A87','background_color':'#F0E722','background_opacity':90}
BASKET_STYLE={'font_size':58,'text_color':'#F0E722','background_color':'#163A87','background_opacity':0}
CAT_R=read_timeline(CAT_TL); BASKET_R=read_timeline(BASKET_TL)
C_VIEW=(308,165,683,831) # full portrait; never crop away subject
B_VIEW=(95,245,953,728)
CAT_OUT=(608,1080); BASKET_OUT=(1080,608)

def fit(im, frame, rect, radius=18):
    x1,y1,x2,y2=rect; w,h=x2-x1,y2-y1
    frame=frame.resize((w,h),Image.Resampling.LANCZOS)
    mask=Image.new('L',(w,h)); ImageDraw.Draw(mask).rounded_rectangle((0,0,w-1,h-1),radius,fill=255)
    im.paste(frame,(x1,y1),mask)
def header(d,stage,version):
    d.ellipse((60,42,102,84),outline=BLUE,width=5);d.ellipse((71,53,91,73),fill=YELLOW)
    txt(d,(120,63),'视频主体跟随',31,DARK,True,'lm')
    txt(d,(60,111),f'操作示意 · 已加速 · {version}',19,GRAY,False,'lm')
    labels=['导入','分析','编辑','导出'];x=828
    for i,l in enumerate(labels):
        xx=x+i*173;box(d,(xx,38,xx+160,89),NAVY if i==stage else WHITE,25,None if i==stage else LINE,2)
        txt(d,(xx+80,63),l,23,WHITE if i==stage else GRAY,True,'mm')
    d.line((60,131,1540,131),fill=LINE,width=2)
def button(d,rect,label,fill=NAVY,fg=WHITE):
    box(d,rect,fill,13);txt(d,((rect[0]+rect[2])/2,(rect[1]+rect[3])/2),label,29,fg,True,'mm')
def pill(d,xy,text,fill='#E3EEFF',fg=DARK):
    x,y=xy;w=round(d.textlength(text,font=font(21,True)))+30
    box(d,(x,y,x+w,y+38),fill,18);txt(d,(x+15,y+19),text,21,fg,True,'lm')
def ruler(d,x,y,w,val,lo,hi,col=BLUE):
    d.rounded_rectangle((x,y-5,x+w,y+5),5,fill='#D6E3F7')
    px=x+w*(val-lo)/(hi-lo)
    if px>x:d.rounded_rectangle((x,y-5,px,y+5),5,fill=col)
    d.ellipse((px-9,y-9,px+9,y+9),fill=WHITE,outline=col,width=4)
    return px,y
def active(d,rect,visible):
    if visible:box(d,rect,'#E9F1FF',12,BLUE,2)
def dashed(d,cx,cy,r):
    for i in range(0,360,12):d.arc((cx-r,cy-r,cx+r,cy+r),i,i+7,fill=YELLOW,width=3)
@lru_cache(maxsize=256)
def text_panel(label,ow,oh,size,fg,bg,opacity):
    return Image.fromarray(make_panel(label,ow,oh,dict(font_size=size,text_color=fg,background_color=bg,background_opacity=opacity)))
def draw_track(im,rect,kind,t,label,style,angle,show_orbit=False,selected=True):
    x,y,ex,ey=rect; vw,vh=ex-x,ey-y; rows=CAT_R if kind=='cat' else BASKET_R
    ow,oh=CAT_OUT if kind=='cat' else BASKET_OUT
    aw,ah=(540,960) if kind=='cat' else (960,540)
    fps=30 if kind=='cat' else 29.97002997
    b=track_box_at(rows,round(t*fps),'T001')
    if not b:return None
    d=ImageDraw.Draw(im); px=[x+b[0]*vw/aw,y+b[1]*vh/ah,x+b[2]*vw/aw,y+b[3]*vh/ah]
    d.rectangle(px,outline=BLACK,width=6);d.rectangle(px,outline=YELLOW if selected else BLUE,width=3)
    if px[1]-33>y:
        box(d,(px[0],px[1]-30,px[0]+89,px[1]-3),BLACK,6)
        txt(d,(px[0]+8,px[1]-16),'T001',18,YELLOW if selected else WHITE,True,'lm')
    if not label:return px
    panel=text_panel(label,ow,oh,style['font_size'],style['text_color'],style['background_color'],style['background_opacity'])
    pw,ph=panel.size; sx=vw/ow;sy=vh/oh;scale=ow/aw
    left,top=panel_position(b,scale,(ow,oh),(pw,ph),angle)
    lp=(round(x+left*sx),round(y+top*sy))
    # Clip guide to the actual preview rectangle so guides never overlap controls.
    cx=(px[0]+px[2])/2;cy=(px[1]+px[3])/2
    rad=(max((b[2]-b[0])*scale,(b[3]-b[1])*scale)/2+math.hypot(pw,ph)/2+max(8,min(ow,oh)*.015))*sx
    hx=cx+math.cos(math.radians(angle))*rad; hy=cy+math.sin(math.radians(angle))*rad
    if show_orbit:
        overlay=Image.new('RGBA',(vw,vh));od=ImageDraw.Draw(overlay);dashed(od,cx-x,cy-y,rad)
        od.ellipse((hx-x-8,hy-y-8,hx-x+8,hy-y+8),fill=YELLOW,outline=DARK,width=2)
        im.paste(overlay,(x,y),overlay)
    pic=panel.resize((max(1,round(pw*sx)),max(1,round(ph*sy))),Image.Resampling.LANCZOS)
    im.paste(pic,lp,pic)
    return px,(hx,hy)
def chrome(im,t,stage,kind,raw,preview,recorded=False):
    d=ImageDraw.Draw(im);header(d,stage,'v17' if kind=='cat' else '实验 v41')
    box(d,(60,150,975,853),WHITE,22,LINE); box(d,(991,150,1540,853),WHITE,22,LINE)
    rect=C_VIEW if kind=='cat' else B_VIEW
    fit(im,raw.frame(preview),rect,16)
    d=ImageDraw.Draw(im);pill(d,(82,167),'cat.mov' if kind=='cat' else 'basketball_sample.mp4')
    if kind=='basket':pill(d,(82,213),'运动场景', '#E5F0FF')
    txt(d,(82,836),'▶  '+f'00:{preview:04.1f}',18,GRAY,True,'lm')
    d.line((735,836,948,836),fill=LINE,width=7)
    d.line((735,836,735+213*min(1,preview/(8.33 if kind=='cat' else 11.1)),836),fill=BLUE,width=7)
    return rect
def style_controls(d,style,angle,label,highlight='',basket=False):
    x=1016; right=1515
    txt(d,(x,181),'编辑跟随文字',35,DARK,True)
    pill(d,(x,238),'✓  T001 已选中', '#E3EEFF')
    txt(d,(x,302),'文字',21,GRAY,True)
    active(d,(x-7,328,right+7,396),highlight=='text')
    box(d,(x,333,right,390),WHITE,10,BLUE if highlight=='text' else LINE,2)
    txt(d,(x+13,361),label if label else '输入文字…',28,DARK if label else GRAY,True,'lm')
    active(d,(x-7,409,right+7,481),highlight=='size')
    txt(d,(x,419),'字号',21,DARK,True);txt(d,(right,419),f"{style['font_size']} px",21,DARK,True,'ra')
    psize=ruler(d,x+10,459,right-x-20,style['font_size'],16,96)
    active(d,(x-7,490,x+239,563),highlight=='fg');active(d,(x+253,490,right+7,563),highlight=='bg')
    txt(d,(x,500),'文字颜色',21,DARK,True);txt(d,(x+260,500),'背景颜色',21,DARK,True)
    for xx,col in [(x,style['text_color']),(x+260,style['background_color'])]:
        box(d,(xx,530,xx+222,558),WHITE,6,LINE)
        box(d,(xx+4,534,xx+32,554),col,4,'#91A5C6',1);txt(d,(xx+42,544),col.upper(),18,GRAY,True,'lm')
    active(d,(x-7,576,right+7,672),highlight=='opacity')
    txt(d,(x,585),'背景不透明度',21,DARK,True);txt(d,(right,585),f"{style['background_opacity']}%",21,DARK,True,'ra')
    pop=ruler(d,x+10,623,right-x-20,style['background_opacity'],0,100)
    box(d,(x,642,x+23,665),NAVY if style['background_opacity']==0 else WHITE,5,BLUE,2)
    if style['background_opacity']==0:check(d,x+12,653,WHITE,9)
    txt(d,(x+35,654),'透明背景（仅显示文字）',20,GRAY,False,'lm')
    active(d,(x-7,686,right+7,756),highlight=='angle')
    txt(d,(x,694),'环绕方向',21,DARK,True);txt(d,(right,694),f'{round(angle)%360}°',21,DARK,True,'ra')
    ruler(d,x+10,738,right-x-20,angle%360,0,359)
    button(d,(x,779,right,831),'导出 MP4',YELLOW,BLACK)
    return psize,pop
def edit_cat(im,t,raw,exp):
    stage=0 if t<3.6 else 1 if t<5.7 else 2 if t<14.4 else 3
    preview=3.0 if t>=5.3 else min(3,(t-2)*.9+.3)
    rect=chrome(im,t,stage,'cat',raw,preview)
    d=ImageDraw.Draw(im)
    if stage==0:
        txt(d,(1016,193),'导入视频',46,DARK,True)
        txt(d,(1016,263),'从本机选择素材',25,GRAY)
        box(d,(1016,339,1515,463),PAPER,14,LINE);txt(d,(1040,375),'cat.mov',30,DARK,True);txt(d,(1040,424),'MOV · 8.3 秒',22,GRAY)
        button(d,(1016,538,1515,610),'选择视频' if t<2.85 else '开始分析')
        p=point((880,700),(1275,574),(t-2.08)/.52)
        cursor(d,p,t-2.62 if t<2.94 else t-3.45)
    elif stage==1:
        txt(d,(1016,193),'自动推荐主体',43,DARK,True)
        k=ease((t-3.65)/1.30)
        txt(d,(1016,286),'正在分析…' if k<.99 else '已找到可选主体',27,GRAY,True)
        progress(d,1016,345,499,k)
        if t<4.98:
            y=rect[1]+40+(rect[3]-rect[1]-80)*k
            d.line((rect[0]+9,y,rect[2]-9,y),fill=YELLOW,width=3)
        else:
            draw_track(im,rect,'cat',preview,'',CAT_STYLE,270,selected=False);d=ImageDraw.Draw(im)
            pill(d,(1016,400),'T001 · 猫', '#E2EDFF')
            txt(d,(1016,472),'点击框选中主体',25,GRAY)
            b=track_box_at(CAT_R,90,'T001');target=(rect[0]+b[2]*(rect[2]-rect[0])/540-5,rect[1]+b[1]*(rect[3]-rect[1])/960+10)
            cursor(d,point((1275,575),target,(t-5.03)/.55),t-5.55)
    elif stage==2:
        text='一起玩耍'[:max(0,min(4,math.floor((t-6.13)/.23)+1))]
        angle=(270+90*ease((t-7.7)/1.1))%360
        size=int(round(mix(32,56,(t-9.22)/.65)/2)*2)
        fg='#B63120' if t<10.62 else '#163A87'
        bg='#FFFFFF' if t<11.28 else '#F0E722'
        opacity=round(mix(92,0,(t-12.05)/.6)) if t<13.05 else round(mix(0,90,(t-13.05)/.55))
        style=dict(font_size=size,text_color=fg,background_color=bg,background_opacity=opacity)
        which='text' if t<7.2 else 'angle' if t<9 else 'size' if t<10.05 else 'fg' if t<10.9 else 'bg' if t<11.65 else 'opacity'
        ps,po=style_controls(d,style,angle,text,which)
        drawn=draw_track(im,rect,'cat',preview,text,style,angle,7.2<=t<9.05);d=ImageDraw.Draw(im)
        if t<7.2:p=point((670,415),(1190,360),(t-5.7)/.4);dt=t-6.1
        elif t<9.03 and drawn and isinstance(drawn[1],tuple):
            # use actual orbit handle; pointer moves to starting position first
            target=drawn[1];p=point((1190,360),target,(t-7.2)/.48);dt=t-7.7
        elif t<10.05:p=point((685,464),ps,(t-9.04)/.18);dt=t-9.25
        elif t<10.9:
            p=point(ps,(1140,545),(t-10.05)/.30);dt=t-10.36
            if 10.36<=t<=10.64:
                box(d,(1020,562,1253,618),WHITE,8,BLUE,2)
                for j,col in enumerate(['#B63120','#163A87','#5381EC','#FFFFFF']):
                    box(d,(1032+j*53,575,1072+j*53,605),col,5,LINE)
                p=point((1140,545),(1104,590),(t-10.36)/.23);dt=t-10.61
        elif t<11.65:
            p=point((1104,590),(1400,545),(t-10.9)/.23);dt=t-11.14
            if 11.14<=t<=11.33:
                box(d,(1278,562,1512,618),WHITE,8,BLUE,2)
                for j,col in enumerate(['#FFFFFF','#F0E722','#163A87','#C9E2E9']):
                    box(d,(1290+j*53,575,1330+j*53,605),col,5,LINE)
                p=point((1400,545),(1363,590),(t-11.14)/.13);dt=t-11.28
        elif t<13.65:p=point((1400,545),po,(t-11.65)/.4);dt=t-12.05 if t<13.05 else t-13.05
        else:p=point(po,(1265,807),(t-13.65)/.65);dt=t-14.3
        cursor(d,p,dt)
    else:
        style_controls(d,CAT_STYLE,0,'一起玩耍')
        draw_track(im,rect,'cat',preview,'一起玩耍',CAT_STYLE,0)
        # modal smoothly appears over the editor, preserving visual continuity.
        d=ImageDraw.Draw(im)
        box(d,(1016,779,1515,831),NAVY,13);txt(d,(1265,805),'正在导出…' if t<15.05 else '✓ 导出成功',26,WHITE,True,'mm')
        if t<15.05:progress(d,1036,817,459,ease((t-14.4)/.65))
        else:pill(d,(1016,229),'✓  MP4 已保存','#E6F0FF')
def final_cat(im,t,exp):
    d=ImageDraw.Draw(im);box(d,(818,45,1283,855),BLUE,35)
    fit(im,exp.frame(1.1+(t-15.6)),(830,56,1272,842),27)
    d=ImageDraw.Draw(im)
    pill(d,(72,69),'真实导出 · v17',NAVY,WHITE)
    txt(d,(72,246),'小小的瞬间，',70,DARK,True)
    txt(d,(72,351),'也能动起来。',72,BLUE,True)
    txt(d,(75,507),'56 px  ·  深蓝文字',28,DARK,True)
    txt(d,(75,563),'柠檬黄背景 · 90% 不透明度',27,GRAY)
    txt(d,(75,789),'Riverarvi / Wikimedia Commons · CC BY-SA 4.0',19,GRAY)
def edit_basket(im,t,raw):
    preview=2.0
    rect=chrome(im,t,2,'basket',raw,preview)
    d=ImageDraw.Draw(im)
    text='KEEP MOVING'[:min(11,max(0,round((t-19.65)*18)))]
    style={**BASKET_STYLE,'background_opacity':round(mix(80,0,(t-20.45)/.45))}
    style_controls(d,style,180,text,'opacity' if t>=20.3 else 'text',True)
    draw_track(im,rect,'basket',preview,text,style,180,False);d=ImageDraw.Draw(im)
    if t<20.35:p=point((768,430),(1150,362),(t-19.15)/.48);dt=t-19.63
    elif t<21.1:p=point((1150,362),(1028,653),(t-20.35)/.40);dt=t-20.75
    else:p=point((1028,653),(1265,805),(t-21.1)/.3);dt=t-21.4
    cursor(d,p,dt)
    if t>=21.43:button(d,(1016,779,1515,831),'✓ 导出成功',NAVY,WHITE)
def final_basket(im,t,exp):
    # full-width landscape, no crop; clean final result with transparent label.
    d=ImageDraw.Draw(im)
    txt(d,(65,55),'动得更快，也跟得上。',48,DARK,True)
    pill(d,(1190,50),'真实导出 · 实验 v41',NAVY,WHITE)
    box(d,(160,126,1440,853),BLUE,25)
    fit(im,exp.frame(1.0+(t-21.65)),(170,136,1430,843),20)
    d=ImageDraw.Draw(im)
    txt(d,(72,875),'透明背景 · 实际 T001 轨迹',20,GRAY,True,'lm')
    if t>24.85:
        pill(d,(1075,787),'试试你的视频  →',YELLOW,BLACK)
def hook(im,t,cat,basket):
    d=ImageDraw.Draw(im);txt(d,(60,42),'让文字跟着主体走。',56,DARK,True)
    txt(d,(62,122),'两种场景，一种自由的创意方式。',26,GRAY)
    box(d,(85,184,454,825),BLUE,25)
    fit(im,cat.frame(2.3+t),(96,196,443,813),18)
    box(d,(498,184,1539,825),BLUE,25)
    fit(im,basket.frame(2.5+t),(510,210,1527,782),18)
    d=ImageDraw.Draw(im);pill(d,(110,211),'猫 · v17',NAVY,WHITE);pill(d,(526,225),'篮球 · 实验 v41',NAVY,WHITE)
    txt(d,(60,870),'真实导出效果',22,DARK,True,'lm')
    txt(d,(1538,870),'Riverarvi / Wikimedia Commons · CC BY-SA 4.0',17,GRAY,False,'rm')
def scene(t,raw,cat,braw,basket):
    im=LIGHT_BG.copy()
    if t<2:hook(im,t,cat,basket)
    elif t<15.6:edit_cat(im,t,raw,cat)
    elif t<19.15:final_cat(im,t,cat)
    elif t<21.65:edit_basket(im,t,braw)
    else:final_basket(im,t,basket)
    d=ImageDraw.Draw(im);d.rectangle((0,894,W,899),fill='#D4E3F7');d.rectangle((0,894,W*min(1,t/TOTAL),899),fill=BLUE)
    return im
def main():
    raw=Decoder(CAT);cat=Decoder(ASSETS/'cat_export.mp4');braw=Decoder(BASKET);basket=Decoder(ASSETS/'basketball_export.mp4')
    ds=[raw,cat,braw,basket]
    try:
        if '--contact-sheet' in sys.argv:
            ts=[.8,2.8,4.4,5.55,6.8,8.7,9.9,10.7,11.5,12.9,14.25,15.2,17.5,20,21.25,24.1]
            sheet=Image.new('RGB',(1600,4*250),'#eaf2fc')
            for i,t in enumerate(ts):
                tile=scene(t,*ds).resize((400,225),Image.Resampling.LANCZOS)
                x,y=i%4*400,i//4*250;sheet.paste(tile,(x,y));txt(ImageDraw.Draw(sheet),(x+6,y+236),str(t)+'s',17,DARK,True,'lm')
            sheet.save('/tmp/showcase-next-contact.jpg',quality=92);return
        writer=cv2.VideoWriter(str(OUT),cv2.VideoWriter_fourcc(*'VP80'),FPS,DELIVERY)
        if not writer.isOpened():raise RuntimeError('VP8 encoder unavailable')
        transition_ts=[2,3.6,5.7,14.4,15.6,19.15,21.65];prev=None
        try:
            for i in range(round(TOTAL*FPS)):
                t=i/FPS;im=scene(t,*ds)
                # Brief eased dissolves only at major shot changes; editing uses a continuous layout.
                t0=next((v for v in transition_ts if v<=t<v+.24),None)
                if t0 is not None and prev is not None:
                    im=Image.blend(prev,im,ease((t-t0)/.24))
                else:prev=im.copy()
                image=im.resize(DELIVERY,Image.Resampling.LANCZOS)
                if i==24:image.save(POSTER,quality=90,optimize=True)
                writer.write(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
                if i%FPS==0:print(f'{t:.0f}/{TOTAL}',flush=True)
        finally:writer.release()
        cap=cv2.VideoCapture(str(OUT));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
        assert n==round(TOTAL*FPS),(n,TOTAL*FPS)
        print(OUT,n/FPS,OUT.stat().st_size,flush=True)
    finally:
        for v in ds:v.close()
if __name__=='__main__':main()
