(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const slug = document.body.dataset.demo, data = window.VIDEO_DEMOS[slug];
  const video = $('clip'), canvas = $('overlay'), ctx = canvas.getContext('2d');
  const surface = $('surface'), stage = surface.parentElement, select = $('track-select');
  const text = $('label-text'), font = $('font-size'), fg = $('fg'), bg = $('bg'), opacity = $('opacity');
  const transparent = $('transparent'), angle = $('angle'), guides = $('guides'), seek = $('seek');
  const play = $('play'), reset = $('reset'), orbit = $('orbit'), fields = $('edit-fields');
  const duration = data.frames / data.fps;
  let w = 1, h = 1, dpr = 1, shown = {}, handle = null, dragging = false, raf = 0, opacityBefore = 92;
  $('case-desc').textContent = data.desc;
  $('credit').append('素材：');
  function link(parent, caption, url) {
    const a = document.createElement('a'); a.href = url; a.textContent = caption; a.target = '_blank'; a.rel = 'noopener noreferrer'; parent.append(a);
  }
  if (data.source) link($('credit'), data.credit, data.source); else $('credit').append(data.credit);
  if (data.license) { $('credit').append(' · '); link($('credit'), data.license, data.licenseUrl); }
  if (data.license === 'CC BY-SA 4.0') $('credit').append(' · 已去除音轨并制作交互式文字叠加预览；改编素材沿用同一许可。');
  else $('credit').append(' · 仅作剪辑效果展示。');
  for (const [id, item] of Object.entries(window.VIDEO_DEMOS)) {
    if (id === slug) continue;
    const a = document.createElement('a'); a.href = id + '.html'; a.textContent = item.title + ' ↗'; $('other-items').append(a);
  }
  const none = new Option('不添加文字', ''); select.add(none);
  for (const id of data.trackIds) select.add(new Option('主体 ' + id, id));
  select.disabled = !data.trackIds.length;
  const fmt = seconds => { const t = Math.max(0, seconds); return Math.floor(t / 60) + ':' + (t % 60).toFixed(1).padStart(4, '0'); };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function correctionContext() {
    const frame=clamp(Math.floor((video.currentTime||0)*data.fps+1e-4),0,data.frames-1);
    return {rows:data.rows,frame,fps:data.fps,count:data.frames,width:data.analysisWidth,
      height:data.analysisHeight,track:select.value,ready:video.readyState>=2&&!video.seeking};
  }
  const correction=new KeyframeCorrections.Editor({
    root:$('keyframe-controls'),canvas,context:correctionContext,
    pause:()=>video.pause(),seek:frame=>{video.pause();video.currentTime=frame/data.fps+1e-7;},
    lock:locked=>{
      play.disabled=locked;seek.disabled=locked;select.disabled=locked||!data.trackIds.length;
      guides.disabled=locked;reset.disabled=locked||!data.trackIds.length;
    },
    redraw:()=>draw()
  });
  function screenBox(box) {
    return box.map((v, i) => v * (i % 2 ? h / data.analysisHeight : w / data.analysisWidth));
  }
  function resize() {
    const rect = stage.getBoundingClientRect();
    const scale = Math.min(rect.width / data.width, rect.height / data.height);
    w = Math.max(1, data.width * scale); h = Math.max(1, data.height * scale);
    surface.style.width = w + 'px'; surface.style.height = h + 'px';
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    draw();
  }
  function roundedFill(x,y,width,height,radius) {
    ctx.beginPath(); ctx.roundRect(x,y,width,height,radius); ctx.fill();
  }
  function minSide(){return Math.min(w,h);}
  function labelGeometry(box, value) {
    // Match exported font sizing and orbit geometry in video-relative coordinates.
    const s = w / data.outputWidth, margin = 8*s;
    let size = Number(font.value), tw, th, pw, ph, paddingX, paddingY;
    const family = 'system-ui, "PingFang SC", "Microsoft YaHei", sans-serif';
    do {
      ctx.font = '500 ' + size*s + 'px ' + family;
      const m = ctx.measureText(value);
      tw = m.width; th = Math.max(m.actualBoundingBoxAscent + m.actualBoundingBoxDescent || size*s, size*s*.75);
      paddingX = Math.max(8, Math.round(size*.46))*s; paddingY = Math.max(5, Math.round(size*.31))*s;
      pw = tw+2*paddingX; ph = th+2*paddingY;
      if (pw <= w-margin*2 && ph <= h-margin*2 || size<=16) break;
      size = Math.max(16,size-2);
    } while (true);
    if (pw>w-margin*2) pw=w-margin*2;
    if (ph>h-margin*2) ph=h-margin*2;
    const [x1,y1,x2,y2] = box, cx = (x1+x2)/2, cy = (y1+y2)/2;
    const r = Math.max(x2-x1,y2-y1)/2 + Math.hypot(pw,ph)/2 + Math.max(8*s,Math.min(w,h)*.015);
    const rad = +angle.value*Math.PI/180;
    const left = clamp(cx+Math.cos(rad)*r-pw/2,margin,Math.max(margin,w-pw-margin));
    const top = clamp(cy+Math.sin(rad)*r-ph/2,margin,Math.max(margin,h-ph-margin));
    const guideRadius = Math.min(Math.max(x2-x1,y2-y1)/2 + Math.max(10, minSide()*0.025), Math.max(20, minSide()*.45));
    return {left,top,pw,ph,cx,cy,r:guideRadius,rad,margin,s,paddingX};
  }
  function draw() {
    ctx.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);
    ctx.clearRect(0,0,w,h);
    const seconds = video.currentTime || 0;
    const c=correctionContext();
    const current = correction.boxes(correction.draft?.frame??c.frame,c);
    shown = Object.fromEntries(Object.entries(current).map(([id, box]) => [id, screenBox(box)]));
    const selected = select.value, box = shown[selected], value = text.value.trim();
    fields.disabled = !selected;
    reset.disabled = !!correction.draft || !data.trackIds.length;
    canvas.classList.toggle('interactive', Object.keys(shown).length>0 && guides.checked);
    handle = null;
    const info = !data.trackIds.length ? '系统未推荐可持续跟随的主体' : selected && !box ? '当前时刻主体暂停显示' : selected ? '已选中 ' + selected + ' · 可实时调整' : '未选择主体 · 点击推荐框或下拉选择';
    if ($('target-status').textContent !== info) $('target-status').textContent=info;
    const msg = !data.trackIds.length ? '此案例没有推荐主体' : selected && !box ? '当前主体不可见' : '';
    if ($('stage-message').textContent !== msg) $('stage-message').textContent=msg;
    if (guides.checked||correction.draft) {
      for (const [id,b] of Object.entries(shown)) {
        const [x1,y1,x2,y2] = b, active = id === selected;
        ctx.save(); ctx.strokeStyle = active ? '#F0E722' : '#74A0FF'; ctx.lineWidth = active ? 2.5 : 1.8;
        ctx.shadowColor='#102447';ctx.shadowBlur=3;ctx.strokeRect(x1,y1,x2-x1,y2-y1); ctx.restore();
        ctx.font='700 11px system-ui,sans-serif'; const width=ctx.measureText(id).width+10, top=Math.max(0,y1-20);
        ctx.fillStyle=active?'#163A87':'#315CC5';ctx.fillRect(x1,top,width,19);ctx.fillStyle=active?'#F0E722':'#fff';ctx.textBaseline='middle';ctx.textAlign='left';ctx.fillText(id,x1+5,top+9.5);
      }
    }
    if (box) {
      const g = labelGeometry(box,value || '文字');
      if (guides.checked&&!correction.draft) {
        ctx.save();ctx.strokeStyle='rgba(255,255,255,.9)';ctx.lineWidth=1.5;ctx.setLineDash([5,5]);
        ctx.beginPath();ctx.arc(g.cx,g.cy,g.r,0,Math.PI*2);ctx.stroke();ctx.restore();
        // Near the crop boundary, keep the drag point inside the image.
        const px=clamp(g.cx+Math.cos(g.rad)*g.r,8,w-8), py=clamp(g.cy+Math.sin(g.rad)*g.r,8,h-8);
        handle={x:px,y:py,cx:g.cx,cy:g.cy};
      }
      if (value) {
        const alpha=transparent.checked?0:+opacity.value/100;
        if (alpha>0) {ctx.save();ctx.globalAlpha=alpha;ctx.fillStyle=bg.value;roundedFill(g.left,g.top,g.pw,g.ph,Math.min(12*g.s,g.ph/3));ctx.restore();}
        ctx.fillStyle=fg.value;ctx.textAlign='center';ctx.textBaseline='middle';
        // labelGeometry sets the font.
        ctx.fillText(value,g.left+g.pw/2,g.top+g.ph/2,Math.max(1,g.pw-2*g.paddingX));
      }
    }
    if(handle){ctx.fillStyle='#F0E722';ctx.strokeStyle='#163A87';ctx.lineWidth=2;ctx.beginPath();ctx.arc(handle.x,handle.y,6.5,0,Math.PI*2);ctx.fill();ctx.stroke();}
    correction.paint(ctx,w,h,c);correction.sync();
    const actualDuration=Number.isFinite(video.duration)?video.duration:duration;
    seek.value=clamp(seconds/actualDuration,0,1);
    $('time').textContent=fmt(seconds)+' / '+fmt(actualDuration);
  }
  function refreshStyle() {
    const a=+angle.value*Math.PI/180;
    $('orbit-dot').style.transform='translate(-50%,-50%) translate('+Math.cos(a)*34+'px,'+Math.sin(a)*34+'px)';
    $('angle-output').textContent=angle.value+'°';
    $('font-output').textContent=font.value+' px';
    $('opacity-output').textContent=(transparent.checked?'0':opacity.value)+'%';
    opacity.disabled=transparent.checked; bg.disabled=transparent.checked;
    draw();
  }
  function setAngle(dx,dy) {
    if (Math.hypot(dx,dy)<2) return;
    angle.value=((Math.round(Math.atan2(dy,dx)*180/Math.PI)%360)+360)%360;refreshStyle();
  }
  for (const el of [text,font,fg,bg,opacity,angle]) el.addEventListener('input', refreshStyle);
  opacity.addEventListener('input',()=>{opacityBefore=Number(opacity.value);});
  transparent.addEventListener('change',()=>{
    if (transparent.checked) { opacityBefore=Number(opacity.value); opacity.value=0; }
    else {opacity.value=opacityBefore||92;}
    refreshStyle();
  });
  select.addEventListener('change', draw);guides.addEventListener('change',draw);
  reset.addEventListener('click', restore);
  function restore() {
    select.value=data.trackIds[0]||'';text.value=data.label;font.value=48;fg.value='#ffffff';bg.value='#163a87';opacity.value=92;opacityBefore=92;transparent.checked=false;angle.value=270;guides.checked=true;refreshStyle();
  }
  function pos(event,el) {const r=el.getBoundingClientRect();return [event.clientX-r.left,event.clientY-r.top];}
  canvas.addEventListener('pointerdown',e=>{
    if (!guides.checked) return;
    const [x,y]=pos(e,canvas);
    if(handle && Math.hypot(x-handle.x,y-handle.y)<18){
      dragging=true;canvas.setPointerCapture(e.pointerId);return;
    }
    const hit=Object.entries(shown).filter(([,b])=>x>=b[0]&&x<=b[2]&&y>=b[1]&&y<=b[3]).sort(([,a],[,b])=>(a[2]-a[0])*(a[3]-a[1])-(b[2]-b[0])*(b[3]-b[1]))[0];
    if(hit){select.value=hit[0];draw();}
  });
  canvas.addEventListener('pointermove',e=>{if(dragging&&handle){const [x,y]=pos(e,canvas);setAngle(x-handle.cx,y-handle.cy);}});
  for(const event of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(event,()=>{dragging=false;});
  let orbitDragging=false;
  const updateOrbit=e=>{const [x,y]=pos(e,orbit);setAngle(x-orbit.clientWidth/2,y-orbit.clientHeight/2);};
  orbit.addEventListener('pointerdown',e=>{if(fields.disabled)return;orbitDragging=true;orbit.setPointerCapture(e.pointerId);updateOrbit(e);});
  orbit.addEventListener('pointermove',e=>{if(orbitDragging)updateOrbit(e);});
  for(const event of ['pointerup','pointercancel','lostpointercapture'])orbit.addEventListener(event,()=>{orbitDragging=false;});
  function loop(){draw();if(!video.paused&&!video.ended)raf=requestAnimationFrame(loop);}
  play.addEventListener('click',()=>{if(video.paused){if(video.ended)video.currentTime=0;video.play().catch(()=>{$('stage-message').textContent='播放失败，请刷新后重试';});}else video.pause();});
  video.addEventListener('play',()=>{play.textContent='Ⅱ 暂停';play.setAttribute('aria-label','暂停');cancelAnimationFrame(raf);loop();});
  for(const event of ['pause','ended'])video.addEventListener(event,()=>{play.textContent='▶ 播放';play.setAttribute('aria-label','播放');cancelAnimationFrame(raf);draw();});
  for(const event of ['loadedmetadata','loadeddata','seeking','seeked','timeupdate'])video.addEventListener(event,draw);
  video.addEventListener('error',()=>{$('stage-message').textContent='无法加载示例视频，请刷新重试';play.disabled=true;});
  seek.addEventListener('input',()=>{if(Number.isFinite(video.duration))video.currentTime=Number(seek.value)*video.duration;});
  new ResizeObserver(resize).observe(stage);
  correction.configure('public-v17-'+slug);restore(); resize();
})();
