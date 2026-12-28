/* Manual anchors, shared by the browser examples and the local editor.
   Keep this interpolation contract in sync with src/tracking/keyframes.py. */
(function (root) {
  'use strict';
  const MAX = 200;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  function at(anchors, frame) {
    let lo = 0, hi = anchors.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (anchors[m][0] <= frame) lo = m + 1; else hi = m;
    }
    if (!lo || !anchors[lo-1][1]) return null;
    const [f,b] = anchors[lo-1], next = anchors[lo];
    if (!next) return frame === f ? b : null;
    if (!next[1]) return b;
    const t = (frame-f)/(next[0]-f);
    return b.map((v,i)=>v+(next[1][i]-v)*t);
  }
  function anchorsFor(rows,id) {
    const points=new Map();
    for(const row of rows){
      if(row.repair_interpolated?.includes(id))continue;
      points.set(row.frame,row.boxes[id]||null);
      if(row.repair_hidden_after?.includes(id))points.set(row.frame+1,null);
    }
    return [...points].sort((a,b)=>a[0]-b[0]);
  }
  function merged(rows,id,edits) {
    const points = new Map(anchorsFor(rows,id));
    for(const item of edits) points.set(item.frame,item.box);
    return [...points.entries()].sort((a,b)=>a[0]-b[0]);
  }
  function valid(box,w,h) {
    return Array.isArray(box)&&box.length===4&&box.every(Number.isFinite)&&box[0]>=0&&box[1]>=0&&box[2]<=w&&box[3]<=h&&box[2]-box[0]>=1&&box[3]-box[1]>=1;
  }
  class Editor {
    constructor(opts) {
      this.o=opts; this.edits={}; this.cache=new Map();this.draft=null;this.gesture=null;this.listKey='';
      opts.root.classList.add('keyframe-editor');
      opts.root.innerHTML='<div class="kf-toolbar"><button type="button" class="kf-start">修正主体框</button><span class="kf-status" role="status"></span><div class="kf-actions" hidden><button type="button" class="kf-save">保存修正</button><button type="button" class="kf-cancel">取消</button></div></div><p class="kf-guide" hidden>拖动框内移动，拖动四角缩放；也可以在其他位置重新框选主体。</p><div class="kf-list" aria-label="已保存的修正关键帧"></div>';
      const el=sel=>opts.root.querySelector(sel);
      this.startButton=el('.kf-start');this.status=el('.kf-status');this.actions=el('.kf-actions');this.guide=el('.kf-guide');this.list=el('.kf-list');
      this.startButton.onclick=()=>this.start();
      el('.kf-save').onclick=()=>this.save();el('.kf-cancel').onclick=()=>this.cancel();
      for(const event of ['pointerdown','pointermove','pointerup','pointercancel','lostpointercapture','click']){
        opts.canvas.addEventListener(event,e=>{
          if(!this.draft)return;
          e.stopImmediatePropagation();
          if(event==='pointerdown')this.down(e);
          if(event==='pointermove')this.move(e);
          if(event==='pointerup')this.up(e);
          if(event==='pointercancel'||event==='lostpointercapture')this.abortGesture();
          if(event!=='lostpointercapture')e.preventDefault();
        },true);
      }
    }
    configure(key) {
      if(this.draft)this.cancel();
      this.key='video_manual_keyframes_v1:'+key;this.edits={};this.cache.clear();
      const c=this.o.context();
      if(c)try {
        const saved=JSON.parse(localStorage.getItem(this.key)||'{}');
        for(const [id,values] of Object.entries(saved)){
          if(!/^T\d{3,}$/.test(id)||!Array.isArray(values))continue;
          const base=anchorsFor(c.rows,id), seen=new Set();
          this.edits[id]=values.filter(v=>{
            if(!v||!Number.isInteger(v.frame)||v.frame<0||v.frame>=c.count||seen.has(v.frame)||!valid(v.box,c.width,c.height)||!at(base,v.frame))return false;
            seen.add(v.frame);return true;
          }).slice(0,MAX).sort((a,b)=>a.frame-b.frame);
        }
      }catch(_){}
      this.listKey='';this.sync();
    }
    persist() {
      this.cache.clear();this.listKey='';
      try{if(this.key)localStorage.setItem(this.key,JSON.stringify(this.edits));}catch(_){}
      this.o.changed?.();this.sync();this.o.redraw();
    }
    exportFor(id) {return (this.edits[id]||[]).map(x=>({frame:x.frame,box:[...x.box]}));}
    box(id,frame,c) {
      if(this.draft?.id===id&&this.draft.frame===frame)return this.draft.box;
      let cached=this.cache.get(id);
      if(!cached||cached.rows!==c.rows){
        cached={rows:c.rows,anchors:merged(c.rows,id,this.edits[id]||[])};
        this.cache.set(id,cached);
      }
      return at(cached.anchors,frame);
    }
    boxes(frame,c) {
      const result={};
      if(!c)return result;
      // Manual anchors never add new visibility: use the current automatic checkpoint's identities.
      let index=c.rows.length-1;
      while(index>=0&&c.rows[index].frame>frame)index--;
      if(index<0)return result;
      for(const id of Object.keys(c.rows[index].boxes)){
        const box=this.box(id,frame,c);
        if(box)result[id]=box;
      }
      return result;
    }
    sync() {
      const c=this.o.context(), id=c?.track, values=id?(this.edits[id]||[]):[];
      const box=c&&id?this.box(id,c.frame,c):null;
      this.startButton.hidden=!!this.draft;this.actions.hidden=!this.draft;this.guide.hidden=!this.draft;
      this.startButton.disabled=!c?.ready||!box||(!values.some(v=>v.frame===c.frame)&&values.length>=MAX);
      const message=this.draft ? '修正 '+(this.draft.frame/c.fps).toFixed(2)+' 秒' :
        !id ? '先选择一个已有推荐主体' : !box ? '此时主体不可见，无法修正' :
        values.some(v=>v.frame===c.frame)?'当前帧已修正 · 共 '+values.length+' 个':
        values.length? '已保存 '+values.length+' 个修正关键帧':'暂停后可修正当前主体';
      if(this.status.textContent!==message)this.status.textContent=message;
      const key=JSON.stringify([id,values,!!this.draft]);
      if(key!==this.listKey){
        this.listKey=key;this.list.replaceChildren();
        if(values.length){
          for(const item of values){
            const group=document.createElement('span');group.className='kf-chip';
            const jump=document.createElement('button');jump.type='button';jump.textContent='◆ '+(item.frame/c.fps).toFixed(2)+'s';jump.title='跳转到修正关键帧';jump.disabled=!!this.draft;
            jump.onclick=()=>this.o.seek(item.frame);
            const remove=document.createElement('button');remove.type='button';remove.textContent='×';remove.setAttribute('aria-label','删除 '+(item.frame/c.fps).toFixed(2)+' 秒修正');remove.disabled=!!this.draft;
            remove.onclick=()=>{this.edits[id]=values.filter(v=>v.frame!==item.frame);this.persist();};
            group.append(jump,remove);this.list.append(group);
          }
        }
      }
    }
    start() {
      this.o.pause();
      const c=this.o.context();
      if(!c?.ready||!c.track)return;
      const box=this.box(c.track,c.frame,c);
      if(!box)return;
      this.draft={id:c.track,frame:c.frame,box:[...box],original:[...box]};
      this.o.lock?.(true);this.o.canvas.classList.add('kf-editing');this.sync();this.o.redraw();
    }
    finish() {
      this.draft=null;this.gesture=null;
      this.o.canvas.classList.remove('kf-editing');this.o.lock?.(false);this.sync();
    }
    cancel() {this.finish();this.o.redraw();}
    save() {
      const d=this.draft,c=this.o.context();
      if(!d||!c||!valid(d.box,c.width,c.height))return;
      const values=(this.edits[d.id]||[]).filter(v=>v.frame!==d.frame);
      if(values.length>=MAX)return;
      // Save an actual, bounded analyzed frame coordinate, never a CSS coordinate.
      values.push({frame:d.frame,box:d.box.map(v=>Math.round(v*1000)/1000)});
      this.edits[d.id]=values.sort((a,b)=>a.frame-b.frame);
      this.finish();this.persist();
    }
    point(e) {
      const c=this.o.context(),r=this.o.canvas.getBoundingClientRect();
      return {x:clamp((e.clientX-r.left)*c.width/r.width,0,c.width),y:clamp((e.clientY-r.top)*c.height/r.height,0,c.height),sx:r.width/c.width,sy:r.height/c.height};
    }
    down(e) {
      if(e.button!==0&&e.pointerType==='mouse')return;
      const p=this.point(e),b=this.draft.box;
      const corners=[[0,1],[2,1],[2,3],[0,3]];
      const corner=corners.find(([x,y])=>Math.hypot((p.x-b[x])*p.sx,(p.y-b[y])*p.sy)<=14);
      const inside=p.x>=b[0]&&p.x<=b[2]&&p.y>=b[1]&&p.y<=b[3];
      this.gesture={p,start:[...b],mode:corner?'resize':inside?'move':'new',corner,pointer:e.pointerId};
      this.o.canvas.setPointerCapture(e.pointerId);
    }
    move(e) {
      const g=this.gesture,c=this.o.context();
      if(!g||e.pointerId!==g.pointer||!c)return;
      const p=this.point(e), b=g.start.slice();
      const minX=Math.max(2,1/p.sx),minY=Math.max(2,1/p.sy);
      if(g.mode==='move'){
        const dx=clamp(p.x-g.p.x,-b[0],c.width-b[2]),dy=clamp(p.y-g.p.y,-b[1],c.height-b[3]);
        b[0]+=dx;b[2]+=dx;b[1]+=dy;b[3]+=dy;
      }else if(g.mode==='resize'){
        const [x,y]=g.corner;
        b[x]=x===0?clamp(p.x,0,b[2]-minX):clamp(p.x,b[0]+minX,c.width);
        b[y]=y===1?clamp(p.y,0,b[3]-minY):clamp(p.y,b[1]+minY,c.height);
      }else{
        b[0]=Math.min(p.x,g.p.x);b[2]=Math.max(p.x,g.p.x);b[1]=Math.min(p.y,g.p.y);b[3]=Math.max(p.y,g.p.y);
      }
      if(valid(b,c.width,c.height)){this.draft.box=b;this.o.redraw();}
    }
    up(e) {if(this.gesture?.pointer===e.pointerId){this.move(e);this.gesture=null;if(this.o.canvas.hasPointerCapture(e.pointerId))this.o.canvas.releasePointerCapture(e.pointerId);}}
    abortGesture(){if(this.gesture){this.draft.box=this.gesture.start;this.gesture=null;this.o.redraw();}}
    paint(ctx,w,h,c) {
      if(!this.draft)return;
      const b=this.draft.box, sx=w/c.width,sy=h/c.height;
      const [x1,y1,x2,y2]=b.map((v,i)=>v*(i%2?sy:sx));
      ctx.save();ctx.strokeStyle='#F0E722';ctx.lineWidth=2.5;ctx.strokeRect(x1,y1,x2-x1,y2-y1);
      ctx.fillStyle='#F0E722';ctx.strokeStyle='#163A87';ctx.lineWidth=1.5;
      for(const [x,y] of [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]){ctx.fillRect(x-5,y-5,10,10);ctx.strokeRect(x-5,y-5,10,10);}
      ctx.restore();
    }
  }
  root.KeyframeCorrections={Editor,at,merged,anchorsFor,valid};
})(typeof window!=='undefined'?window:globalThis);
