const $ = id => document.getElementById(id);
const demoId = location.pathname.match(/^\/demo\/([a-f0-9]{12})$/)?.[1] || null;
document.body.classList.toggle('demo-mode', !!demoId);
const ui = {file:$('file'),filename:$('filename'),fileAdvice:$('file-advice'),adviceText:$('file-advice-text'),useRecommendedMode:$('use-recommended-mode'),engine:$('analysis-version'),mode:$('analysis-mode'),performance:$('performance-mode'),quality:$('export-quality'),versionNote:$('version-note'),resultVersion:$('result-version'),
  analyze:$('analyze'),status:$('status'),workspace:$('workspace'),demos:$('demos'),
  detailTitle:$('detail-title'),detailCategory:$('detail-category'),detailDescription:$('detail-description'),demoPreviewGuide:$('demo-preview-guide'),
  video:$('video'),image:$('mov-frame'),canvas:$('overlay'),play:$('play'),scrubber:$('scrubber'),duration:$('duration'),tracks:$('tracks'),checkpoints:$('checkpoints'),time:$('time-label'),
  demoLiveInput:$('demo-live-input'),demoText:$('demo-label-text'),
  note:$('frame-note'),text:$('label-text'),angle:$('angle'),angleValue:$('angle-value'),selection:$('selection'),export:$('export'),
  exportStatus:$('export-status'),download:$('download')};
let session = null, chosen = null, visibleBoxes = [], currentIndex = -1;
let movTime = 0, movPlaying = false, movStartTime = 0, movStartMs = 0, shownFrame = -1, loadedFrame = -1;
let labelHit = null, draggingAngle = false, ignoreCanvasClick = false;
const styleUI = {size:$('font-size'),text:$('text-color'),bg:$('background-color'),opacity:$('background-opacity'),transparent:$('transparent-background'),sizeValue:$('font-size-value'),opacityValue:$('opacity-value'),note:$('style-note')};
const layers = new Map(), MAX_LAYERS = 20;
let exportBusy = false, editRevision = 0;
const defaultStyle = () => ({font_size:32,text_color:'#ffffff',background_color:'#163a87',background_opacity:92});
const freshLayer = () => ({text:'',angle:270,style:defaultStyle(),previousOpacity:92,bitmap:null,info:null,key:'',generation:0,timer:null,note:''});
const active = () => layers.get(chosen);
const included = () => (session?.tracks || []).map(t=>({id:t.id,layer:layers.get(t.id)})).filter(x=>x.layer?.text.trim());
function clearLayers(){for(const layer of layers.values())clearTimeout(layer.timer);layers.clear();}

function correctionContext() {
  if(!session) return null;
  const frame = isMov() ? Math.max(0,loadedFrame) :
    Math.max(0,Math.min(session.frames-1,Math.floor(mediaTime()*session.fps+1e-4)));
  return {rows:session.timeline,frame,fps:session.fps,count:session.frames,
    width:session.analysis_width,height:session.analysis_height,track:chosen,
    ready:!repairBusy&&(isMov() ? loadedFrame>=0&&loadedFrame===shownFrame :
      ui.video.readyState>=2&&!ui.video.seeking)};
}
const correction = new KeyframeCorrections.Editor({
  root:$('keyframe-controls'),canvas:ui.canvas,context:correctionContext,
  pause:()=>{if(isMov()){movPlaying=false;ui.play.textContent='播放 ▶';}else ui.video.pause();},
  seek:frame=>seek(frame/session.fps+1e-7),
  lock:locked=>{
    ui.play.disabled=locked;ui.scrubber.disabled=locked;
    for(const el of [...ui.tracks.querySelectorAll('button'),...ui.checkpoints.querySelectorAll('button')])el.disabled=locked;
    updateExportButton();
  },
  changed:()=>{editChanged();saveRepairState();updateExportButton();},
  redraw:()=>draw()
});

// Track repairs are a declarative edit plan. Raw model checkpoints never change.
// The server returns resolved checkpoints used by both this editor and export.
const repairUI = {root:$('repair-controls'),fields:$('repair-fields'),current:$('repair-current'),
  target:$('repair-target'),inspect:$('repair-inspect'),style:$('repair-style'),confirm:$('repair-confirm'),
  merge:$('repair-merge'),gap:$('repair-gap'),gapInspect:$('repair-gap-inspect'),gapInfo:$('repair-gap-info'),
  hide:$('repair-hide'),fill:$('repair-fill'),undo:$('repair-undo'),reset:$('repair-reset'),status:$('repair-status'),
  start:$('segment-start'),end:$('segment-end'),startView:$('segment-start-view'),endView:$('segment-end-view'),
  segmentTarget:$('segment-target'),segmentConfirm:$('segment-confirm'),segmentApply:$('segment-apply'),segmentInfo:$('segment-info')};
let rawRepairData = null, repairHistory = [], repairBusy = false, repairUIRows = null, repairUITrack = null, segmentOptionsKey = null;
const repairData = () => ({timeline:session.timeline,tracks:session.tracks,gaps:session.gaps||[],
  repair_plan:session.repair_plan||{merges:[],gaps:[]}});
const hasRepair = () => !!((session?.repair_plan?.merges?.length||0)+(session?.repair_plan?.gaps?.length||0)+(session?.repair_plan?.operations?.length||0));
const repairStorageKey = () => 'video_follow_track_repair_v1:'+session.id;
const originalCorrectionKey = () => 'video_manual_keyframes_v1:local-'+session.id;
const cloned = x => JSON.parse(JSON.stringify(x));
const currentGap = () => (session?.gaps||[]).find(g=>g.track_id===chosen &&
  repairUI.gap.value===g.start_frame+':'+g.end_frame);
const repairMessage = message => {repairUI.status.textContent=message;};
function saveRepairState(){
  if(!session)return;
  try{
    if(hasRepair()) localStorage.setItem(repairStorageKey(),JSON.stringify({plan:session.repair_plan,edits:correction.edits}));
    else localStorage.removeItem(repairStorageKey());
  }catch(_){repairMessage('浏览器无法保存修复；本次预览与导出仍可使用。');}
}
async function resolveRepair(plan, owner=session){
  return await json('/api/track-repair',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:owner.id,repair_plan:plan})});
}
function checkRepairEdits(edits, data){
  for(const [id,values] of Object.entries(edits)){
    if(!Array.isArray(values)||values.length>200)throw Error('合并后的关键帧超过 200 个，请先删去不需要的修正。');
    if(!values.length)continue;
    if(!data.tracks.some(t=>t.id===id))throw Error('修正关键帧的轨迹已不存在。');
    const anchors=KeyframeCorrections.anchorsFor(data.timeline,id), seen=new Set();
    for(const v of values){
      if(!v||!Number.isInteger(v.frame)||v.frame<0||v.frame>=session.frames||seen.has(v.frame)
        ||!KeyframeCorrections.valid(v.box,session.analysis_width,session.analysis_height)
        ||!KeyframeCorrections.at(anchors,v.frame))
        throw Error('已有修正关键帧位于本次隐藏区间或重复帧。请先删除冲突的修正，再操作。');
      seen.add(v.frame);
    }
  }
}
function setRepairData(data){
  Object.assign(session,{timeline:data.timeline,tracks:data.tracks,gaps:data.gaps,repair_plan:data.repair_plan});
  repairUIRows=null;
}
function snapshotLayer(id){
  const l=layers.get(id);
  return l?{text:l.text,angle:l.angle,style:{...l.style},previousOpacity:l.previousOpacity}:null;
}
function putLayer(id, saved){
  const old=layers.get(id);if(old)clearTimeout(old.timer);
  layers.delete(id);
  if(saved)layers.set(id,{...freshLayer(),...saved,style:{...saved.style}});
}
function segmentRange(){
  if(!repairUI.start.value||!repairUI.end.value)return null;
  const start=Number(repairUI.start.value),end=Number(repairUI.end.value);
  if(!Number.isInteger(start)||!Number.isInteger(end)||start>end)return null;
  const rows=session.timeline.filter(r=>r.frame>=start&&r.frame<=end);
  if(!rows.length||!rows[0].boxes[chosen]||!rows[rows.length-1].boxes[chosen])return null;
  const actual=rows.filter(r=>r.boxes[chosen]&&!r.repair_interpolated?.includes(chosen));
  return {start,end,rows,actual};
}
function newSegmentId(){
  const used=new Set([...(rawRepairData?.tracks||[]).map(t=>t.id),...session.tracks.map(t=>t.id),
    ...(session.repair_plan.operations||[]).filter(o=>o.kind==='split').map(o=>o.target)]);
  let i=1;while(used.has('S'+String(i).padStart(3,'0')))i++;
  return 'S'+String(i).padStart(3,'0');
}
function refreshSegment(blocked){
  const range=segmentRange();
  const key=JSON.stringify([chosen,range?.start,range?.end,session.tracks.map(t=>t.id)]);
  if(segmentOptionsKey!==key){
    segmentOptionsKey=key;const old=repairUI.segmentTarget.value;
    repairUI.segmentTarget.replaceChildren(new Option('请选择归属',''));
    if(range){
      const outside=session.timeline.some(r=>r.boxes[chosen]&&!r.repair_interpolated?.includes(chosen)&&(r.frame<range.start||r.frame>range.end));
      const split=new Option('拆分为新主体（独立文字）','new');split.disabled=!outside;repairUI.segmentTarget.append(split);
      for(const t of session.tracks.filter(t=>t.id!==chosen)){
        const overlap=range.rows.some(r=>r.boxes[t.id]);
        const o=new Option(t.id+(overlap?' · 区间已有框':''),t.id);o.disabled=overlap;repairUI.segmentTarget.append(o);
      }
    }
    if([...repairUI.segmentTarget.options].some(o=>o.value===old&&!o.disabled))repairUI.segmentTarget.value=old;
    repairUI.segmentConfirm.checked=false;
  }
  const dest=repairUI.segmentTarget.value;
  const validDest=[...repairUI.segmentTarget.options].some(o=>o.value===dest&&dest&&!o.disabled);
  repairUI.startView.disabled=blocked||!repairUI.start.value;
  repairUI.endView.disabled=blocked||!repairUI.end.value;
  repairUI.segmentTarget.disabled=blocked||!range;
  repairUI.segmentConfirm.disabled=blocked||!range||!validDest;
  repairUI.segmentApply.disabled=blocked||!range||!validDest||!repairUI.segmentConfirm.checked;
  repairUI.segmentApply.textContent=dest==='new'?'拆出新主体':validDest?'重接到 '+dest:'拆分或重接这段';
  repairUI.segmentInfo.textContent=range?
    ((range.start/session.fps).toFixed(2)+'–'+(range.end/session.fps).toFixed(2)+'s · '+range.actual.length+' 个实际检查点'+
    (dest==='new'?' · 新主体不复制文字':validDest?' · 保留 '+dest+' 的文字与样式':'')):
    '请选择先于或等于结束点的开始检查点；首尾必须是实际可见框。';
}
function refreshRepair(){
  if(!session)return;
  if(repairUIRows!==session.timeline||repairUITrack!==chosen){
    repairUIRows=session.timeline;repairUITrack=chosen;
    const t=session.tracks.find(x=>x.id===chosen);
    repairUI.current.textContent=t?('当前主体 '+t.id+((t.members||[]).length>1?' · 来源 '+t.members.join(' + '):''))
      :'先选择一个主体。';
    const prevTarget=repairUI.target.value,prevGap=repairUI.gap.value;
    repairUI.target.replaceChildren(new Option('请选择轨迹',''));
    if(t){
      const overlap=new Set();
      for(const row of session.timeline)if(row.boxes[chosen])for(const id of Object.keys(row.boxes))if(id!==chosen)overlap.add(id);
      // A user-confirmed interpolation can make two repaired tracks co-visible;
      // list as a conflict, but the server remains the authoritative validator.
      for(const other of session.tracks.filter(x=>x.id!==chosen)){
        const o=new Option(other.id+' · '+other.first_time.toFixed(1)+'–'+(other.last_time??other.first_time).toFixed(1)+'s'+
          (overlap.has(other.id)?' · 同时可见':''),other.id);
        o.disabled=overlap.has(other.id);repairUI.target.append(o);
      }
    }
    if([...repairUI.target.options].some(o=>o.value===prevTarget&&!o.disabled))repairUI.target.value=prevTarget;
    else repairUI.target.value='';
    repairUI.confirm.checked=false;
    segmentOptionsKey=null;
    for(const el of [repairUI.start,repairUI.end]){
      el.replaceChildren(new Option('请选择检查点',''));
      for(const row of session.timeline.filter(r=>r.boxes[chosen]&&!r.repair_interpolated?.includes(chosen)))
        el.append(new Option((row.frame/session.fps).toFixed(2)+'s · 帧 '+row.frame,String(row.frame)));
    }
    repairUI.segmentTarget.value='';repairUI.segmentConfirm.checked=false;
    repairUI.style.value=layers.get(chosen)?.text.trim()?'keep':'join';
    repairUI.gap.replaceChildren(new Option('请选择空白区间',''));
    for(const gap of (session.gaps||[]).filter(g=>g.track_id===chosen)){
      const mode=gap.mode==='interpolate'?'已补齐':gap.mode==='hide'?'隐藏':'原始隐藏';
      repairUI.gap.append(new Option((gap.start_frame/session.fps).toFixed(2)+'–'+(gap.end_frame/session.fps).toFixed(2)+'s · '+mode,gap.start_frame+':'+gap.end_frame));
    }
    if(prevGap&&[...repairUI.gap.options].some(o=>o.value===prevGap))repairUI.gap.value=prevGap;
    else if(repairUI.gap.options.length===2)repairUI.gap.selectedIndex=1;
  }
  const blocked=repairBusy||exportBusy||!!correction.draft;
  repairUI.fields.disabled=blocked||!chosen;
  refreshSegment(blocked||!chosen);
  const target=repairUI.target.value;
  repairUI.inspect.disabled=blocked||!target;
  repairUI.merge.disabled=blocked||!target||!repairUI.confirm.checked;
  const gap=currentGap();
  repairUI.gapInspect.disabled=blocked||!gap;
  repairUI.hide.disabled=blocked||!gap||gap.mode==='hide';
  repairUI.fill.disabled=blocked||!gap||!gap.fillable||gap.mode==='interpolate';
  repairUI.undo.disabled=blocked||!repairHistory.length;
  repairUI.reset.disabled=blocked||!hasRepair();
  repairUI.gapInfo.textContent=gap?(
    '两端相隔 '+gap.seconds.toFixed(2)+' 秒 · '+gap.missing_checkpoints+' 个缺失检查点 · '+
    (gap.mode==='interpolate'?'已使用插值框':gap.mode==='hide'?'空白区间隐藏':'按原始检查点隐藏')+
    (gap.fillable?'':' · '+(gap.blocked_reason||'超过短暂补齐上限'))):'请选择当前主体前后都可见的空白区间。';
}
repairUI.target.addEventListener('change',()=>{repairUI.confirm.checked=false;repairUI.style.value=layers.get(chosen)?.text.trim()?'keep':'join';refreshRepair();});
repairUI.confirm.addEventListener('change',refreshRepair);
repairUI.gap.addEventListener('change',refreshRepair);
repairUI.inspect.addEventListener('click',()=>{
  const t=session?.tracks.find(x=>x.id===repairUI.target.value);
  if(t){correction.o.pause();seek(t.first_time);}
});
repairUI.gapInspect.addEventListener('click',()=>{
  const g=currentGap();if(g){correction.o.pause();seek((g.start_frame+g.end_frame)/2/session.fps);}
});
function finishRepair(data, nextEdits, nextChosen, affected, layerChanges){
  setRepairData(data);
  for(const [id,saved] of Object.entries(layerChanges))putLayer(id,saved);
  correction.edits=nextEdits;
  correction.key=hasRepair()?null:originalCorrectionKey();
  correction.cache.clear();correction.listKey='';
  chosen=nextChosen&&session.tracks.some(t=>t.id===nextChosen)?nextChosen:null;
  if(chosen&&!layers.has(chosen))layers.set(chosen,freshLayer());
  rebuildTrackList();syncEditor();
  // The original per-video correction storage is preserved while a repair is active.
  correction.persist();
  for(const id of affected)if(layers.get(id)?.text.trim())requestPanel(id);
  updateExportButton();draw();
}
async function applyRepair(plan, affected, mutate, message, nextChosen=chosen, jumpFrame=null){
  if(!session||repairBusy||exportBusy||correction.draft)return;
  const owner=session;
  repairBusy=true;refreshRepair();updateExportButton();correction.sync();repairMessage('正在计算修复…');
  try{
    const data=await resolveRepair(plan,owner);
    if(session!==owner)return;
    // Snapshot only affected identities; undo never rolls back unrelated labels.
    const previous={data:repairData(),chosen,affected:[...affected],layerStates:{},edits:{}};
    for(const id of affected){
      previous.layerStates[id]=snapshotLayer(id);
      previous.edits[id]=correction.exportFor(id);
    }
    const nextEdits=cloned(correction.edits),layerChanges={};
    mutate(nextEdits,layerChanges,data);
    checkRepairEdits(nextEdits,data);
    repairHistory.push(previous);
    finishRepair(data,nextEdits,nextChosen,affected,layerChanges);
    if(jumpFrame!==null){correction.o.pause();seek(jumpFrame/session.fps+1e-7);}
    repairMessage(message);
  }catch(error){if(session===owner)repairMessage('未应用修复：'+error.message);}
  finally{if(session===owner){repairBusy=false;refreshRepair();updateExportButton();correction.sync();draw();}}
}
repairUI.merge.addEventListener('click',()=>{
  if(repairUI.merge.disabled)return;
  const keep=chosen, join=repairUI.target.value, styleOwner=repairUI.style.value==='join'?join:keep;
  const plan=cloned(session.repair_plan);
  if(plan.operations?.length)plan.operations.push({kind:'merge',keep,join});
  else plan.merges.push({keep,join});
  for(const gap of plan.gaps)if(gap.track_id===join)gap.track_id=keep;
  applyRepair(plan,[keep,join],(edits,changes)=>{
    edits[keep]=[...(edits[keep]||[]),...(edits[join]||[])].sort((a,b)=>a.frame-b.frame);
    delete edits[join];
    changes[keep]=snapshotLayer(styleOwner)||{text:'',angle:270,style:defaultStyle(),previousOpacity:92};
    changes[join]=null;
  },join+' 已合并到 '+keep+'。空白区间默认隐藏，文字在主体重新出现时恢复。');
});
for(const el of [repairUI.start,repairUI.end]){
  el.addEventListener('change',()=>{repairUI.segmentConfirm.checked=false;refreshRepair();});
}
repairUI.segmentTarget.addEventListener('change',()=>{repairUI.segmentConfirm.checked=false;refreshRepair();});
repairUI.segmentConfirm.addEventListener('change',refreshRepair);
for(const [select,view] of [[repairUI.start,repairUI.startView],[repairUI.end,repairUI.endView]]){
  view.addEventListener('click',()=>{if(select.value&&session){correction.o.pause();seek(Number(select.value)/session.fps+1e-7);}});
}
repairUI.segmentApply.addEventListener('click',()=>{
  if(repairUI.segmentApply.disabled)return;
  const range=segmentRange();if(!range)return;
  const source=chosen,split=repairUI.segmentTarget.value==='new';
  const target=split?newSegmentId():repairUI.segmentTarget.value;
  const plan=cloned(session.repair_plan);
  (plan.operations??=[]).push({kind:split?'split':'reconnect',source,target,start_frame:range.start,end_frame:range.end});
  applyRepair(plan,[source,target],(edits,changes,data)=>{
    const inside=k=>k.frame>=range.start&&k.frame<=range.end;
    const moving=(edits[source]||[]).filter(inside);
    edits[source]=(edits[source]||[]).filter(k=>!inside(k));
    if(!edits[source].length)delete edits[source];
    edits[target]=[...(edits[target]||[]),...moving].sort((a,b)=>a.frame-b.frame);
    if(!edits[target].length)delete edits[target];
    if(split)changes[target]={text:'',angle:270,style:defaultStyle(),previousOpacity:92};
    if(!data.tracks.some(t=>t.id===source))changes[source]=null;
  },split?'已拆出 '+target+'；原主体文字留在剩余轨迹，新主体可独立编辑。':
    '已将所选区间重接到 '+target+'；目标的原有文字样式与其他主体不变。',target,range.start);
});
function setGapMode(mode){
  const gap=currentGap();if(!gap)return;
  const plan=cloned(session.repair_plan),key=g=>g.track_id===gap.track_id&&g.start_frame===gap.start_frame&&g.end_frame===gap.end_frame;
  plan.gaps=plan.gaps.filter(g=>!key(g));
  plan.gaps.push({track_id:gap.track_id,start_frame:gap.start_frame,end_frame:gap.end_frame,mode});
  applyRepair(plan,[gap.track_id],()=>{},mode==='interpolate'?'已补齐该短暂漏检区间。请播放确认位置，必要时修正关键帧。':'已隐藏该区间，主体重新出现后恢复原文字。');
}
repairUI.hide.addEventListener('click',()=>setGapMode('hide'));
repairUI.fill.addEventListener('click',()=>setGapMode('interpolate'));
repairUI.undo.addEventListener('click',()=>{
  if(repairUI.undo.disabled)return;
  const prev=repairHistory[repairHistory.length-1];
  if(!confirm('撤销上一次轨迹修复？该主体自这次修复后的文字和关键帧调整也会回到修复前；其他主体不受影响。'))return;
  repairHistory.pop();
  const edits=cloned(correction.edits);
  for(const id of prev.affected){if(prev.edits[id].length)edits[id]=prev.edits[id];else delete edits[id];}
  finishRepair(prev.data,edits,prev.chosen,prev.affected,prev.layerStates);
  repairMessage('已撤销上一次修复。');
});
repairUI.reset.addEventListener('click',()=>{
  if(repairUI.reset.disabled||!confirm('恢复原始模型轨迹？所有合并、分段重接、拆分、补齐与修复期间的框调整都会撤销，恢复原始保存的关键帧；仍存在的主体保留当前文字样式。'))return;
  setRepairData(rawRepairData);repairHistory=[];
  for(const id of [...layers.keys()])if(!session.tracks.some(t=>t.id===id))putLayer(id,null);
  if(!session.tracks.some(t=>t.id===chosen))chosen=null;
  correction.configure('local-'+session.id);
  saveRepairState();editChanged();rebuildTrackList();syncEditor();updateExportButton();draw();
  repairMessage('已恢复原始轨迹和原有关键帧。');
});
async function restoreRepair(){
  rawRepairData=repairData();repairHistory=[];repairBusy=true;repairUIRows=null;
  repairMessage('');
  const owner=session;
  try{
    const saved=JSON.parse(localStorage.getItem(repairStorageKey())||'null');
    if(saved?.plan){
      const data=await resolveRepair(saved.plan,owner);
      if(session!==owner)return;
      checkRepairEdits(saved.edits||{},data);
      setRepairData(data);
      correction.key=null;correction.edits=saved.edits||{};correction.cache.clear();correction.listKey='';
      repairMessage('已恢复本视频保存的轨迹修复与关键帧。');
    }
  }catch(_){if(session===owner)repairMessage('保存的修复无法应用，本次保留原始轨迹。');}
  finally{if(session===owner)repairBusy=false;}
}

function getStyle() {
  return {font_size:Number(styleUI.size.value),text_color:styleUI.text.value,
    background_color:styleUI.bg.value,background_opacity:Number(styleUI.opacity.value)};
}
function panelKey(layer) {return JSON.stringify([session?.id,layer.text.trim(),layer.style]);}
function ready(layer) {return !!layer.bitmap && layer.key===panelKey(layer);}
function editChanged() {editRevision++;ui.download.classList.add('hidden');}
function updateLayerRows() {
  const list=included();
  $('layer-count').textContent = `${list.length} 个主体已添加文字`;
  for(const item of ui.tracks.querySelectorAll('.track')){
    const layer=layers.get(item.dataset.id);
    item.classList.toggle('has-label',!!layer?.text.trim());
    item.classList.toggle('selected',item.dataset.id===chosen);
    item.querySelector('.track-label').textContent=layer?.text.trim() ? '✓ '+layer.text.trim() : '未添加文字';
  }
  $('remove-label').disabled=!active()?.text || !!correction.draft;
}
function syncEditor() {
  const layer=active(), style=layer?.style||defaultStyle();
  ui.text.disabled=ui.demoText.disabled=ui.angle.disabled=!layer;
  document.querySelector('.style-field').disabled=!layer;
  ui.text.value=ui.demoText.value=layer?.text||'';
  ui.angle.value=String(layer?.angle??270);
  ui.angleValue.textContent=ui.angle.value+'°';
  styleUI.size.value=style.font_size;styleUI.text.value=style.text_color;
  styleUI.bg.value=style.background_color;styleUI.opacity.value=style.background_opacity;
  updateStyleIndicators();
  styleUI.note.textContent=layer?.note||'字号按画面相对大小计算；高清导出会重新渲染文字。';
  ui.selection.textContent=layer ? `正在编辑 ${chosen} · 其他主体的文字会保留` : '尚未选择主体';
  $('active-track-title').textContent=layer ? `${chosen} 的文字` : '要显示的文字';
  updateLayerRows();
}
function updateStyleIndicators(){
  styleUI.sizeValue.textContent=styleUI.size.value+' px';
  styleUI.opacityValue.textContent=styleUI.opacity.value+'%';
  styleUI.transparent.checked=Number(styleUI.opacity.value)===0;
  styleUI.bg.disabled=styleUI.transparent.checked;
}
function requestPanel(id) {
  const layer=layers.get(id);
  if(!layer)return;
  clearTimeout(layer.timer);
  const key=panelKey(layer),generation=++layer.generation, owner=session;
  layer.bitmap=null;layer.info=null;layer.key='';
  layer.note=layer.text.trim()?'更新文字预览…':'输入文字后即可实时预览。';
  if(chosen===id)styleUI.note.textContent=layer.note;
  updateExportButton();draw();
  if(!owner||!layer.text.trim())return;
  const payload={session_id:owner.id,text:layer.text.trim(),style:{...layer.style}};
  const current=()=>session===owner && layers.get(id)===layer && generation===layer.generation && key===panelKey(layer);
  layer.timer=setTimeout(async()=>{
    try{
      const info=await json('/api/label-panel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      const picture=new Image();picture.src='data:image/png;base64,'+info.png;await picture.decode();
      if(!current())return;
      layer.bitmap=picture;layer.info=info;layer.key=key;
      layer.note='实时预览与导出使用相同的文字渲染。';
    }catch(error){
      if(!current())return;
      layer.note=error.message;
    }
    if(chosen===id)styleUI.note.textContent=layer.note;
    updateExportButton();draw();
  },45);
}
function styleChanged(){
  const layer=active();if(!layer)return;
  layer.style=getStyle();
  if(layer.style.background_opacity>0)layer.previousOpacity=layer.style.background_opacity;
  updateStyleIndicators();editChanged();requestPanel(chosen);
}
for(const control of [styleUI.size,styleUI.text,styleUI.bg,styleUI.opacity])control.addEventListener('input',styleChanged);
styleUI.transparent.addEventListener('change',()=>{
  const layer=active();if(!layer)return;
  if(styleUI.transparent.checked){layer.previousOpacity=Number(styleUI.opacity.value)||layer.previousOpacity;styleUI.opacity.value=0;}
  else styleUI.opacity.value=layer.previousOpacity;
  styleChanged();
});

async function json(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `请求失败：${response.status}`);
  return body;
}
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
function status(message) { ui.status.textContent = message; }
function isMov() {return !!session?.frame_preview;}
function mediaTime() {return isMov() ? movTime : ui.video.currentTime;}
function mediaDuration() {return session ? (session.frames - 1) / session.fps : 0;}
function showMovFrame() {
  if (!isMov()) return;
  const stride = session.frame_preview.stride;
  const frame = movTime >= mediaDuration() ? session.frames - 1 :
    Math.floor((movTime * session.fps+1e-4) / stride) * stride;
  if (frame !== shownFrame) {
    shownFrame = frame;
    ui.image.src = `/api/frame/${session.id}/${frame}`;
  }
}
function syncPlayback() {
  const time = mediaTime();
  ui.scrubber.value = String(time);
  ui.duration.textContent = `${clock(time)} / ${clock(isMov() ? mediaDuration() : ui.video.duration)}`;
  draw();
}
function seek(time) {
  if (isMov()) {
    movTime = Math.max(0, Math.min(mediaDuration(), time));
    if (movPlaying) {movStartTime = movTime; movStartMs = performance.now();}
    showMovFrame(); syncPlayback();
  } else {ui.video.currentTime = time; draw();}
}
function movTick(now) {
  if (!movPlaying || !isMov()) return;
  movTime = Math.min(mediaDuration(), movStartTime + (now - movStartMs) / 1000);
  showMovFrame(); syncPlayback();
  if (movTime >= mediaDuration()) {movPlaying = false; ui.play.textContent = '播放 ▶';}
  else requestAnimationFrame(movTick);
}

let fileProbeToken=0, fileDimensions=null, v41Available=false;
const isHighResolution=(width,height)=>Math.max(width,height)>=2160;
function updateFileAdvice(){
  if(!fileDimensions)return;
  const {width,height}=fileDimensions, high=isHighResolution(width,height);
  ui.fileAdvice.classList.remove('hidden');
  const fastChosen=ui.engine.value==='v41'&&ui.mode.value==='original'&&ui.performance.value==='fast';
  ui.useRecommendedMode.classList.toggle('hidden',!high||!v41Available||fastChosen);
  ui.adviceText.textContent=high
    ? `${width} × ${height} · 高分辨率视频。${v41Available?(fastChosen?'已选原片 + 实验加速，可随时切回标准。':'可试用原片 + 实验加速，不降低分析分辨率。'):'当前缺少 v41 模型文件，可继续使用基础版原片分析。'}`
    : `${width} × ${height} · 原片分析即可；如需，也可以手动切换实验加速。`;
}
function syncPerformanceChoice(){
  ui.performance.disabled=ui.engine.value!=='v41';
  if(ui.performance.disabled)ui.performance.value='standard';
  updateFileAdvice();
}
ui.engine.addEventListener('change',syncPerformanceChoice);
ui.mode.addEventListener('change',updateFileAdvice);
ui.performance.addEventListener('change',updateFileAdvice);
ui.useRecommendedMode.addEventListener('click',()=>{
  if(!v41Available||!fileDimensions||!isHighResolution(fileDimensions.width,fileDimensions.height))return;
  ui.engine.value='v41';ui.mode.value='original';ui.performance.value='fast';
  syncPerformanceChoice();
});
function probeFileDimensions(file){
  const token=++fileProbeToken;
  fileDimensions=null;
  ui.fileAdvice.classList.add('hidden');
  ui.useRecommendedMode.classList.add('hidden');
  if(!file)return;
  ui.fileAdvice.classList.remove('hidden');
  ui.adviceText.textContent='正在读取视频分辨率…';
  const probe=document.createElement('video');
  let url, timer, finished=false;
  function finish(width,height){
    if(finished)return;finished=true;
    clearTimeout(timer);
    probe.removeAttribute('src');probe.load();
    if(url)URL.revokeObjectURL(url);
    if(token!==fileProbeToken)return;
    if(width>0&&height>0){fileDimensions={width,height};updateFileAdvice();}
    else ui.adviceText.textContent='浏览器暂无法读取视频尺寸（例如某些 MOV），仍可手动选择模式后分析。';
  }
  try{
    url=URL.createObjectURL(file);probe.preload='metadata';probe.muted=true;
    probe.onloadedmetadata=()=>finish(probe.videoWidth,probe.videoHeight);
    probe.onerror=()=>finish(0,0);
    timer=setTimeout(()=>finish(0,0),5000);
    probe.src=url;
  }catch{finish(0,0);}
}

ui.file.addEventListener('change', () => {
  const file = ui.file.files[0];
  ui.filename.textContent = file ? file.name : '尚未选择文件';
  ui.analyze.disabled = !file;
  probeFileDimensions(file);
});

ui.analyze.addEventListener('click', async () => {
  const file = ui.file.files[0];
  if (!file||repairBusy) return;
  const version = ui.engine.value,mode=ui.mode.value,performance=version==='v41'?ui.performance.value:'standard';
  if(correction.draft)correction.cancel();
  session = null; chosen = null; clearLayers(); editChanged();
  ui.workspace.classList.add('hidden');
  ui.download.classList.add('hidden');
  ui.analyze.disabled = true;
  try {
    status(`正在接收 ${file.name}，将使用 ${version === 'v41' ? '实验版 v41' : '基础版 v17'}…`);
    const start = await json('/api/upload', {method:'POST', headers:{'Content-Type':'application/octet-stream',
      'X-File-Name':encodeURIComponent(file.name),'X-Analysis-Version':version,'X-Analysis-Mode':mode,'X-Performance-Mode':performance},body:file});
    while (true) {
      const job = await json(`/api/status/${start.job_id}`);
      if (job.state === 'error') throw new Error(job.error || '分析失败');
      if (job.state === 'done') break;
      status(job.state === 'queued' ? '等待分析…' : job.state === 'preparing_proxy' ? '正在生成并校验低分辨率代理…' : job.state === 'preparing_preview' ?
        '分析完成，正在转换 MOV 预览…' : `正在分析，已完成 ${job.checkpoints_seen || 0} 个检查点…`);
      await wait(950);
    }
    session = await json(`/api/session/${start.job_id}`);
    history.replaceState({}, '', `/?session=${session.id}`);
    await showSession();
    status(`${session.analysis_version === 'v41' ? '实验版 v41' : '基础版 v17'}分析完成：${session.timeline.length} 个检查点，${session.tracks.length} 条可选轨迹。${session.timings?' 耗时 '+session.timings.ready_seconds+' 秒。':''}`);
  } catch(error) {
    status(`无法完成分析：${error.message}`);
  } finally {
    ui.analyze.disabled = false;
  }
});

function choose(track) {
  if(repairBusy||correction.draft||!session?.tracks.some(t=>t.id===track))return;
  chosen=track;
  if(!layers.has(track))layers.set(track,freshLayer());
  syncEditor();
  const first=session.timeline.find(row=>row.boxes[track]);
  if(first&&!visibleBoxes.some(item=>item.id===track))seek(first.time);
  updateExportButton();draw();
}

function rebuildTrackList(){
  ui.tracks.replaceChildren();
  if (!session.tracks.length) {
    const empty = document.createElement('p');
    empty.className = 'muted'; empty.textContent = '这段视频暂时没有可选择的推荐主体。';
    ui.tracks.append(empty);
  }
  for (const track of session.tracks) {
    const button = document.createElement('button');
    button.className = 'track'; button.dataset.id = track.id;
    const title = document.createElement('strong'); title.textContent = `主体 ${track.id}`+(track.id.startsWith('S')?' · 拆分':'');
    const detail = document.createElement('span');
    detail.textContent = `${track.first_time.toFixed(1)} 秒首次出现 · ${track.points} 个可见检查点` + (track.interpolated_points?'（含 '+track.interpolated_points+' 个补齐）':'') + ((track.members||[]).length>1?' · 来源 '+track.members.join(' + '):'');
    const label=document.createElement('span');label.className='track-label';label.textContent='未添加文字';
    button.append(title, detail, label);
    button.addEventListener('click', () => choose(track.id));
    ui.tracks.append(button);
  }
  ui.checkpoints.replaceChildren();
  for (const row of session.timeline) {
    const button = document.createElement('button');
    button.className = `checkpoint ${Object.keys(row.boxes).length ? '' : 'empty'}`;
    button.textContent = `${row.time.toFixed(1)}s`;
    button.title = Object.keys(row.boxes).length ? '点击跳转' : '此时没有显示推荐';
    button.addEventListener('click', () => seek(row.frame/session.fps+1e-7));
    ui.checkpoints.append(button);
  }
}

async function showSession() {
  localStorage.setItem('video_follow_last_session', session.id);
  chosen = null; visibleBoxes = []; repairUIRows=null; editChanged();
  clearLayers();syncEditor();
  ui.demoLiveInput.classList.toggle('hidden', !demoId || !session.tracks.length);
  ui.download.classList.add('hidden');
  ui.resultVersion.textContent = session.analysis_version === 'v41' ?
    '当前结果来自实验版 v41；推荐框仍可能漏选、重复或跟错对象。' : session.analysis_version === 'v17' ? '当前结果来自基础版 v17。' : `当前结果来自历史开发版 ${session.analysis_version}；仅供编辑功能演示。`;
  if(session.performance_mode==='fast')ui.resultVersion.textContent+=' 当前使用实验加速，不降低分析分辨率。';
  if(session.proxy?.requested==='proxy')ui.resultVersion.textContent += session.proxy.used==='proxy'
    ? ` 低分辨率代理 ${session.analysis_width}×${session.analysis_height}，生成及校验 ${session.proxy.seconds} 秒；导出从原片渲染。`
    : ` 已安全回退原片：${session.proxy.reason||'代理不可用'}。`;
  const standard=session.export_sizes?.standard,original=session.export_sizes?.original;
  ui.quality.options[0].textContent=standard?`标准 · ${standard.join(' × ')}`:'标准（最长边 1080 px）';
  ui.quality.options[1].textContent=original?`原片 · ${original.join(' × ')}`:'原片分辨率';
  ui.quality.value='standard';
  ui.workspace.classList.remove('hidden');
  ui.video.pause(); movPlaying = false; movTime = 0; shownFrame = -1; loadedFrame = -1;
  let proxyPreviewFallback=false;
  ui.video.onerror = () => {
    if(!isMov()&&!proxyPreviewFallback&&session.original_video_url&&session.video_url!==session.original_video_url){
      proxyPreviewFallback=true;
      ui.video.src=session.original_video_url;
      ui.video.load();
      ui.resultVersion.textContent+=' 当前浏览器不支持代理编码，预览改用原片。';
      return;
    }
    if (!isMov()) ui.note.textContent = '此浏览器无法播放该视频预览；分析结果仍可在右侧选择并导出。';
  };
  ui.image.classList.toggle('hidden', !isMov());
  ui.video.classList.toggle('hidden', isMov());
  if (isMov()) {
    ui.video.removeAttribute('src'); ui.video.load();
    ui.image.onload = ()=>{loadedFrame=shownFrame;draw();};
    ui.scrubber.max = String(mediaDuration());
    showMovFrame(); syncPlayback();
  } else {
    ui.video.src = session.video_url;
    ui.video.load();
  }
  correction.configure('local-'+session.id);
  await restoreRepair();
  rebuildTrackList();
  seek(0);
  if (demoId) {
    if (session.tracks.length) {
      choose(session.tracks[0].id);
      ui.demoPreviewGuide.textContent = '已为你选中第一个主体。输入文字，再切换其他主体分别编辑；播放时可同时预览全部文字。';
    } else {
      ui.selection.textContent = '这个案例没有可跟随的推荐主体';
      ui.demoPreviewGuide.textContent = '此案例展示系统不推荐主体的情况，因此没有可添加跟随文字的对象。';
    }
  }
  ui.play.textContent = '播放 ▶';
  ui.exportStatus.textContent = isMov() ? 'MOV 使用静音的逐帧预览；导出也暂不保留音轨。' : '';
  updateExportButton();
  draw();
}

function updateLabel(source) {
  const layer=active();if(!layer)return;
  const value=source.value;
  if(!layer.text.trim() && value.trim() && included().length>=MAX_LAYERS){
    ui.text.value=ui.demoText.value=layer.text;
    ui.exportStatus.textContent=`一次最多编辑 ${MAX_LAYERS} 个文字图层；请先移除其他图层。`;
    return;
  }
  layer.text=value;
  ui.text.value=ui.demoText.value=value;
  editChanged();updateLayerRows();requestPanel(chosen);
}
ui.text.addEventListener('input', () => updateLabel(ui.text));
ui.demoText.addEventListener('input', () => updateLabel(ui.demoText));
$('remove-label').addEventListener('click',()=>{if(active()&&!correction.draft){ui.text.value='';updateLabel(ui.text);}});
function setAngle(value) {
  const layer=active();if(!layer)return;
  const angle=((Math.round(Number(value))%360)+360)%360;
  layer.angle=angle;ui.angle.value=String(angle);ui.angleValue.textContent=angle+'°';
  editChanged();draw();
}
ui.angle.addEventListener('input', () => setAngle(ui.angle.value));
function updateExportButton() {
  const list=included();
  ui.export.disabled=repairBusy||exportBusy||!!correction.draft||!session||!list.length||!list.every(x=>ready(x.layer));
  ui.export.textContent=list.length?`导出 ${list.length} 个主体的跟随视频`:'导出跟随视频';
  $('remove-label').disabled=!active()?.text||!!correction.draft;
  refreshRepair();
}

function checkpointAt(frame) {
  if (!session) return -1;
  let result = -1;
  for (let index = 0; index < session.timeline.length; index++) {
    if (session.timeline[index].frame > frame) break;
    result = index;
  }
  return result;
}

function draw() {
  correction.sync();
  const media = isMov() ? ui.image : ui.video;
  if (!session || !(isMov() ? ui.image.naturalWidth : ui.video.videoWidth)) return;
  const width = media.clientWidth, height = media.clientHeight;
  if (!width || !height) return;
  const pixelRatio = window.devicePixelRatio || 1;
  ui.canvas.width = Math.round(width * pixelRatio);
  ui.canvas.height = Math.round(height * pixelRatio);
  ui.canvas.style.width = `${width}px`;
  ui.canvas.style.height = `${height}px`;
  const ctx = ui.canvas.getContext('2d');
  ctx.scale(pixelRatio, pixelRatio);
  ctx.clearRect(0, 0, width, height);
  const c = correctionContext();
  const previewFrame = correction.draft?.frame ?? c.frame;
  const index = checkpointAt(previewFrame);
  currentIndex = index;
  ui.time.textContent = `${mediaTime().toFixed(1)} 秒`;
  visibleBoxes = Object.entries(correction.boxes(previewFrame,c)).map(([id,box])=>({id,box}));
  labelHit = null;
  [...ui.checkpoints.children].forEach((button, i) => button.classList.toggle('active', i === index));
  if (!visibleBoxes.length) {
    ui.note.textContent = '此刻暂不显示推荐。隐藏的主体不会出现文字。';
    return;
  }
  ui.note.textContent = correction.draft ? '手动修正模式：移动、缩放或重画选中的主体框。' : chosen && ui.text.value.trim() ?
    '拖动文字或虚线环，可实时调整文字围绕主体的方向。' :
    '蓝色：可选主体；青色：已添加文字；黄色：当前编辑。';
  for (const {id, box} of visibleBoxes) {
    const x = box[0] / session.analysis_width * width;
    const y = box[1] / session.analysis_height * height;
    const w = (box[2] - box[0]) / session.analysis_width * width;
    const h = (box[3] - box[1]) / session.analysis_height * height;
    ctx.strokeStyle = id === chosen ? '#F0E722' : layers.get(id)?.text.trim() ? '#00CBB7' : '#5381EC';
    ctx.lineWidth = id === chosen ? 3 : 2;
    const gap=(session.gaps||[]).find(g=>g.track_id===id&&g.mode==='interpolate'&&previewFrame>g.start_frame&&previewFrame<g.end_frame);
    if(gap)ctx.setLineDash([5,4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    ctx.font = '700 13px sans-serif';
    ctx.fillStyle = id === chosen ? '#F0E722' : layers.get(id)?.text.trim() ? '#00CBB7' : '#5381EC';
    ctx.fillText(id+(gap?' · 补齐':''), Math.max(4,x), Math.max(16,y-5));
  }
  for(const {id,layer} of included()){
    const selected=visibleBoxes.find(item=>item.id===id);
    if(!selected||!ready(layer))continue;
    const panelBitmap=layer.bitmap,panelInfo=layer.info,angle=layer.angle;
    const box = selected.box;
    const ow = panelInfo.output_width, oh = panelInfo.output_height;
    // Position in export-pixel coordinates, then map to preview CSS pixels.
    const scaleX = ow / session.analysis_width, scaleY = oh / session.analysis_height;
    const sx = width / ow, sy = height / oh;
    const cx0 = ((box[0] + box[2]) / 2) * scaleX;
    const cy0 = ((box[1] + box[3]) / 2) * scaleY;
    const bw = (box[2] - box[0]) * scaleX;
    const bh = (box[3] - box[1]) * scaleY;
    const pw = panelInfo.panel_width, ph = panelInfo.panel_height;
    const r = Math.max(bw, bh) / 2 + Math.hypot(pw, ph) / 2 + Math.max(8, Math.min(ow, oh) * .015);
    const radians = angle * Math.PI / 180;
    const hx = cx0 + Math.cos(radians)*r, hy = cy0 + Math.sin(radians)*r;
    const left = Math.max(8, Math.min(ow - pw - 8, Math.round(hx - pw/2))) * sx;
    const top = Math.max(8, Math.min(oh - ph - 8, Math.round(hy - ph/2))) * sy;
    const cx=cx0*sx,cy=cy0*sy,radius=r*sx;
    if(id===chosen&&!correction.draft){
    ctx.save();
    ctx.strokeStyle = '#F0E722'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 6]);
    ctx.beginPath(); ctx.ellipse(cx, cy, radius, r*sy, 0, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#F0E722';
    ctx.beginPath(); ctx.arc(hx*sx, hy*sy, 5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    }
    ctx.drawImage(panelBitmap,left,top,pw*sx,ph*sy);
    if(id===chosen&&!correction.draft)labelHit = {left,top,width:pw*sx,height:ph*sy,cx,cy,radius};
  }
  correction.paint(ctx,width,height,c);
}

function canvasPoint(event) {
  const bounds = ui.canvas.getBoundingClientRect();
  return {x:event.clientX - bounds.left, y:event.clientY - bounds.top, bounds};
}
function isAngleHandle(point) {
  if (!labelHit) return false;
  const hit = labelHit;
  const insideLabel = point.x >= hit.left - 10 && point.x <= hit.left + hit.width + 10 &&
    point.y >= hit.top - 10 && point.y <= hit.top + hit.height + 10;
  const distance = Math.hypot(point.x - hit.cx, point.y - hit.cy);
  return insideLabel || Math.abs(distance - hit.radius) < 16;
}
function angleFromPointer(event) {
  const point = canvasPoint(event);
  setAngle(Math.atan2(point.y - labelHit.cy, point.x - labelHit.cx) * 180 / Math.PI);
}
ui.canvas.addEventListener('pointerdown', event => {
  if (correction.draft || !isAngleHandle(canvasPoint(event))) return;
  draggingAngle = true; ignoreCanvasClick = true;
  ui.canvas.setPointerCapture(event.pointerId);
  angleFromPointer(event);
  event.preventDefault();
});
ui.canvas.addEventListener('pointermove', event => {
  if (draggingAngle && labelHit) angleFromPointer(event);
  else if (draggingAngle) draggingAngle = false;
  else ui.canvas.style.cursor = isAngleHandle(canvasPoint(event)) ? 'grab' : 'crosshair';
});
ui.canvas.addEventListener('pointerup', event => {
  if (!draggingAngle) return;
  draggingAngle = false;
  if (ui.canvas.hasPointerCapture(event.pointerId)) ui.canvas.releasePointerCapture(event.pointerId);
});
ui.canvas.addEventListener('pointercancel', () => {draggingAngle = false;});
ui.canvas.addEventListener('click', event => {
  if (ignoreCanvasClick) {ignoreCanvasClick = false; return;}
  if (!session || correction.draft) return;
  const bounds = ui.canvas.getBoundingClientRect();
  const x = (event.clientX-bounds.left)/bounds.width*session.analysis_width;
  const y = (event.clientY-bounds.top)/bounds.height*session.analysis_height;
  const hits = visibleBoxes.filter(item => x >= item.box[0] && x <= item.box[2] && y >= item.box[1] && y <= item.box[3]);
  hits.sort((a,b) => (a.box[2]-a.box[0])*(a.box[3]-a.box[1]) - (b.box[2]-b.box[0])*(b.box[3]-b.box[1]));
  if (hits.length) choose(hits[0].id);
});
function clock(seconds) {const whole=Math.floor(seconds||0);return `${Math.floor(whole/60)}:${String(whole%60).padStart(2,'0')}`;}
ui.play.addEventListener('click', async () => {
  if (isMov()) {
    if (movPlaying) {movPlaying = false; ui.play.textContent = '播放 ▶';}
    else {
      if (movTime >= mediaDuration()) seek(0);
      movPlaying = true; movStartTime = movTime; movStartMs = performance.now();
      ui.play.textContent = '暂停 Ⅱ'; requestAnimationFrame(movTick);
    }
    return;
  }
  if (ui.video.paused) {
    try {await ui.video.play();}
    catch(error) {ui.note.textContent = `此浏览器无法播放该 MP4：${error.message}`;}
  } else ui.video.pause();
});
ui.scrubber.addEventListener('input', () => seek(Number(ui.scrubber.value)));
ui.video.addEventListener('loadedmetadata', () => {
  ui.scrubber.max=String(ui.video.duration||0);
  ui.duration.textContent=`0:00 / ${clock(ui.video.duration)}`;
  draw();
});
function videoTick() {
  if (isMov() || ui.video.paused) return;
  syncPlayback(); requestAnimationFrame(videoTick);
}
ui.video.addEventListener('play',()=>{ui.play.textContent='暂停 Ⅱ';requestAnimationFrame(videoTick);});
ui.video.addEventListener('pause',()=>{ui.play.textContent='播放 ▶';draw();});
ui.video.addEventListener('seeking',()=>correction.sync());
ui.video.addEventListener('loadeddata',draw);
ui.video.addEventListener('timeupdate', () => {
  if (!isMov()) syncPlayback();
});
ui.video.addEventListener('seeked', draw);
window.addEventListener('resize', draw);

ui.quality.addEventListener('change',editChanged);
ui.export.addEventListener('click', async () => {
  if(ui.export.disabled)return;
  const owner=session, revision=editRevision, repairPlan=cloned(session.repair_plan);
  const snapshot=included().map(({id,layer})=>({track_id:id,text:layer.text.trim(),angle:layer.angle,style:{...layer.style},keyframes:correction.exportFor(id)}));
  exportBusy=true;updateExportButton();ui.download.classList.add('hidden');
  try {
    const start=await json('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:owner.id,layers:snapshot,repair_plan:repairPlan,export_quality:ui.quality.value})});
    while(true){
      const job=await json(`/api/status/${start.job_id}`);
      if(job.state==='error')throw new Error(job.error||'导出失败');
      if(job.state==='done'){
        if(session===owner){
          ui.exportStatus.textContent=`导出完成：${job.result.width}×${job.result.height} · ${job.result.track_count} 个主体 · ${job.result.labeled_frames} 帧带文字 · ${job.result.manual_keyframes||0} 个修正关键帧。`;
          ui.download.href=job.download_url;
          if(revision===editRevision)ui.download.classList.remove('hidden');
          else ui.exportStatus.textContent+=' 编辑内容已变化，请重新导出。';
        }
        break;
      }
      if(session===owner)ui.exportStatus.textContent=job.state==='queued'?'等待导出…':`正在导出 ${Math.round((job.progress||0)*100)}%…`;
      await wait(850);
    }
  }catch(error){if(session===owner)ui.exportStatus.textContent=`导出失败：${error.message}`;}
  finally{exportBusy=false;updateExportButton();}
});

async function restoreSession() {
  const id = demoId || new URLSearchParams(location.search).get('session');
  if (!id) return;
  try {
    session = await json(`/api/session/${id}`);
    await showSession();
    if (!demoId) status(`已恢复上次分析：${session.name}`);
  } catch {
    if (demoId) ui.detailDescription.textContent = '案例暂时无法加载，请返回案例列表。';
  }
}
async function loadEngineAvailability() {
  try {
    const health = await json('/api/health');
    const ready = !!health.experimental_v41_ready;
    v41Available=ready;updateFileAdvice();
    ui.engine.querySelector('option[value="v41"]').disabled = !ready;
    ui.versionNote.textContent = ready ?
      '实验版 v41 可能处理较慢；仅当前分析使用，基础版仍为默认。' :
      '实验版所需的本机模型文件不齐全，暂时只能使用基础版。';
  } catch {
    v41Available=false;updateFileAdvice();
    ui.versionNote.textContent = '暂时无法检查实验版，基础版仍可使用。';
  }
}
async function loadDemos() {
  try {
    const demos = await json('/api/demos');
    if (!demos.length && !demoId) {
      ui.demos.closest('.demo-section')?.classList.add('hidden');
      return;
    }
    if (demoId) {
      const demo = demos.find(item => item.session_id === demoId);
      if (demo) {
        ui.detailTitle.textContent = demo.title;
        ui.detailCategory.textContent = demo.category;
        ui.detailDescription.textContent = demo.description;
        document.title = `${demo.title} · 视频主体跟随`;
      }
      return;
    }
    for (const demo of demos) {
      const button = document.createElement('a'); button.className = 'demo-card';
      button.href = `/demo/${demo.session_id}`;
      const thumb = document.createElement('img'); thumb.src = `/api/demo-thumb/${demo.session_id}`;
      thumb.alt = `${demo.title} 预览画面`; thumb.loading = 'lazy';
      const body = document.createElement('span'); body.className = 'demo-card-body';
      const title = document.createElement('strong'); title.textContent = demo.title;
      const kind = document.createElement('small'); kind.textContent = demo.category;
      const description = document.createElement('span'); description.className = 'description';
      description.textContent = demo.description;
      body.append(title,kind,description); button.append(thumb,body);
      ui.demos.append(button);
    }
  } catch(error) {status(`演示列表暂时不可用：${error.message}`);}
}
restoreSession();
loadDemos();
loadEngineAvailability();
