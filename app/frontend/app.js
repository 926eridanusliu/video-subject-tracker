const $ = id => document.getElementById(id);
const demoId = location.pathname.match(/^\/demo\/([a-f0-9]{12})$/)?.[1] || null;
document.body.classList.toggle('demo-mode', !!demoId);
const ui = {file:$('file'),filename:$('filename'),engine:$('analysis-version'),versionNote:$('version-note'),resultVersion:$('result-version'),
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
    ready:isMov() ? loadedFrame>=0&&loadedFrame===shownFrame :
      ui.video.readyState>=2&&!ui.video.seeking};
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
  changed:()=>{editChanged();updateExportButton();},
  redraw:()=>draw()
});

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
  styleUI.note.textContent=layer?.note||'字号按导出分辨率计算；长文字自动适应画面。';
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

ui.file.addEventListener('change', () => {
  const file = ui.file.files[0];
  ui.filename.textContent = file ? file.name : '尚未选择文件';
  ui.analyze.disabled = !file;
});

ui.analyze.addEventListener('click', async () => {
  const file = ui.file.files[0];
  if (!file) return;
  const version = ui.engine.value;
  if(correction.draft)correction.cancel();
  session = null; chosen = null; clearLayers(); editChanged();
  ui.workspace.classList.add('hidden');
  ui.download.classList.add('hidden');
  ui.analyze.disabled = true;
  try {
    status(`正在接收 ${file.name}，将使用 ${version === 'v41' ? '实验版 v41' : '基础版 v17'}…`);
    const start = await json('/api/upload', {method:'POST', headers:{'Content-Type':'application/octet-stream',
      'X-File-Name':encodeURIComponent(file.name),'X-Analysis-Version':version},body:file});
    while (true) {
      const job = await json(`/api/status/${start.job_id}`);
      if (job.state === 'error') throw new Error(job.error || '分析失败');
      if (job.state === 'done') break;
      status(job.state === 'queued' ? '等待分析…' : job.state === 'preparing_preview' ?
        '分析完成，正在转换 MOV 预览…' : `正在分析，已完成 ${job.checkpoints_seen || 0} 个检查点…`);
      await wait(950);
    }
    session = await json(`/api/session/${start.job_id}`);
    history.replaceState({}, '', `/?session=${session.id}`);
    showSession();
    status(`${session.analysis_version === 'v41' ? '实验版 v41' : '基础版 v17'}分析完成：${session.timeline.length} 个检查点，${session.tracks.length} 条可选轨迹。`);
  } catch(error) {
    status(`无法完成分析：${error.message}`);
  } finally {
    ui.analyze.disabled = false;
  }
});

function choose(track) {
  if(correction.draft||!session?.tracks.some(t=>t.id===track))return;
  chosen=track;
  if(!layers.has(track))layers.set(track,freshLayer());
  syncEditor();
  const first=session.timeline.find(row=>row.boxes[track]);
  if(first&&!visibleBoxes.some(item=>item.id===track))seek(first.time);
  updateExportButton();draw();
}

function showSession() {
  localStorage.setItem('video_follow_last_session', session.id);
  chosen = null; visibleBoxes = []; editChanged();
  clearLayers();syncEditor();
  ui.demoLiveInput.classList.toggle('hidden', !demoId || !session.tracks.length);
  ui.download.classList.add('hidden');
  ui.resultVersion.textContent = session.analysis_version === 'v41' ?
    '当前结果来自实验版 v41；推荐框仍可能漏选、重复或跟错对象。' : session.analysis_version === 'v17' ? '当前结果来自基础版 v17。' : `当前结果来自历史开发版 ${session.analysis_version}；仅供编辑功能演示。`;
  ui.workspace.classList.remove('hidden');
  ui.video.pause(); movPlaying = false; movTime = 0; shownFrame = -1; loadedFrame = -1;
  ui.video.onerror = () => {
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
  ui.tracks.replaceChildren();
  if (!session.tracks.length) {
    const empty = document.createElement('p');
    empty.className = 'muted'; empty.textContent = '这段视频暂时没有可选择的推荐主体。';
    ui.tracks.append(empty);
  }
  for (const track of session.tracks) {
    const button = document.createElement('button');
    button.className = 'track'; button.dataset.id = track.id;
    const title = document.createElement('strong'); title.textContent = `主体 ${track.id}`;
    const detail = document.createElement('span');
    detail.textContent = `${track.first_time.toFixed(1)} 秒首次出现 · ${track.points} 个可见检查点`;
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
  correction.configure("local-"+session.id);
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
  ui.export.disabled=exportBusy||!!correction.draft||!session||!list.length||!list.every(x=>ready(x.layer));
  ui.export.textContent=list.length?`导出 ${list.length} 个主体的跟随视频`:'导出跟随视频';
  $('remove-label').disabled=!active()?.text||!!correction.draft;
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
    ctx.strokeRect(x, y, w, h);
    ctx.font = '700 13px sans-serif';
    ctx.fillStyle = id === chosen ? '#F0E722' : layers.get(id)?.text.trim() ? '#00CBB7' : '#5381EC';
    ctx.fillText(id, Math.max(4,x), Math.max(16,y-5));
  }
  for(const {id,layer} of included()){
    const selected=visibleBoxes.find(item=>item.id===id);
    if(!selected||!ready(layer))continue;
    const panelBitmap=layer.bitmap,panelInfo=layer.info,angle=layer.angle;
    const box = selected.box;
    const ow = panelInfo.output_width, oh = panelInfo.output_height;
    // Position in export-pixel coordinates, then map to preview CSS pixels.
    const scale = ow / session.analysis_width;
    const sx = width / ow, sy = height / oh;
    const cx0 = ((box[0] + box[2]) / 2) * scale;
    const cy0 = ((box[1] + box[3]) / 2) * scale;
    const bw = (box[2] - box[0]) * scale;
    const bh = (box[3] - box[1]) * scale;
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

ui.export.addEventListener('click', async () => {
  if(ui.export.disabled)return;
  const owner=session, revision=editRevision;
  const snapshot=included().map(({id,layer})=>({track_id:id,text:layer.text.trim(),angle:layer.angle,style:{...layer.style},keyframes:correction.exportFor(id)}));
  exportBusy=true;updateExportButton();ui.download.classList.add('hidden');
  try {
    const start=await json('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:owner.id,layers:snapshot})});
    while(true){
      const job=await json(`/api/status/${start.job_id}`);
      if(job.state==='error')throw new Error(job.error||'导出失败');
      if(job.state==='done'){
        if(session===owner){
          ui.exportStatus.textContent=`导出完成：${job.result.track_count} 个主体 · ${job.result.labeled_frames} 帧带文字 · ${job.result.manual_keyframes||0} 个修正关键帧。`;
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
    showSession();
    if (!demoId) status(`已恢复上次分析：${session.name}`);
  } catch {
    if (demoId) ui.detailDescription.textContent = '案例暂时无法加载，请返回案例列表。';
  }
}
async function loadEngineAvailability() {
  try {
    const health = await json('/api/health');
    const ready = !!health.experimental_v41_ready;
    ui.engine.querySelector('option[value="v41"]').disabled = !ready;
    ui.versionNote.textContent = ready ?
      '实验版 v41 可能处理较慢；仅当前分析使用，基础版仍为默认。' :
      '实验版所需的本机模型文件不齐全，暂时只能使用基础版。';
  } catch {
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
