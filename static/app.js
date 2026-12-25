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
let movTime = 0, movPlaying = false, movStartTime = 0, movStartMs = 0, shownFrame = -1;
let angle = 270, labelHit = null, draggingAngle = false, ignoreCanvasClick = false;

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
    Math.floor(movTime * session.fps / stride) * stride;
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
  session = null; chosen = null;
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
  chosen = track;
  ui.selection.textContent = `已选 ${track} · 文字会跟随它的可见轨迹`;
  for (const item of ui.tracks.querySelectorAll('.track')) {
    item.classList.toggle('selected', item.dataset.id === track);
  }
  const first = session.timeline.find(row => row.boxes[track]);
  if (first && !visibleBoxes.some(item => item.id === track)) seek(first.time);
  ui.download.classList.add('hidden');
  updateExportButton();
  draw();
}

function showSession() {
  localStorage.setItem('video_follow_last_session', session.id);
  chosen = null; visibleBoxes = [];
  ui.text.value = ''; ui.demoText.value = '';
  ui.text.disabled = !!demoId && !session.tracks.length;
  ui.angle.disabled = !!demoId && !session.tracks.length;
  ui.demoLiveInput.classList.toggle('hidden', !demoId || !session.tracks.length);
  ui.selection.textContent = '尚未选择主体';
  ui.download.classList.add('hidden');
  ui.resultVersion.textContent = session.analysis_version === 'v41' ?
    '当前结果来自实验版 v41；推荐框仍可能漏选、重复或跟错对象。' : '当前结果来自基础版 v17。';
  ui.workspace.classList.remove('hidden');
  ui.video.pause(); movPlaying = false; movTime = 0; shownFrame = -1;
  ui.video.onerror = () => {
    if (!isMov()) ui.note.textContent = '此浏览器无法播放该视频预览；分析结果仍可在右侧选择并导出。';
  };
  ui.image.classList.toggle('hidden', !isMov());
  ui.video.classList.toggle('hidden', isMov());
  if (isMov()) {
    ui.video.removeAttribute('src'); ui.video.load();
    ui.image.onload = draw;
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
    button.append(title, detail);
    button.addEventListener('click', () => choose(track.id));
    ui.tracks.append(button);
  }
  ui.checkpoints.replaceChildren();
  for (const row of session.timeline) {
    const button = document.createElement('button');
    button.className = `checkpoint ${Object.keys(row.boxes).length ? '' : 'empty'}`;
    button.textContent = `${row.time.toFixed(1)}s`;
    button.title = Object.keys(row.boxes).length ? '点击跳转' : '此时没有显示推荐';
    button.addEventListener('click', () => seek(row.time));
    ui.checkpoints.append(button);
  }
  seek(0);
  if (demoId) {
    if (session.tracks.length) {
      choose(session.tracks[0].id);
      ui.demoPreviewGuide.textContent = '已为你选中主体。在视频上方输入文字，画面会立即预览跟随效果；播放视频或拖动进度条，可以查看文字如何跟随。';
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
  const value = source.value;
  if (source !== ui.text) ui.text.value = value;
  if (source !== ui.demoText) ui.demoText.value = value;
  ui.download.classList.add('hidden');
  updateExportButton(); draw();
}
ui.text.addEventListener('input', () => updateLabel(ui.text));
ui.demoText.addEventListener('input', () => updateLabel(ui.demoText));
function setAngle(value) {
  angle = (Number(value) + 360) % 360;
  ui.angle.value = String(Math.round(angle) % 360);
  ui.angleValue.textContent = `${Math.round(angle) % 360}°`;
  ui.download.classList.add('hidden');
  draw();
}
ui.angle.addEventListener('input', () => setAngle(ui.angle.value));
function updateExportButton() {ui.export.disabled = !session || !chosen || !ui.text.value.trim();}

function checkpointAt(time) {
  if (!session) return -1;
  let result = -1;
  for (let index = 0; index < session.timeline.length; index++) {
    if (session.timeline[index].time > time + .02) break;
    result = index;
  }
  return result;
}

function draw() {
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
  const index = checkpointAt(mediaTime());
  currentIndex = index;
  ui.time.textContent = `${mediaTime().toFixed(1)} 秒`;
  const row = session.timeline[index];
  const next = session.timeline[index + 1];
  const ratio = row && next ? Math.max(0, Math.min(1,
    (mediaTime() - row.time) / Math.max(.001, next.time - row.time))) : 0;
  visibleBoxes = row ? Object.entries(row.boxes).map(([id, box]) => ({
    id, box: next?.boxes[id] ? box.map((value, i) => value + (next.boxes[id][i] - value) * ratio) : box
  })) : [];
  labelHit = null;
  [...ui.checkpoints.children].forEach((button, i) => button.classList.toggle('active', i === index));
  if (!visibleBoxes.length) {
    ui.note.textContent = '此刻暂不显示推荐。隐藏的主体不会出现文字。';
    return;
  }
  ui.note.textContent = chosen && ui.text.value.trim() ?
    '拖动文字或虚线环，可实时调整文字围绕主体的方向。' :
    '青绿色是可选主体，金黄色是当前选择。点击框或右侧列表选择。';
  for (const {id, box} of visibleBoxes) {
    const x = box[0] / session.analysis_width * width;
    const y = box[1] / session.analysis_height * height;
    const w = (box[2] - box[0]) / session.analysis_width * width;
    const h = (box[3] - box[1]) / session.analysis_height * height;
    ctx.strokeStyle = id === chosen ? '#f0c645' : '#5ce0d8';
    ctx.lineWidth = id === chosen ? 3 : 2;
    ctx.strokeRect(x, y, w, h);
    ctx.font = '700 13px sans-serif';
    ctx.fillStyle = id === chosen ? '#f0c645' : '#5ce0d8';
    ctx.fillText(id, Math.max(4,x), Math.max(16,y-5));
  }
  const selected = visibleBoxes.find(item => item.id === chosen);
  if (selected && ui.text.value.trim()) {
    const box = selected.box;
    const cx = ((box[0] + box[2]) / 2) / session.analysis_width * width;
    const cy = ((box[1] + box[3]) / 2) / session.analysis_height * height;
    const bw = (box[2] - box[0]) / session.analysis_width * width;
    const bh = (box[3] - box[1]) / session.analysis_height * height;
    const label = ui.text.value.trim();
    ctx.font = '700 16px sans-serif';
    const pw = Math.min(width - 16, ctx.measureText(label).width + 26), ph = 30;
    const radius = Math.max(bw, bh) / 2 + Math.hypot(pw, ph) / 2 + Math.max(8, Math.min(width, height) * .015);
    const radians = angle * Math.PI / 180;
    const handleX = cx + Math.cos(radians) * radius;
    const handleY = cy + Math.sin(radians) * radius;
    const left = Math.max(8, Math.min(width - pw - 8, handleX - pw / 2));
    const top = Math.max(8, Math.min(height - ph - 8, handleY - ph / 2));
    ctx.save();
    ctx.strokeStyle = '#f0c645cc'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 6]);
    ctx.beginPath(); ctx.arc(cx, cy, radius, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#f0c645';
    ctx.beginPath(); ctx.arc(handleX, handleY, 5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.fillStyle = '#08283cee'; ctx.fillRect(left, top, pw, ph);
    ctx.strokeStyle = '#f0c645'; ctx.lineWidth = 1.5; ctx.strokeRect(left, top, pw, ph);
    ctx.fillStyle = '#fff'; ctx.fillText(label, left + 12, top + 21, pw - 20);
    labelHit = {left,top,width:pw,height:ph,cx,cy,radius};
  }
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
  if (!isAngleHandle(canvasPoint(event))) return;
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
  if (!session) return;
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
ui.video.addEventListener('pause',()=>{ui.play.textContent='播放 ▶';});
ui.video.addEventListener('timeupdate', () => {
  if (!isMov()) syncPlayback();
});
ui.video.addEventListener('seeked', draw);
window.addEventListener('resize', draw);

ui.export.addEventListener('click', async () => {
  if (!session || !chosen) return;
  ui.export.disabled = true;
  ui.download.classList.add('hidden');
  try {
    const start = await json('/api/export', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({session_id:session.id,track_id:chosen,text:ui.text.value.trim(),angle})});
    while (true) {
      const job = await json(`/api/status/${start.job_id}`);
      if (job.state === 'error') throw new Error(job.error || '导出失败');
      if (job.state === 'done') {
        ui.exportStatus.textContent = `导出完成：${job.result.labeled_frames} 帧带文字。`;
        ui.download.href = job.download_url;
        ui.download.classList.remove('hidden');
        break;
      }
      ui.exportStatus.textContent = job.state === 'queued' ? '等待导出…' :
        `正在导出 ${Math.round((job.progress || 0)*100)}%…`;
      await wait(850);
    }
  } catch(error) {
    ui.exportStatus.textContent = `导出失败：${error.message}`;
  } finally { updateExportButton(); }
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
