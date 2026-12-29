/* Node state-machine regression for the real app.js event handlers.
   A small DOM/fetch test double is used so tests do not require a browser.
   Python supplies the same resolver output as the real backend. */
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const payload=JSON.parse(fs.readFileSync(0,'utf8')),root=process.argv[2];
class Element {
  constructor(tag='div'){
    this.tagName=tag;this.children=[];this.dataset={};this.style={};this.listeners={};
    this._value='';this.textContent='';this.className='';this.disabled=false;this.hidden=false;this.checked=false;
    this.classList={add(){},remove(){},toggle(){}};
    this.currentTime=0;this.readyState=2;this.videoWidth=0;this.naturalWidth=0;this.paused=true;
  }
  get value(){return this._value;} set value(v){this._value=String(v);}
  get options(){return this.children;}
  set selectedIndex(i){this.value=this.children[i]?.value||'';}
  get selectedIndex(){return this.children.findIndex(x=>x.value===this.value);}
  replaceChildren(...children){this.children=children;this._value=children[0]?.value||'';}
  append(...children){this.children.push(...children);}
  querySelectorAll(sel){
    const found=[];
    for(const c of this.children){
      if(sel==='.track'&&c.className?.split(' ').includes('track')||sel==='button'&&c.tagName==='button')found.push(c);
      if(c.querySelectorAll)found.push(...c.querySelectorAll(sel));
    }
    return found;
  }
  querySelector(sel){
    const existing=this.children.find(c=>sel.startsWith('.')&&c.className?.split(' ').includes(sel.slice(1)));
    if(existing)return existing;
    this._selectors??=new Map();
    if(!this._selectors.has(sel))this._selectors.set(sel,new Element('button'));
    return this._selectors.get(sel);
  }
  addEventListener(name,fn){(this.listeners[name]??=[]).push(fn);}
  fire(name){for(const fn of this.listeners[name]||[])fn({target:this});}
  closest(){return this;} removeAttribute(){} setAttribute(){}
  pause(){this.paused=true;} load(){}
}
class Option extends Element {constructor(label,value){super('option');this.textContent=label;this.value=value;}}
const dom=new Map(),storage=new Map();
global.document={body:new Element(),getElementById(id){
  if(!dom.has(id))dom.set(id,new Element());return dom.get(id);
},createElement:tag=>new Element(tag),querySelector:()=>new Element()};
global.Option=Option;
document.getElementById('export-quality').append(new Option('standard','standard'),new Option('original','original'));
global.window=global;global.addEventListener=()=>{};
global.location={pathname:'/',search:''};
global.history={replaceState(){}};
global.localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)};
global.confirm=()=>true;
global.Image=class{async decode(){}};
global.fetch=async(url,options)=>{
  let data=[];
  if(url==='/api/health')data={experimental_v41_ready:false};
  else if(url==='/api/label-panel')data={png:'',output_width:200,output_height:100,panel_width:10,panel_height:10};
  else if(url==='/api/track-repair'){
    const p=JSON.parse(options.body).repair_plan;
    data=payload.cases.find(c=>JSON.stringify(c.plan)===JSON.stringify(p))?.data;
    if(!data)return {ok:false,status:400,json:async()=>({error:'Unknown test plan'})};
  }
  return {ok:true,status:200,json:async()=>data};
};
vm.runInThisContext(fs.readFileSync(path.join(root,'app/frontend/corrections.js'),'utf8'));
vm.runInThisContext(fs.readFileSync(path.join(root,'app/frontend/app.js'),'utf8'));
const run=code=>vm.runInThisContext(code);
const repair=async()=>{
  for(let i=0;i<100&&run('repairBusy');i++)await new Promise(resolve=>setTimeout(resolve,5));
  assert.equal(run('repairBusy'),false);
};
const check=code=>assert.ok(run(code),code);
(async()=>{
  global.testSession=JSON.parse(JSON.stringify(payload.session));
  await run('session=testSession;showSession()');
  check('isHighResolution(3840,2160)&&isHighResolution(2160,3840)&&!isHighResolution(1080,1920)');
  run(`v41Available=true;fileDimensions={width:3840,height:2160};updateFileAdvice();ui.useRecommendedMode.fire('click')`);
  check("ui.engine.value==='v41'&&ui.mode.value==='original'&&ui.performance.value==='fast'&&!ui.performance.disabled");
  run(`choose('T002'); active().text='Second';active().style.text_color='#ee8844';
         choose('T003');active().text='Other';
         choose('T001');active().text='Primary';active().style.font_size=44;
         correction.edits.T001=[{frame:5,box:[12,21,32,52]}];correction.persist()`);
  run(`repairUI.target.value='T002';repairUI.target.fire('change');repairUI.confirm.checked=true;repairUI.confirm.fire('change')`);
  check("repairUI.target.options.find(o=>o.value==='T003').disabled");
  check("!repairUI.merge.disabled");
  run("repairUI.merge.fire('click')");await repair();
  check("session.tracks.length===2 && session.tracks.some(t=>t.id==='T001'&&t.members.includes('T002'))");
  check("active().text==='Primary' && active().style.font_size===44 && !layers.has('T002')");
  check("correction.exportFor('T001').length===1 && correction.exportFor('T001')[0].frame===5");
  check("correction.box('T001',20,correctionContext())===null");
  check("correction.box('T003',20,correctionContext())!==null");
  check("correction.box('T001',30,correctionContext())!==null");
  check("!repairUI.fill.disabled");
  run("repairUI.fill.fire('click')");await repair();
  check("currentGap().mode==='interpolate'");
  check("correction.box('T001',20,correctionContext())!==null");
  // A manually corrected generated frame blocks reverting to hide until resolved.
  run("correction.edits.T001.push({frame:20,box:[25,35,45,65]});correction.persist();repairUI.hide.fire('click')");
  await repair();
  check("repairUI.status.textContent.includes('已有修正关键帧')");
  check("currentGap().mode==='interpolate'");
  run("choose('T003');active().text='Other updated';choose('T001');repairUI.undo.fire('click')");
  check("currentGap().mode==='hide' && correction.exportFor('T001').length===1");
  run("repairUI.undo.fire('click')");
  check("session.tracks.length===3&&layers.get('T002').text==='Second'&&layers.get('T002').style.text_color==='#ee8844'");
  check("layers.get('T003').text==='Other updated'&&!hasRepair()");
  // Save a new repair, load the original session again and restore repair state.
  run("repairUI.target.value='T002';repairUI.target.fire('change');repairUI.confirm.checked=true;repairUI.confirm.fire('change');repairUI.merge.fire('click')");
  await repair();
  run("repairUI.fill.fire('click')");await repair();
  check("hasRepair() && currentGap().mode==='interpolate'");
  global.testSession=JSON.parse(JSON.stringify(payload.session));
  await run("session=testSession;showSession()");
  run("choose('T001')");
  check("session.tracks.length===2 && currentGap().mode==='interpolate' && correction.exportFor('T001').length===1");
  run("repairUI.reset.fire('click')");
  check("session.tracks.length===3&&!hasRepair()&&correction.exportFor('T001').length===1");
  // Split one real checkpoint from a source, without copying its label.
  run(`choose('T002');active().text='Second distinct';active().style.font_size=36;
       correction.edits.T002=[{frame:30,box:[41,51,61,81]},{frame:40,box:[42,52,62,82]}];correction.persist();
       repairUI.start.value='30';repairUI.start.fire('change');repairUI.end.value='30';repairUI.end.fire('change')`);
  check("repairUI.segmentTarget.options.find(o=>o.value==='T003').disabled");
  run("repairUI.segmentTarget.value='new';repairUI.segmentTarget.fire('change');repairUI.segmentConfirm.checked=true;repairUI.segmentConfirm.fire('change')");
  check("!repairUI.segmentApply.disabled");
  run("repairUI.segmentApply.fire('click')");await repair();
  check("chosen==='S001' && session.tracks.length===4 && active().text==='' && layers.get('T002').text==='Second distinct'");
  check("correction.exportFor('S001')[0].frame===30 && correction.exportFor('T002')[0].frame===40 && correction.exportFor('T002').length===1");
  run("active().text='Fragment';choose('T001');active().text='Primary retained';active().style.font_size=46;choose('S001')");
  run("repairUI.start.value='30';repairUI.start.fire('change');repairUI.end.value='30';repairUI.end.fire('change')");
  check("repairUI.segmentTarget.options.find(o=>o.value==='new').disabled");
  run("repairUI.segmentTarget.value='T001';repairUI.segmentTarget.fire('change');repairUI.segmentConfirm.checked=true;repairUI.segmentConfirm.fire('change');repairUI.segmentApply.fire('click')");
  await repair();
  check("chosen==='T001' && active().text==='Primary retained' && active().style.font_size===46 && !layers.has('S001')");
  check("correction.exportFor('T001').length===2 && correction.exportFor('T001')[1].frame===30");
  check("layers.get('T002').text==='Second distinct' && correction.exportFor('T002')[0].frame===40");
  run("repairUI.undo.fire('click')");
  check("chosen==='S001' && active().text==='Fragment' && correction.exportFor('S001')[0].frame===30");
  run("repairUI.undo.fire('click')");
  check("chosen==='T002' && session.tracks.length===3 && !layers.has('S001') && correction.exportFor('T002').length===2");
  check("layers.get('T001').text==='Primary retained'");
  // Reload a saved segment plan: keyframes recover, transient text styles do not.
  run("repairUI.start.value='30';repairUI.start.fire('change');repairUI.end.value='30';repairUI.end.fire('change');repairUI.segmentTarget.value='new';repairUI.segmentTarget.fire('change');repairUI.segmentConfirm.checked=true;repairUI.segmentConfirm.fire('change');repairUI.segmentApply.fire('click')");
  await repair();
  global.testSession=JSON.parse(JSON.stringify(payload.session));
  await run("session=testSession;showSession()");
  check("hasRepair() && session.tracks.some(t=>t.id==='S001') && correction.exportFor('S001')[0].frame===30");
  run("choose('S001');repairUI.reset.fire('click')");
  check("!hasRepair() && session.tracks.length===3 && !layers.has('S001') && correction.exportFor('T002').length===2");
  console.log('Track repair UI state: merge, style/keyframe retention, hide/fill, conflict, undo, reload, reset, split and segment reconnect passed.');
})().catch(e=>{console.error(e);process.exitCode=1;});
