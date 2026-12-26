const $ = id => document.getElementById(id)
const screenEl = $('screen'), overlay = $('overlay'), file = $('file')
const tabs = [...document.querySelectorAll('nav button')]
let mode = 0, version = 0, url, stream, timer, active = false
const say = text => $('message').textContent = text
const show = (id, visible) => $(id).hidden = !visible
function stats(fps, ms) {
  $('fps').textContent = fps == null ? '—' : Number(fps).toFixed(1)
  $('ms').textContent = ms == null ? '—' : Number(ms).toFixed(1)+' ms'
}
async function api(path, options) {
  let r
  try { r = await fetch(path, options) }
  catch { throw Error('Server offline. Start FastAPI.') }
  if (!r.ok) {
    const data = await r.json().catch(()=>({}))
    throw Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Check the file and settings.')
  }
  return path === '/video' ? r : r.json()
}
function send(path, blob, index=0) {
  const form = new FormData()
  form.append('file', blob)
  form.append('threshold', $('threshold').value)
  form.append('frame_skip', $('skip').value)
  form.append('frame_index', index)
  return api(path,{method:'POST',body:form})
}
function draw(data) {
  overlay.width = data.width
  overlay.height = data.height
  const pen = overlay.getContext('2d')
  const size = Math.max(12, Math.round(data.width/42))
  pen.font = 'bold '+size+'px sans-serif'
  pen.lineWidth = Math.max(2,size/7)
  $('details').replaceChildren()
  for (const f of data.faces) {
    const [x,y,w,h] = f.box
    const color = f.name === 'Unknown' ? '#B85C38' : '#1F4E3D'
    pen.fillStyle = pen.strokeStyle = color
    pen.strokeRect(x,y,w,h)
    const label = f.name + (f.similarity == null ? '' : ' '+f.similarity.toFixed(4))
    const width = Math.min(data.width,pen.measureText(label).width+12)
    const left = Math.min(x,data.width-width), top = Math.max(0,y-size*1.5)
    pen.fillRect(left,top,width,size*1.5)
    pen.fillStyle = 'white'
    pen.fillText(label,left+5,top+size*1.1,width-10)
    if (mode === 0) {
      const row = document.createElement('div')
      row.className = 'entry'
      row.textContent = f.name + (f.distance == null ? '' : ' · Cosine '+f.similarity.toFixed(4)+' · Distance '+f.distance.toFixed(4))
      $('details').append(row)
    }
  }
  say(data.faces.length ? '' : 'No face found.')
}
function stop() {
  active = false
  version++
  stream?.getTracks().forEach(track=>track.stop())
  stream = null
  screenEl.pause()
  screenEl.srcObject = null
  screenEl.removeAttribute('src')
  screenEl.load()
  URL.revokeObjectURL(url)
  overlay.width = 0
  $('camera').textContent = 'Start camera'
}
function select(i) {
  clearTimeout(timer)
  stop()
  mode = i
  tabs.forEach((t,k)=>t.setAttribute('aria-pressed',k===i))
  file.value = ''
  file.accept = i===1 ? 'video/*' : 'image/jpeg,image/png,image/webp'
  $('prompt').textContent = i===1 ? 'Drop a video' : 'Drop an image'
  $('formats').textContent = i===1 ? 'MP4 · WebM' : 'JPG · PNG · WebP'
  $('details').replaceChildren()
  $('process').disabled = false
  say('')
  stats()
  for(const id of ['stage','still','screen','replace','download','process']) show(id,false)
  show('studio',i!==3)
  show('people',i===3)
  show('drop',i<2)
  show('skips',i>0)
  show('camera',i===2)
  show('overlay',i!==1)
  if(i===2) {
    show('stage',true)
    show('screen',true)
    screenEl.controls = false
  }
  if(i===3) listPeople().catch(e=>say(e.message))
}
tabs.forEach((t,i)=>t.onclick=()=>select(i))
$('replace').onclick=()=>file.click()
async function processFile() {
  const chosen = file.files[0]
  if(!chosen || mode>1) return
  const id = ++version
  say('Processing…')
  show("download",false)
  show("stage",false)
  show("drop",true)
  $("details").replaceChildren()
  stats()
  $('process').disabled = true
  try {
    const r = await send(mode===0?'/image':'/video',chosen)
    if(id!==version) return
    URL.revokeObjectURL(url)
    if(mode===0) {
      url = URL.createObjectURL(chosen)
      $('still').src = url
      draw(r)
      stats(r.fps,r.latency_ms)
    } else {
      const blob = await r.blob()
      if(id!==version) return
      url = URL.createObjectURL(blob)
      screenEl.controls = true
      screenEl.src = $('download').href = url
      show('download',true)
      stats(r.headers.get('X-FPS'),r.headers.get('X-Latency-Ms'))
      say(+r.headers.get('X-Hits') ? '' : 'No face found.')
    }
    show('stage',true)
    show('still',mode===0)
    show('screen',mode===1)
    show('drop',false)
    show('replace',true)
  } catch(e) { if(id===version) { show("replace",false); say(e.message) } }
  finally { if(id===version) $('process').disabled=false }
}
file.onchange=()=>{
  if(!file.files.length) return
  if(mode===0) return processFile()
  show('process',true)
  processFile()
}
function setting() {
  $('value').textContent = Number($('threshold').value).toFixed(4)
  clearTimeout(timer)
  if(mode===0 && file.files.length) timer=setTimeout(processFile,200)
  if(mode===1 && file.files.length) say('Process video to apply changes.')
}
$('threshold').oninput=setting
$('skip').onchange=setting
$('reset').onclick=()=>{ $('threshold').value=$('threshold').defaultValue;setting() }
$('process').onclick=processFile

async function start() {
  if(active) return select(2)
  active = true
  const id = ++version
  $('camera').textContent='Stop'
  say('')
  try {
    const camera = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false})
    if(id!==version) { camera.getTracks().forEach(t=>t.stop()); return }
    stream = screenEl.srcObject = camera
    await screenEl.play()
  } catch {
    if(id===version) { select(2);say('Camera blocked or unavailable. Allow camera access.') }
    return
  }
  const frame=document.createElement('canvas')
  frame.width=screenEl.videoWidth
  frame.height=screenEl.videoHeight
  let index=0, busy=false, last=performance.now(), completed=0, fps=0, previous=-1
  async function tick() {
    if(id!==version) return
    if(screenEl.requestVideoFrameCallback) screenEl.requestVideoFrameCallback(tick)
    else requestAnimationFrame(tick)
    if(previous===screenEl.currentTime) return
    previous=screenEl.currentTime
    const n=index++
    if(n % Number($('skip').value) || busy) return
    busy=true
    const begin=performance.now()
    try {
      frame.getContext('2d').drawImage(screenEl,0,0)
      const blob=await new Promise(resolve=>frame.toBlob(resolve,'image/jpeg',.9))
      if(id!==version) return
      const data=await send('/webcam',blob,n)
      if(id!==version || data.reuse) return
      draw(data)
      completed++
      const now=performance.now()
      if(now-last>=750) { fps=completed*1000/(now-last);last=now;completed=0 }
      stats(fps,now-begin)
    } catch(e) { if(id===version) { select(2);say(e.message) } }
    finally { busy=false }
  }
  tick()
}
$('camera').onclick=start
window.addEventListener('pagehide',stop)
async function listPeople() {
  const people=await api('/gallery')
  $('list').textContent=people.length?'':'No enrolments'
  for(const person of people) {
    const row=document.createElement('div'), btn=document.createElement('button')
    row.className='entry'
    row.textContent=person.name+(person.photos?' · '+person.photos:'')
    btn.textContent='Remove'
    btn.className='remove'
    btn.onclick=async()=>{
      if(!confirm('Remove '+person.name+'?')) return
      try { await api('/gallery/'+encodeURIComponent(person.name),{method:'DELETE'});await listPeople();say('') }
      catch(e) { say(e.message) }
    }
    row.append(btn)
    $('list').append(row)
  }
}
const form=$('form')
form.elements.files.onchange=()=> $('count').textContent=form.elements.files.files.length+' photos'
form.onsubmit=async e=>{
  e.preventDefault()
  try {
    const p=await api('/enrol',{method:'POST',body:new FormData(form)})
    form.reset()
    $('count').textContent='2–10 photos'
    say(p.name+' enrolled.')
    await listPeople()
  } catch(e) { say(e.message) }
}
api('/health').then(h=>{
  $('health').textContent=h.ok?(h.legacy?'Read-only':'Online'):'Unavailable'
  if(!h.ok) say(h.error)
  $('threshold').defaultValue=h.threshold
}).catch(e=>{ $('health').textContent='Offline';say(e.message) })
