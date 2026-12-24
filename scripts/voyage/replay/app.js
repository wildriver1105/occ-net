'use strict';
const $=id=>document.getElementById(id);
const get=async path=>{
  const res=await fetch(path);
  if(!res.ok)throw Error(path+' · '+res.status);
  const result=await res.json();
  if(path==='/session.json'&&result.review)result.review.onlineMap=res.headers.get('X-Replay-Map')==='OpenSeaMap';
  return result;
};
const kst=t=>new Date((t+9*3600)*1000).toISOString().slice(11,19);
const duration=s=>new Date(Math.max(0,s)*1000).toISOString().slice(11,19);
const num=(v,d=1)=>Number.isFinite(v)?v.toFixed(d):'—';
const video=$('video');
const fc=features=>({type:'FeatureCollection',features});
const point=(coordinates,properties={})=>({type:'Feature',geometry:{type:'Point',coordinates},properties});
const line=(coordinates,properties={})=>({type:'Feature',geometry:{type:'LineString',coordinates},properties});
const shipXY=p=>[p[2],p[1]];
const prior=(array,t,key=p=>p[0])=>{
  let lo=0,hi=array.length;
  while(lo<hi){let mid=(lo+hi)>>1;if(key(array[mid])<=t)lo=mid+1;else hi=mid}
  return lo-1;
};
function button(container,text,onclick){
  const b=document.createElement('button');
  b.textContent=text;b.onclick=onclick;$(container).append(b);return b;
}
let data,gps,meters,ais,echoes,coast,points,peak,overlap;
let now=0,playing=false,speed=1,clip=-1,anchor=0,lastDraw=0;
const which=t=>data.clips.findIndex(c=>c.start<=t&&t<c.end);
const percent=t=>(t-data.start)/(data.end-data.start)*100+'%';
function playLabel(){
  $('play').textContent=playing?'Ⅱ 일시정지':'▶ 재생';
}
function playVideo(){
  const current=clip;
  video.playbackRate=speed;
  video.play().catch(e=>{
    if(current!==clip||e.name==='AbortError')return;
    playing=false;playLabel();
    if(e.name!=='NotAllowedError')error('영상 재생 실패 · '+e.message);
  });
}
function setPlaying(flag){
  if(flag&&now>=data.end-.005)seek(data.start);
  playing=flag;anchor=performance.now();playLabel();
  if(playing&&clip>=0)playVideo();else video.pause();
}
function seek(t){
  now=Math.max(data.start,Math.min(t,data.end));
  const index=which(now),changed=index!==clip;
  invalidateVision();
  clip=index;
  if(clip>=0){
    const c=data.clips[clip];
    if(changed){
      video.src='/clip/'+clip+'.mp4';
      video.load();
    }
    video.currentTime=now-c.start;
    if(playing)playVideo();
  }else video.pause();
  anchor=performance.now();
  draw();
}
function nextClip(){
  return data.clips.find(c=>c.start>now);
}
function loop(time){
  if(playing){
    if(clip>=0){
      const c=data.clips[clip];
      if(!video.seeking&&video.readyState>=2){
        now=c.start+video.currentTime;
        if(video.ended||now>=c.end)seek(c.end);
      }
    }else if($('skip').checked&&nextClip()){
      seek(nextClip().start);
    }else{
      const t=Math.min(data.end,now+Math.max(0,time-anchor)/1000*speed);
      if(which(t)!==clip)seek(t);else now=t;
      if(now>=data.end)setPlaying(false);
    }
    if(time-lastDraw>90){draw();lastDraw=time}
  }
  anchor=time;
  requestAnimationFrame(loop);
}
video.addEventListener('ended',()=>{
  if(clip>=0&&playing)seek(data.clips[clip].end);
});
const labels=[['대지 속력','kn'],['대지 침로','°'],['자북 선수방위','°'],['롤','°'],['피치','°'],['겉보기 풍속','kn'],['수심','m'],['위성','개']];
let reviewRows,soundings=[];
function depthSettings(){
  const value=id=>$(id).checkValidity()?$(id).valueAsNumber:NaN;
  return {draft:value('draft'),ukc:value('ukc'),tide:value('tide')};
}
function showDecks(){
  document.querySelector('.decks').scrollIntoView({block:'nearest'});
}
function setupReview(){
  document.querySelector('.pill').textContent='사후 분석 · 제어 없음';
  $('rangeNote').hidden=!data.review.ship;
  $('depthPanel').hidden=false;
  $('boundary').onchange=draw;
  for(const id of ['draft','ukc','tide'])$(id).oninput=()=>{
    chartIndex=-2;draw();
  };
  $('localReview').hidden=$('downloads').hidden=false;
  $('localReview').before(document.querySelector('.timeline'));
  $('engine').replaceChildren(new Option(data.review.ship?'선박 영상 검출 · 레이더 · AIS':'레이더 · AIS + 수면 경계','sensors'));
  $('autoY').checked=!!data.review.automatic;
  $('autoY').closest('label').hidden=!data.review.automatic;
  $('autoLabel').textContent='수평선 높이·기울기 자동 추정';
  if(!data.review.ship)for(const id of ['coast','sample','review','match']){
    const el=$(id);
    (el.closest('label')||el).hidden=true;
  }
  $('sourceInfo').textContent='오씨안 해안선 · 관측 해도 '+data.chartTimes.length+'세트 · '+(data.review.ship?'선박 Resonance 검출 결합':'선박 검출 미연결')+' · FarmNet 비교 전용';
  $('farm').onchange=draw;
  $('compare').onchange=async()=>{
    const file=$('compare').files[0];
    $('comp').textContent='';
    if(!file)return;
    try{
      const res=await fetch('/sensor-pts.csv');
      if(!res.ok)throw Error('센서 대조표가 없습니다.');
      const result=Fusion.compareReport(await res.text(),await file.text(),data.clips);
      if(file!==$('compare').files[0])return;
      const {matched,mismatch,missing,extra,fields}=result;
      $('comp').textContent='표본 일치 '+matched+' · 불일치 '+mismatch+' · 누락 '+missing+' · 범위 밖 '+extra+
        (fields.length?' · 차이 항목 '+fields.join(', '):'');
    }catch(err){$('comp').textContent=err.message}
  };
  $('mostBuoys').onclick=()=>{
    if(clip<0)return;
    const best=reviewRows[clip].reduce((a,b)=>a[1].length>=b[1].length?a:b);
    $('farm').checked=true;setPlaying(false);autoFollow(true);
    seek(data.clips[clip].start+best[0]);showDecks();
  };
  const contacts=reviewRows.flatMap((rows,i)=>rows.filter(r=>r[2]>0).map(r=>data.clips[i].start+r[0]));
  $('radarEvent').onclick=()=>{
    if(!contacts.length)return;
    setPlaying(false);autoFollow(true);
    seek(contacts.find(t=>t>now+.01)??contacts[0]);showDecks();
  };
  $('radarEvent').disabled=!contacts.length;
  $('radarEvent').title='기본 시험선과 선폭으로 사전 계산한 장면';
  $('largestGap').disabled=!overlap;
  $('largestGap').onclick=()=>{focusPoint(overlap);showDecks()};
  for(const [file,label] of [['DJI-sync','영상 시각 보정'],['frame-time','전체 프레임 시각'],['sensor-pts','센서 표본'],['BEV-check','선박 자세 대조'],['FarmNet','부표 후보'],['depth-check','기본 수심 재계산']]){
    if(!data.review.downloads.includes(file))continue;
    const a=document.createElement('a');a.href='/'+file+'.csv';a.download=file+'.csv';
    a.textContent=label+' CSV ↓';$('csvLinks').append(a);
  }
}
function drawReview(pos,vals,sync){
  const c=data.clips[clip],rows=reviewRows[clip];
  $('mostBuoys').disabled=!c;
  $('sampleInfo').textContent='';
  $('syncInfo').textContent='';
  if(!c)return;
  const elapsed=now-c.start;
  const i=prior(rows,elapsed+1e-6),entry=rows[i];
  const gpsAge=pos?num(sync-pos[0],3):'—';
  const trueAngle=Number.isFinite(vals[3])&&Number.isFinite(vals[12])?num((vals[3]+vals[12]+360)%360)+'°':'—';
  $('syncInfo').textContent='시계 보정 '+num(c.start-(c.metadataStart??c.start))+' s · GPS 경과 '+gpsAge+' s · 진북 선수 '+trueAngle;
  if(!entry||elapsed-entry[0]>.52||video.seeking||video.readyState<2||Math.abs(video.currentTime-elapsed)>.45)return;
  const [pts,dots]=entry;
  $('sampleInfo').textContent='표본 '+(i*30).toLocaleString()+' · PTS '+num(pts,3)+' s · 부표 후보 '+dots.length+'개'+(entry[5]?' · 선박 원판정 '+entry[5]:'');
  if(!$('farm').checked)return;
  pen.save();
  for(const [x,y] of dots){
    pen.beginPath();pen.arc(x,y,6,0,Math.PI*2);
    pen.strokeStyle='#27232a';pen.lineWidth=4;pen.stroke();
    pen.strokeStyle='#ffdf58';pen.lineWidth=2;pen.stroke();
  }
  pen.restore();
}
function setup(){
  $('date').textContent=new Date((data.start+32400)*1000).toISOString().slice(0,10).replaceAll('-','.');
  $('first').textContent=kst(data.start);$('last').textContent=kst(data.end);
  $('seek').max=data.end-data.start;
  $('seek').oninput=e=>seek(data.start+Number(e.target.value));
  $('play').disabled=false;$('play').onclick=()=>setPlaying(!playing);
  $('prev10').onclick=()=>seek(now-10);$('next10').onclick=()=>seek(now+10);
  $('begin').onclick=()=>{ $('skip').checked=false;seek(data.start) };
  $('rate').onchange=e=>{speed=parseFloat(e.target.value);video.playbackRate=speed};
  $('next').onclick=()=>{const c=nextClip();if(c)seek(c.start)};
  $('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.screen').requestFullscreen();
  video.onclick=()=>setPlaying(!playing);
  window.addEventListener('keydown',e=>{
    if(['BUTTON','SELECT','INPUT','SUMMARY','A'].includes(e.target.tagName))return;
    if(e.code==='Space'){e.preventDefault();setPlaying(!playing)}
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(now+(e.key==='ArrowLeft'?-10:10))}
  });
  for(const [label,unit] of labels){
    const cell=document.createElement('div');
    cell.innerHTML='<small>'+label+'</small><b><span>—</span><small>'+unit+'</small></b>';
    $('metrics').append(cell);
  }
  data.clips.forEach((c,i)=>{
    const b=button('clips','영상 '+(i+1)+' · '+kst(c.start),()=>seek(c.start));
    b.title=c.name;
    const band=document.createElement('span');band.style.left=percent(c.start);
    band.style.width=percent(c.end-c.start+data.start);
    band.textContent='0'+(i+1);$('bands').append(band);
    const el=document.createElement('div');
    el.textContent=c.name+' · 메타 '+kst(c.metadataStart??c.start)+' · 선회 보정 '+(c.alignment?.accepted?c.alignment.shift+'초 (상관 '+c.alignment.score+')':'미확인')+' · '+kst(c.start)+' ~ '+kst(c.end)+' · 시작 후 '+c.offset.toFixed(3)+'초 · '+c.frames.toLocaleString()+'프레임 · timecode '+c.timecode;
    $('meta').append(el);
  });
  for(const p of points){
    const bar=document.createElement('i');
    bar.style.left=percent(p.time);
    bar.style.height=(2+21*p.error/Math.max(1,Math.max(0,...data.tracks.map(t=>t.peak||0))))+'px';
    $('bars').append(bar)
  }
  const [out,ret]=data.tracks;
  if(!ret?.n||!peak){$('summary').textContent='GPX 비교 구간 부족';}
  if(ret?.n&&peak){
  const rush=ret.points.filter(p=>p.gap>0&&p.shipStep!=null).sort((a,b)=>b.jump/b.gap-a.jump/a.gap)[0];
  const gap=ret.points.reduce((a,b)=>(a.gap||0)>b.gap?a:b);
  $('summary').textContent='시간이 겹치는 출항 '+out.n+'점의 위치 차이 중앙값은 '+num(out.median)+'m, 복귀 '+ret.n+'점은 '+num(ret.median)+'m입니다. 복귀 최대 차이는 '+kst(peak.time)+'의 '+num(peak.error)+'m입니다. 이 지점과 선박 복귀 경로의 최단거리도 '+num(ret.minTrackDistance)+'m입니다.';
  if(rush)button('events',kst(rush.time)+' · '+rush.gap+'초간 GPX '+num(rush.jump)+'m / 선박 '+num(rush.shipStep)+'m',()=>focusPoint(rush));
  button('events',kst(peak.time)+' · 최대 차이 '+num(peak.error)+'m',()=>focusPoint(peak));
  if(overlap)button('events',kst(overlap.time)+' · 영상 비교 '+num(overlap.error)+'m',()=>focusPoint(overlap));
  if(gap.i>1)button('events',kst(gap.time-gap.gap)+' · GPX '+Math.floor(gap.gap/60)+'분 '+gap.gap%60+'초 공백',()=>focusPoint(ret.points[gap.i-2]));
  }
  $('chartInfo').textContent='GPS 송신원 '+data.gpsSource+' · 해도는 관측 당시 저장한 '+data.chartTimes.length+'개 자료를 차례로 사용합니다. 레이더는 Quantum 상태 보고의 레인지와 각 스포크의 거리 표본 수를 사용합니다. 설치 방향·안테나 오프셋은 실측 전입니다. 선박 UTC와 Mac 수신 시각의 차이 중앙값은 '+Math.round(data.latency*1000)+'ms입니다.';
  $('radarToggle').onclick=()=>{
    $('radar').hidden=!$('radar').hidden;
    $('radarToggle').setAttribute('aria-pressed',!$('radar').hidden);
    draw();
  };
}
function focusPoint(p){
  setPlaying(false);$('skip').checked=false;
  seek(p.time);autoFollow(false);
  if(!ready)return;
  const left=$('radar').hidden?55:$('radar').offsetWidth+25;
  map.fitBounds([[Math.min(p.lon,p.shipLon)-.00045,Math.min(p.lat,p.shipLat)-.00045],[Math.max(p.lon,p.shipLon)+.00045,Math.max(p.lat,p.shipLat)+.00045]],{padding:{left,top:65,right:62,bottom:82},duration:300,maxZoom:16,retainPadding:false});
}
function draw(){
  $('clock').textContent=kst(now);
  $('elapsed').textContent=duration(now-data.start)+' / '+duration(data.end-data.start);
  $('seek').value=now-data.start;
  $('cursor').style.left=percent(now);
  $('gap').hidden=clip>=0;
  $('expand').hidden=clip<0;
  if(clip>=0){
    const c=data.clips[clip];
    $('clipName').textContent='영상 '+(clip+1)+(video.videoHeight?' · '+video.videoHeight+'p':'');
    $('clipTime').textContent=duration(now-c.start).slice(3)+' / '+duration(c.end-c.start).slice(3);
  }else{
    $('clipName').textContent='센서 재생';$('clipTime').textContent='';
    $('gapTitle').textContent='이 시각에는 촬영 영상이 없습니다';
    const nc=nextClip();
    $('gapText').textContent=nc?'다음 영상 '+kst(nc.start)+' · '+Math.ceil(nc.start-now)+'초 후':'마지막 영상이 끝났습니다. 선박 기록은 계속됩니다.';
    $('next').hidden=!nc;
  }
  Array.from($('clips').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===clip));
  const frame=clip>=0?frameAt(now-data.clips[clip].start):null;
  const sync=(frame?data.clips[clip].start+frame.t:now)+(calibrations[clip]?.offset||0);
  const row=meters[prior(meters,sync)];
  const vals=row&&sync-row[0]<1?row:[];
  const order=[1,2,3,4,5,6,8,9];
  document.querySelectorAll('#metrics b span').forEach((el,i)=>el.textContent=num(vals[order[i]],i===7?0:1));
  const ship=gps[prior(gps,sync)];
  const a=ais[prior(ais,sync)];
  const p=points[prior(points,sync+.0001,x=>x.time)];
  const fresh=p&&sync-p.time<8;
  const targets=a&&sync-a[0]<5?a[1].filter(p=>sync>=p[4]&&sync-p[4]<=30):null;
  $('aisCount').textContent='AIS '+(targets?targets.length:'—');
  $('diff').textContent=!ship||sync-ship[0]>2?'선박 GPS 공백':fresh?'GPX '+kst(p.time)+' · '+num(p.error)+' m':p?'GPX '+Math.floor(sync-p.time)+'초 전':'GPX 대기';
  const pos=ship&&sync-ship[0]<2?ship:null;
  drawExperiment(pos,vals,sync);
  if(reviewRows)drawReview(pos,vals,sync);
  renderMap(pos,targets,fresh?p:null,sync,vals);
  if(!$('radar').hidden)drawRadar(sync);
}
function error(msg){$('fatal').hidden=false;$('fatal').textContent=msg}
let map,follow=true,ready=false,chartIndex=-1,lastAIS,lastCenter=0;
function autoFollow(enabled){
  // Never stop MapLibre from its own drag handler. It cancels pointer capture.
  if(enabled&&map)map.stop();
  follow=enabled;
  if(!enabled)$('zoomRoute').setAttribute('aria-pressed','false');
  $('follow').setAttribute('aria-pressed',enabled);
  lastCenter=0;
}
function whole(){
  autoFollow(false);
  const bounds=new maplibregl.LngLatBounds();
  for(const p of gps)bounds.extend(shipXY(p));
  for(const p of points)bounds.extend([p.lon,p.lat]);
  map.fitBounds(bounds,{padding:60,duration:400});
}
function source(id,features){
  map.addSource(id,{type:'geojson',data:fc(features)});
}
function layer(id,type,paint,args={}){
  map.addLayer({id,type,source:id,paint,...args});
}
function circle(id,color,radius){
  layer(id,'circle',{'circle-color':color,'circle-radius':radius,'circle-stroke-color':'#102b37','circle-stroke-width':1.4});
}
function setVisibility(key,ids){
  const input=$(key);
  input.onchange=()=>{
    for(const id of ids)map.setLayoutProperty(id,'visibility',input.checked?'visible':'none');
  };
  input.onchange();
}
let ownMarker,ownBoat,ownTag;
function setupVessels(){
  const root=document.createElement('div');
  root.className='ownMarker';
  root.innerHTML=`<svg viewBox="-32 -32 64 64" aria-hidden="true">
    <path d="M0 -30V-21" stroke="#032c3c" stroke-width="3"/>
    <path d="M0 -23 Q11 -13 11 2 L10 15 Q0 20 -10 15 L-11 2 Q-11 -13 0 -23Z" fill="#fff" stroke="#fff" stroke-width="6"/>
    <path d="M0 -23 Q11 -13 11 2 L10 15 Q0 20 -10 15 L-11 2 Q-11 -13 0 -23Z" fill="#1cf3bf" stroke="#062f3a" stroke-width="3"/>
    <path d="M0 -16L5 -5H-5Z" fill="#072f40"/>
    <rect x="-6" y="-2" width="12" height="12" rx="2" fill="#07354a"/>
    <rect x="-4" y="0" width="8" height="5" rx="1" fill="white"/>
  </svg><b>자선</b>`;
  ownBoat=root.querySelector('svg');ownTag=root.querySelector('b');
  ownMarker=new maplibregl.Marker({element:root});
  for(const known of [true,false]){
    const c=document.createElement('canvas');c.width=c.height=48;
    const g=c.getContext('2d');g.lineJoin='round';
    const hull=new Path2D(known?'M24 5 Q35 14 35 26 L33 40 H15 L13 26 Q13 14 24 5Z':'M3 24 L44 24 L37 36 L11 36Z M12 24 V14 H30 L34 24Z');
    g.strokeStyle='white';g.lineWidth=8;g.stroke(hull);
    g.fillStyle='#378af2';g.fill(hull);
    g.strokeStyle='#0c3166';g.lineWidth=3.5;g.stroke(hull);
    g.fillStyle='white';g.fillRect(19,known?23:17,10,6);
    map.addImage(known?'ship':'ship-side',g.getImageData(0,0,48,48),{pixelRatio:2});
  }
  source('ais',[]);
  layer('ais','symbol',{}, {layout:{'icon-image':['get','icon'],'icon-allow-overlap':true,
    'icon-ignore-placement':true,'icon-rotate':['get','angle'],'icon-rotation-alignment':'map',
    'icon-size':['interpolate',['linear'],['zoom'],10,.55,14,.94,17,1.2]}});
}
function validAngle(v){return Number.isFinite(v)&&v>=0&&v<360}
function aisFeature(t){
  const hdg=validAngle(t[6]),course=validAngle(t[7])&&t[3]>.5;
  const angle=hdg?t[6]:course?t[7]:null;
  const bearing=hdg?'선수 '+num(angle)+'°':course?'침로 '+num(angle)+'°':'방위 미상';
  return point(t.slice(0,2),{title:t[2]+' · '+num(t[3])+' kn · '+bearing+' · '+kst(t[4]),angle:angle??0,icon:angle==null?'ship-side':'ship'});
}
function updateOwn(ship,vals){
  if(!ship){ownMarker.remove();return}
  const trueHdg=Number.isFinite(vals[3])&&Number.isFinite(vals[12]);
  const angle=trueHdg?(vals[3]+vals[12]+360)%360:validAngle(vals[2])&&vals[1]>.5?vals[2]:null;
  ownBoat.style.visibility=angle==null?'hidden':'visible';
  ownBoat.style.transform='rotate('+((angle??0)-map.getBearing())+'deg)';
  ownTag.textContent=angle==null?'자선 · 방위 미상':'자선 '+(trueHdg?'':'침로 ')+Math.round(angle)%360+'°';
  ownMarker.getElement().classList.toggle('unknown',angle==null);
  const attached=ownMarker.getElement().isConnected;
  ownMarker.setLngLat(shipXY(ship));
  if(!attached)ownMarker.addTo(map);
}
// Render the stored depth soundings without a remote font/glyph service.
function depthIcon(value){
  const {draft,ukc,tide}=depthSettings();
  const shallow=data.review&&Number(value)+tide<draft+ukc-1e-8;
  const id='depth-'+(shallow?'low-':'')+value;
  if(!map.hasImage(id)){
    const canvas=document.createElement('canvas');
    canvas.width=90;canvas.height=32;
    const g=canvas.getContext('2d');
    g.font='600 22px sans-serif';g.textAlign='center';g.textBaseline='middle';
    g.lineWidth=5;g.strokeStyle='#f2fafc';g.strokeText(value,45,16);
    g.fillStyle=shallow?'#bb2035':'#164563';g.fillText(value,45,16);
    map.addImage(id,g.getImageData(0,0,90,32),{pixelRatio:2});
  }
  return id;
}
// Display tiles sit above the local water mask and below every voyage layer.
// Removing the sources on switch-off also stops requests while the ship moves.
function setupSeaMap(){
  const layers=[
    ['osm-base','https://tile.openstreetmap.org/{z}/{x}/{y}.png',19],
    ['sea-marks','https://tiles.openseamap.org/seamark/{z}/{x}/{y}.png',17]
  ];
  const state=$('mapState'),retry=$('mapRetry');
  let active=false,timer;
  function select(online,message=''){
    clearTimeout(timer);
    active=online;
    $('savedMap').setAttribute('aria-pressed',!online);
    $('seaMap').setAttribute('aria-pressed',online);
    $('mapCredit').hidden=!online;
    state.textContent=message||(online?'지도 연결 중':'오프라인');
    state.className=message?'amber':'';
    retry.hidden=!message;
    for(const [id] of layers){
      if(map.getLayer(id))map.removeLayer(id);
      if(map.getSource(id))map.removeSource(id);
    }
    if(!online)return;
    if(!navigator.onLine){select(false,'인터넷 연결 없음');return}
    for(const [id,url,maxzoom] of layers){
      map.addSource(id,{type:'raster',tiles:[url],tileSize:256,maxzoom});
      map.addLayer({id,type:'raster',source:id,paint:{'raster-fade-duration':0}},'area');
    }
    timer=setTimeout(()=>{if(active)select(false,'지도 응답 지연')},20000);
  }
  function checkLoaded(){
    if(active&&layers.every(([id])=>map.getSource(id)&&map.isSourceLoaded(id))){
      clearTimeout(timer);
      if(retry.hidden)state.textContent='';
    }
  }
  map.on('idle',checkLoaded);
  map.on('sourcedata',e=>{
    if(e.tile&&layers.some(([id])=>id===e.sourceId))checkLoaded();
  });
  map.on('error',e=>{
    if(!active||!layers.some(([id])=>id===e.sourceId))return;
    // A missing seamark must not remove the local chart or interrupt playback.
    state.textContent=e.sourceId==='sea-marks'?'항로표지 일부 미수신':'배경 일부 미수신';
    state.className='amber';
    retry.hidden=false;
  });
  window.addEventListener('offline',()=>{if(active)select(false,'인터넷 연결 끊김')});
  $('savedMap').onclick=()=>select(false);
  $('seaMap').onclick=retry.onclick=()=>select(true);
  select(true);
}
async function setupMap(){
  let style;
  if(data.review?.onlineMap)$('mapTools').hidden=false;
  if(data.portable){
    style={version:8,sources:{ocean:{type:'geojson',data:await get('/water.geojson')}},
      layers:[{id:'earth',type:'background',paint:{'background-color':'#a4d6a2'}},
        {id:'water',type:'fill',source:'ocean',paint:{'fill-color':'#82dbe5'}}]};
  }else{
  style=await get('/map-style.json');
  delete style.sources.seamark;
  style.layers=style.layers.filter(l=>l.source!=='seamark');
  style.sources.basemap.tiles=style.sources.basemap.tiles.map(t=>location.origin+t);
  for(const k of ['glyphs','sprite'])style[k]=location.origin+style[k];
  }
  map=new maplibregl.Map({container:'map',center:shipXY(gps[Math.max(0,prior(gps,now))]),style,zoom:13.1,attributionControl:false,dragRotate:false,pitchWithRotate:false});
  map.addControl(new maplibregl.NavigationControl({showCompass:false}),'top-right');
  map.addControl(new maplibregl.ScaleControl({unit:'metric',maxWidth:86}),'bottom-right');
  // Suspend centering before MapLibre sees movement, including a long press.
  const surface=map.getCanvasContainer();
  const releaseFollow=()=>{if(follow)autoFollow(false)};
  surface.addEventListener('pointerdown',releaseFollow,{capture:true,passive:true});
  surface.addEventListener('wheel',releaseFollow,{capture:true,passive:true});
  map.on('dragstart',releaseFollow);
  map.on('movestart',e=>{if(e.originalEvent)releaseFollow()});
  $('fit').onclick=whole;
  $('follow').onclick=()=>{autoFollow(true);$('zoomRoute').setAttribute('aria-pressed','false');map.setZoom(13.4);draw()};
  $('zoomRoute').onclick=()=>{
    const on=$('zoomRoute').getAttribute('aria-pressed')!=='true';
    $('zoomRoute').setAttribute('aria-pressed',on);
    autoFollow(true);map.setZoom(on?17.15:13.4);draw();
  };
  map.on('error',e=>{if(!e.error?.message?.includes('404'))console.warn(e.error?.message)});
  map.on('load',()=>{
    source('chart',[]);
    const ink=['get','ink'];
    map.addLayer({id:'area',type:'fill',source:'chart',filter:['==','$type','Polygon'],paint:{'fill-color':ink,'fill-opacity':.19}});
    map.addLayer({id:'edge',type:'line',source:'chart',filter:['in','$type','Polygon','LineString'],paint:{'line-color':ink,'line-width':1.3,'line-dasharray':[3,2]}});
    map.addLayer({id:'beacon',type:'circle',source:'chart',filter:['==','kind','mark'],minzoom:11.5,paint:{'circle-color':ink,'circle-radius':3,'circle-stroke-width':.8,'circle-stroke-color':'#fff'}});
    if(data.portable)map.addLayer({id:'depth',type:'symbol',source:'chart',filter:['==','kind','depth'],minzoom:13,layout:{'icon-image':['get','depthIcon'],'icon-padding':6}});
    else map.addLayer({id:'depth',type:'symbol',source:'chart',filter:['==','kind','depth'],minzoom:12.4,layout:{'text-field':['get','depth'],'text-font':['Noto Sans Medium'],'text-size':11,'text-padding':10},paint:{'text-color':'#164563','text-halo-color':'#f4fafa','text-halo-width':1.5}});
    const round={layout:{'line-cap':'round','line-join':'round'}};
    const gpx=data.tracks.flatMap(t=>Fusion.trailSegments(
      t.points.map(p=>p.error==null?[null,null,null]:[p.time,p.lat,p.lon]),60
    ));
    source('gpx',gpx.map(coords=>line(coords)));
    layer('gpx','line',{'line-color':'#ed7918','line-width':2.6,'line-dasharray':[3,2]},round);
    source('track',Fusion.trailSegments(gps,2).map(coords=>line(coords)));
    const width=['interpolate',['linear'],['zoom'],10,2.2,14,3.4,17,4.4];
    map.addLayer({id:'border',source:'track',type:'line',...round,paint:{
      'line-color':'#064653','line-width':['interpolate',['linear'],['zoom'],10,4.2,14,5.6,17,7]
    }});
    layer('track','line',{'line-color':'#20e0bb','line-width':width},round);
    source('trial',[]);
    layer('trial','line',{'line-color':'#1752bd','line-width':2,'line-dasharray':[3,2]},round);
    source('aim',[]);
    layer('aim','line',{'line-color':'#1466e6','line-width':3.5},round);

    source('deviation',[]);
    layer('deviation','line',{'line-color':'#bf5621','line-width':2,'line-dasharray':[2,1.5]});
    source('raw',points.map(p=>point([p.lon,p.lat],{time:p.time})));
    circle('raw','#ffac51',['interpolate',['linear'],['zoom'],11,1.6,14,2.6,17,4]);
    source('current',[]);circle('current','#ff7f23',4.5);
    source('motion',[]);
    layer('motion','line',{'line-color':['get','color'],'line-width':2.4,'line-dasharray':[3,2]});
    source('echo',[]);
    layer('echo','circle',{'circle-color':'#ff9442','circle-stroke-color':'#492920','circle-stroke-width':1,'circle-radius':3});
    map.setLayerZoomRange('echo',13,24);
    source('bypass',[]);
    layer('bypass','line',{'line-color':'#ff2695','line-width':4});
    source('contacts',[]);
    layer('contacts','circle',{'circle-radius':4,'circle-color':['case',['get','blocked'],'#ef3348','#ffc854'],'circle-stroke-color':'#331b27','circle-stroke-width':1.4});
    map.setLayerZoomRange('contacts',15,24);
    setupVessels();
    map.on('click',e=>{
      const hit=map.queryRenderedFeatures(e.point,{layers:['raw','current']})[0];
      if(hit){const p=points.find(p=>p.time===Number(hit.properties.time));if(p)focusPoint(p);return}
      const aisHit=map.queryRenderedFeatures(e.point,{layers:['ais']})[0];
      if(aisHit)new maplibregl.Popup().setLngLat(e.lngLat).setText(aisHit.properties.title).addTo(map)
    });
    setVisibility('raw',['raw']);
    setVisibility('gpx',['gpx','current','deviation']);
    $('fullTrial').onchange=()=>draw();
    setVisibility('track',['track','border']);
    setVisibility('chart',['area','edge','beacon','depth']);
    setVisibility('targets',['ais']);
    if(data.review?.onlineMap)setupSeaMap();
    ready=true;
    if(location.hash==='#detour'&&$('zoomRoute').getAttribute('aria-pressed')!=='true')$('zoomRoute').click();
    if(location.hash==='#compare'&&now===overlap?.time)focusPoint(overlap);
    if(location.hash==='#peak'&&now===peak?.time)focusPoint(peak);
    draw();
  });
}
async function chartAt(index){
  chartIndex=index;
  map.getSource('chart').setData(fc([]));
  if(index<0)return;
  try{
    const layers=await get('/chart/'+index+'.json');
    if(index!==chartIndex)return;
    const features=[];
    for(const [key,rows] of Object.entries(layers)){
      if(key==='depth'){
        for(const p of rows){
          if(!Number.isFinite(p.depthM))continue;
          const depth=String(p.depthM);
          features.push(point([p.lon,p.lat],{kind:'depth',depth,depthIcon:data.portable?depthIcon(depth):''}));
        }
      }else{
        const ink=key.startsWith('V_SVC')?'#297c67':key.endsWith('_P')?'#be5050':key==='VI_MARCUL_A'?'#b9882b':'#756984';
        for(const f of rows)if(f.geometry)features.push({type:'Feature',geometry:f.geometry,properties:{ink,kind:'mark'}});
      }
    }
    map.getSource('chart').setData(fc(features));
    $('mapAlert').hidden=true;
  }catch{$('mapAlert').hidden=false;$('mapAlert').textContent='보관 해도 조회 실패'}
}
function renderMap(ship,targets,p,sync,vals){
  if(!ready)return;
  const index=prior(data.chartTimes,sync,t=>t);
  if(index!==chartIndex)chartAt(index);
  if(targets!==lastAIS){
    lastAIS=targets;
    map.getSource('ais').setData(fc((targets||[]).map(aisFeature)));
  }
  updateOwn(ship,vals);
  if(ship&&follow&&!map.isMoving()&&Math.abs(lastCenter-now)>.5){
    lastCenter=now;
    const center=shipXY(ship);
    if($('zoomRoute').getAttribute('aria-pressed')==='true'&&Number.isFinite(vals[3])&&Number.isFinite(vals[12])){
      const a=(vals[3]+vals[12])*rad;
      center[0]+=38*Math.sin(a)/(111195*Math.cos(ship[1]*rad));
      center[1]+=38*Math.cos(a)/111195;
    }
    map.setCenter(center);
  }
  map.getSource('current').setData(fc(p?[point([p.lon,p.lat],{time:p.time})]:[]));
  map.getSource('deviation').setData(fc(p?[line([[p.lon,p.lat],[p.shipLon,p.shipLat]])]:[]));
}

const ppi=$('ppi'),ctx=ppi.getContext('2d'),size=ppi.width,cx=size/2;
let radarKey=-1,spokes=[],lastRadar=-1,radarFailed=false;
const look=[];
for(let y=0;y<size;y++)for(let x=0;x<size;x++){
  const r=Math.hypot(x-cx,y-cx)/(cx-3);
  if(r<1)look.push([4*(y*size+x),(Math.atan2(x-cx,cx-y)/(Math.PI*2)+1)%1,r])
}
async function radarLoad(key){
  radarKey=key;spokes=[];radarFailed=false;lastRadar=-1;
  if(!data.radar.includes(key))return;
  try{
    const res=await fetch('/radar/'+key+'.bin');
    if(!res.ok)throw Error();
    const buf=await res.arrayBuffer(),view=new DataView(buf);
    if(key!==radarKey)return;
    for(let i=0;i<buf.byteLength;){
      const t=view.getUint32(i,true),j=view.getUint16(i+4,true),n=view.getUint16(i+6,true),len=view.getUint16(i+8,true);
      spokes.push([t,j,n,new Uint8Array(buf,i+10,len)]);i+=10+len;
    }
    lastRadar=-1;drawRadar();
  }catch{radarFailed=true;$('radarNote').textContent='조회 실패'}
}
function drawRadar(sync=now+(calibrations[clip]?.offset||0)){
  const t=(sync-data.start)*1000,key=Math.floor(t/60000);
  if(key!==radarKey)radarLoad(key);
  if(Math.abs(lastRadar-t)<170&&lastRadar!==-1)return;
  lastRadar=t;ctx.clearRect(0,0,size,size);
  const k=prior(spokes,t),last=spokes[k];
  if(!last||t-last[0]>1500){
    $('radarNote').textContent=radarFailed?'조회 실패':'스캔 없음';return;
  }
  const n=last[2],bins=new Array(n);
  for(let i=k;i>=0&&spokes[i][0]>=t-3900;i--){
    const s=spokes[i];
    if(s[2]===n&&!bins[s[1]])bins[s[1]]=s[3];
  }
  const img=ctx.createImageData(size,size);
  for(const [idx,angle,radius] of look){
    const row=bins[Math.floor(angle*n)];
    if(!row)continue;
    const intensity=row[Math.floor(radius*row.length)];
    if(!intensity)continue;
    img.data[idx]=intensity*.42;img.data[idx+1]=145+intensity;img.data[idx+2]=150;img.data[idx+3]=Math.min(255,95+intensity);
  }
  ctx.putImageData(img,0,0);
  ctx.lineWidth=1.5;ctx.strokeStyle='#51817c';
  for(let i=1;i<=3;i++){ctx.beginPath();ctx.arc(cx,cx,(cx-3)*i/3,0,Math.PI*2);ctx.stroke()}
  const a=2*Math.PI*last[1]/n;
  ctx.strokeStyle='#9df5cd';ctx.beginPath();ctx.moveTo(cx,cx);ctx.lineTo(cx+cx*Math.sin(a),cx-cx*Math.cos(a));ctx.stroke();
  const scan=Fusion.recent(echoes,sync,3.5);
  $('radarNote').textContent=scan?'선수 위 · '+Math.round(scan[1]*scan[2])+' m':'거리 미확인';
}
async function init(){
  [data,gps,meters,ais,echoes]=await Promise.all(['session','gps','instruments','ais','echoes'].map(k=>get('/'+k+'.json'+(k==='ais'?'?v=2':''))));
  const meta=await get('/coast.json'),water=await fetch('/water.bin');
  coast=Fusion.shore(meta,new Uint8Array(await water.arrayBuffer()));
  points=data.tracks.flatMap(t=>t.points).filter(p=>p.error!=null).sort((a,b)=>a.time-b.time);
  const ordered=[...points].sort((a,b)=>b.error-a.error);
  peak=ordered.find(p=>data.tracks[1]?.points.includes(p))||ordered[0];overlap=ordered.find(p=>which(p.time)>=0);
  setup();
  if(data.review){
    reviewRows=await get('/samples.json');
    soundings=await Promise.all(data.chartTimes.map(async(t,i)=>{
      try{return [t,(await get('/chart/'+i+'.json')).depth||[]]}
      catch{return [t,[]]}
    }));
    setupReview();
  }
  setupExperiment();
  if(data.portable&&!data.review)$('engine').querySelector('[value=live]').disabled=true;
  if(!data.portable&&location.port==='8791'){
    $('monitor').hidden=false;
    $('monitor').onclick=()=>window.open('http://127.0.0.1:8793/','_blank','noopener');
  }
  const jump=()=>{
    const hash=location.hash;
    const main=data.clips.find(c=>Fusion.leg(data,c)===1)||data.clips[0];
    setPlaying(false);
    if(/^#frame=\d+,\d+(?:\.\d+)?$/.test(hash)){
      const [i,pts]=hash.slice(7).split(',').map(Number);
      const c=data.clips[i];
      if(c&&pts<c.end-c.start){
        if(!data.review){$('engine').value='saved';loadSaved(i)}
        seek(c.start+pts);return
      }
    }
    if(hash==='#peak'&&peak)return focusPoint(peak);
    if(hash==='#compare'&&overlap)return focusPoint(overlap);
    if(hash==='#start')return seek(data.start);
    if(hash==='#detour'||(hash==='#match'&&!data.review)){
      seek(data.clips[0].start);
      return reviewNext(hash==='#detour',true,hash==='#match');
    }
    if(hash==='#hit'&&!data.review){seek(main.start);return reviewNext()}
    if(hash==='#fsd'&&!data.portable)$('engine').value='live';
    seek(hash==='#fsd'?main.start:data.clips[0].start);
    setPlaying(true);
  };
  window.addEventListener('hashchange',jump);
  jump();
  setupMap().catch(()=>error('지도 초기화에 실패했습니다. 영상과 계기 재생은 가능합니다.'));
  requestAnimationFrame(loop);
}
init().catch(e=>error('기록을 열 수 없습니다. '+e.message));

function renderSensors(pos,s){
  const nearest=s.ais[0],radar=s.radar[0];
  $('scan').textContent=s.radarAge==null?'레이더 공백':'레이더 '+s.radar.length+' · '+num(s.spacing,1)+'m/칸'+(radar?' · 최근접 '+num(radar.distance,0)+'m':'');
  $('forecast').textContent=nearest?'AIS 최근접 '+num(nearest.distance,0)+'m'+(Number.isFinite(nearest.cpa)?' · 60초 내 최소 '+num(nearest.cpa,0)+'m':''):'최신 AIS 없음';
  $('sea').textContent=pos?(coast(pos).water(0,0)?'지도 수면 확인':'수면 미확인'):'위치 공백';
  if(!ready)return;
  const toLL=([x,y])=>[pos[2]+x/(111195*Math.cos(pos[1]*rad)),pos[1]+y/111195];
  const tracks=[],echo=[];
  if(pos&&$('pred').checked){
    for(const o of [...s.ais,...s.radar]){
      if(o.source.startsWith('RADAR'))echo.push(point(toLL(o.center)));
      if(!o.velocity||Math.hypot(...o.velocity)<.2)continue;
      const end=F.advance(o.center,o.velocity,o.horizon);
      tracks.push(line([toLL(o.center),toLL(end)],{color:o.source==='AIS'?'#2251b4':'#d4581b'}));
    }
  }
  map.getSource('motion').setData(fc(tracks));
  map.getSource('echo').setData(fc(echo));
}
$('pred').onchange=()=>draw();
