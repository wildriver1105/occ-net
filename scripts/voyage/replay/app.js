'use strict';
const $=id=>document.getElementById(id);
const get=async path=>{
  const res=await fetch(path);
  if(!res.ok)throw Error(path+' · '+res.status);
  return res.json();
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
let data,gps,meters,ais,points,peak,overlap;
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
    el.textContent=c.name+' · '+kst(c.start)+' ~ '+kst(c.end)+' · 시작 후 '+c.offset.toFixed(3)+'초 · '+c.frames.toLocaleString()+'프레임 · timecode '+c.timecode;
    $('meta').append(el);
  });
  for(const p of points){
    const bar=document.createElement('i');
    bar.style.left=percent(p.time);
    bar.style.height=(2+21*p.error/Math.max(1,peak?.error||0))+'px';
    $('bars').append(bar)
  }
  const [out,ret]=data.tracks;
  if(!ret||!peak)return;
  const rush=ret.points.filter(p=>p.gap>0&&p.shipStep!=null).sort((a,b)=>b.jump/b.gap-a.jump/a.gap)[0];
  const gap=ret.points.reduce((a,b)=>(a.gap||0)>b.gap?a:b);
  $('summary').textContent='시간이 겹치는 출항 '+out.n+'점의 위치 차이 중앙값은 '+num(out.median)+'m, 복귀 '+ret.n+'점은 '+num(ret.median)+'m입니다. 복귀 최대 차이는 '+kst(peak.time)+'의 '+num(peak.error)+'m입니다. 이 지점과 선박 복귀 경로의 최단거리도 '+num(ret.minTrackDistance)+'m입니다.';
  if(rush)button('events',kst(rush.time)+' · '+rush.gap+'초간 GPX '+num(rush.jump)+'m / 선박 '+num(rush.shipStep)+'m',()=>focusPoint(rush));
  button('events',kst(peak.time)+' · 최대 차이 '+num(peak.error)+'m',()=>focusPoint(peak));
  if(overlap)button('events',kst(overlap.time)+' · 영상 비교 '+num(overlap.error)+'m',()=>focusPoint(overlap));
  if(gap.i>1)button('events',kst(gap.time-gap.gap)+' · GPX '+Math.floor(gap.gap/60)+'분 '+gap.gap%60+'초 공백',()=>focusPoint(ret.points[gap.i-2]));
  $('chartInfo').textContent='해도는 관측 당시 저장한 '+data.chartTimes.length+'개 자료를 차례로 사용합니다. 레이더는 선수 위 상대 반사 신호이고 거리 보정은 하지 않았습니다. 선박 UTC와 Mac 수신 시각의 차이 중앙값은 '+Math.round(data.latency*1000)+'ms입니다.';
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
    $('clipName').textContent='DJI 0'+(clip+1)+' · 1080p';
    $('clipTime').textContent=duration(now-c.start).slice(3)+' / '+duration(c.end-c.start).slice(3);
  }else{
    $('clipName').textContent='센서 재생';$('clipTime').textContent='';
    $('gapTitle').textContent='이 시각에는 촬영 영상이 없습니다';
    const nc=nextClip();
    $('gapText').textContent=nc?'다음 영상 '+kst(nc.start)+' · '+Math.ceil(nc.start-now)+'초 후':'마지막 영상이 끝났습니다. 선박 기록은 계속됩니다.';
    $('next').hidden=!nc;
  }
  Array.from($('clips').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===clip));
  const sync=now+(calibrations[clip]?.offset||0);
  const row=meters[prior(meters,sync)];
  const vals=row&&sync-row[0]<1?row:[];
  const order=[1,2,3,4,5,6,8,9];
  document.querySelectorAll('#metrics b span').forEach((el,i)=>el.textContent=num(vals[order[i]],i===7?0:1));
  const ship=gps[prior(gps,sync)];
  const a=ais[prior(ais,sync)];
  const p=points[prior(points,sync+.0001,x=>x.time)];
  const fresh=p&&sync-p.time<8;
  const targets=a&&sync-a[0]<5?a[1]:null;
  $('aisCount').textContent='AIS '+(targets?targets.length:'—');
  $('diff').textContent=!ship||sync-ship[0]>2?'선박 GPS 공백':fresh?'GPX '+kst(p.time)+' · '+num(p.error)+' m':p?'GPX '+Math.floor(sync-p.time)+'초 전':'GPX 대기';
  const pos=ship&&sync-ship[0]<2?ship:null;
  drawExperiment(pos,vals,sync);
  renderMap(pos,targets,fresh?p:null,sync,vals);
  if(!$('radar').hidden)drawRadar(sync);
}
function error(msg){$('fatal').hidden=false;$('fatal').textContent=msg}
let map,follow=true,ready=false,chartIndex=-1,lastAIS,lastCenter=0;
function autoFollow(enabled){
  if(map)map.stop();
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
  $(key).onchange=()=>{
    for(const id of ids)map.setLayoutProperty(id,'visibility',$(key).checked?'visible':'none');
  };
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
async function setupMap(){
  const style=await get('/map-style.json');
  delete style.sources.seamark;
  style.layers=style.layers.filter(l=>l.source!=='seamark');
  style.sources.basemap.tiles=style.sources.basemap.tiles.map(t=>location.origin+t);
  for(const k of ['glyphs','sprite'])style[k]=location.origin+style[k];
  map=new maplibregl.Map({container:'map',center:shipXY(gps[Math.max(0,prior(gps,now))]),style,zoom:13.1,attributionControl:false,dragRotate:false,pitchWithRotate:false});
  map.addControl(new maplibregl.NavigationControl({showCompass:false}),'top-right');
  map.addControl(new maplibregl.ScaleControl({unit:'metric',maxWidth:86}),'bottom-right');
  map.on('dragstart',()=>autoFollow(false));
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
    map.addLayer({id:'depth',type:'symbol',source:'chart',filter:['==','kind','depth'],minzoom:12.4,layout:{'text-field':['get','depth'],'text-font':['Noto Sans Medium'],'text-size':11,'text-padding':10},paint:{'text-color':'#164563','text-halo-color':'#f4fafa','text-halo-width':1.5}});
    const trail=gps.filter((p,i)=>i%9===0||i===gps.length-1).map(shipXY);
    source('track',[line(trail)]);
    map.addLayer({id:'border',source:'track',type:'line',paint:{'line-color':'#064956','line-width':5.5}});
    layer('track','line',{'line-color':'#21e1b0','line-width':3});
    source('trial',[]);
    layer('trial','line',{'line-color':'#1752bd','line-width':3.5,'line-dasharray':[3,1.6]});
    source('aim',[]);
    layer('aim','line',{'line-color':'#207dff','line-width':5});

    source('deviation',[]);
    layer('deviation','line',{'line-color':'#bf5621','line-width':2.5,'line-dasharray':[2,1.5]});
    source('raw',points.map(p=>point([p.lon,p.lat],{time:p.time})));
    circle('raw','#ffac51',4.5);
    source('current',[]);circle('current','#ff7f23',8);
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
    setVisibility('raw',['raw','current','deviation']);
    setVisibility('track',['track','border']);
    setVisibility('chart',['area','edge','beacon','depth']);
    setVisibility('targets',['ais']);
    ready=true;
    if(location.hash==='#detour'&&$('zoomRoute').getAttribute('aria-pressed')!=='true')$('zoomRoute').click();
    if(location.hash==='#compare'&&now===overlap?.time)focusPoint(overlap);
    if(location.hash==='#peak'&&now===peak.time)focusPoint(peak);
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
        for(const p of rows)features.push(point([p.lon,p.lat],{kind:'depth',depth:String(p.depthM)}));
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
  if(ship&&follow&&Math.abs(lastCenter-now)>.5){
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
  $('radarNote').textContent='레이더 · 선수 위';
}
async function init(){
  [data,gps,meters,ais]=await Promise.all(['session','gps','instruments','ais'].map(k=>get('/'+k+'.json'+(k==='ais'?'?v=2':''))));
  points=data.tracks.flatMap(t=>t.points).filter(p=>p.error!=null).sort((a,b)=>a.time-b.time);
  const ordered=[...points].sort((a,b)=>b.error-a.error);
  peak=ordered[0];overlap=ordered.find(p=>which(p.time)>=0);
  setup();
  setupExperiment();
  window.addEventListener('hashchange',()=>{
    if(location.hash==='#peak')focusPoint(peak);
    if(location.hash==='#compare'&&overlap)focusPoint(overlap);
    if(location.hash==='#detour'){seek(data.clips[0].start+810);reviewNext(true)}
    if(location.hash==='#fsd'){seek(data.clips[2].start+1);$('engine').value='live';setPlaying(true)}
    if(location.hash==='#hit'){seek(data.clips[2].start);reviewNext()}
    if(location.hash==='#start'){setPlaying(false);seek(data.start)}
  });
  const hash=location.hash;
  const start=hash==='#detour'?data.clips[0].start+810:['#fsd','#hit'].includes(hash)?data.clips[2].start+1:hash==='#start'?data.start:hash==='#peak'?peak.time:hash==='#compare'&&overlap?overlap.time:data.clips[0].start;
  seek(start);
  setupMap().catch(()=>error('지도 초기화에 실패했습니다. 영상과 계기 재생은 가능합니다.'));
  if(hash==='#hit')reviewNext();
  if(hash==='#detour')reviewNext(true);
  if(!['#peak','#compare','#start','#hit','#detour'].includes(hash))setPlaying(true);
  requestAnimationFrame(loop);
}
init().catch(e=>error('기록을 열 수 없습니다. '+e.message));
