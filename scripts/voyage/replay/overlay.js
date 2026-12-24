'use strict';
// Only the fixed reference and the current ship fix enter this calculation.
const F=typeof module==='undefined'?Fusion:require('./fusion.js');
const rad=Math.PI/180;
function trialPath(ship,ref,heading){
  if(!ship||!Number.isFinite(heading)||ref.length<2)return null;
  const mx=111195*Math.cos(ship[1]*rad),my=111195;
  const points=ref.map(([lon,lat])=>[(lon-ship[2])*mx,(lat-ship[1])*my]);
  const segments=[];
  let distance=Infinity,along=0,total=0;
  for(let i=1;i<points.length;i++){
    const [x,y]=points[i-1],dx=points[i][0]-x,dy=points[i][1]-y;
    const len=Math.hypot(dx,dy);
    if(len<.1)continue;
    const u=Math.min(1,Math.max(0,-(x*dx+y*dy)/(len*len)));
    const d=Math.hypot(x+dx*u,y+dy*u);
    if(d<distance){distance=d;along=total+u*len}
    segments.push({x,y,dx,dy,len,start:total});
    total+=len;
  }
  if(distance>150||total-along<8)return null;
  const at=s=>{
    const part=segments.find(p=>p.start+p.len>=s)||segments.at(-1);
    const u=Math.min(1,(s-part.start)/part.len);
    return [part.x+part.dx*u,part.y+part.dy*u];
  };
  const aim=Math.min(total-along,Math.max(60,2*distance));
  const [ax,ay]=at(along+aim);
  const delta=(Math.atan2(ax,ay)/rad-heading+540)%360-180;
  const geo=[],local=[];
  // Cubic approach tangent to the bow and to the reference at the join.
  const [prevX,prevY]=at(along+aim-5);
  const tx=ax-prevX,ty=ay-prevY,tangent=Math.hypot(tx,ty)||1;
  const arm=aim/3;
  function approach(u){
    const v=1-u,w=3*u*v*v*arm,b=3*u*u*v;
    return [w*Math.sin(heading*rad)+b*(ax-arm*tx/tangent)+u**3*ax,
            w*Math.cos(heading*rad)+b*(ay-arm*ty/tangent)+u**3*ay];
  }
  for(let s=0;s<=Math.min(total-along,360);s+=2){
    const [x,y]=s<aim&&Math.abs(delta)<75?approach(s/aim):at(along+s);
    geo.push([ship[2]+x/mx,ship[1]+y/my]);
    local.push([x,y]);
  }
  return {geo,local,distance,delta,aim};
}

function projectPath(path,heading,cal,y0){
  const a=(heading+cal.yaw)*rad;
  const f=480/Math.tan(cal.fov*rad/2);
  // Pinhole projection onto a level sea. y0 encodes pitch from the estimated horizon.
  const roll=(cal.roll||0)*rad,c=Math.cos(roll),s=Math.sin(roll);
  const pitch=Math.atan((y0-270)*c/f);
  return path.local.map(([e,n])=>{
    const z=e*Math.sin(a)+n*Math.cos(a),right=e*Math.cos(a)-n*Math.sin(a);
    const depth=z*Math.cos(pitch)-cal.height*Math.sin(pitch);
    if(z<1||depth<1)return null;
    const x=f*right/depth,y=f*(cal.height*Math.cos(pitch)+z*Math.sin(pitch))/depth;
    return [480+x*c-y*s,270+x*s+y*c];
  });
}

function crosses(pixels,box){
  const [,,left,top,right,bottom]=box;
  // Segment vs image rectangle. This is not a range or collision estimate.
  for(let i=1;i<pixels.length;i++){
    const a=pixels[i-1],b=pixels[i];
    if(!a||!b)continue;
    let low=0,high=1;
    for(const [axis,min,max] of [[0,left-3,right+3],[1,top-3,bottom+3]]){
      const d=b[axis]-a[axis];
      if(!d){
        if(a[axis]<min||a[axis]>max)high=-1;
      }else{
        const u=(min-a[axis])/d,v=(max-a[axis])/d;
        low=Math.max(low,Math.min(u,v));high=Math.min(high,Math.max(u,v));
      }
    }
    if(low<=high)return true;
  }
  return false;
}

// Retrospective reference only. AR200 is also the localization source.
function returnReference(session,positions){
  const points=session.tracks[1]?.points||[];
  if(!points.length)return [];
  const merged=[];
  const start=Math.min(...session.clips.filter(c=>F.leg(session,c)===1).map(c=>c.start),points[0].time);
  let cursor=0,prev=start,wasBad=true;
  function fix(t,source){
    while(cursor+1<positions.length&&positions[cursor+1][0]<=t)cursor++;
    const row=positions[cursor];
    if(!row||row[0]>t||t-row[0]>1)return;
    merged.push({time:row[0],lon:row[2],lat:row[1],source});
  }
  for(const p of points){
    const bad=p.error==null||p.error>25;
    if(bad||wasBad||p.time-prev>60){
      for(let t=merged.length?prev+5:start;t<p.time-1;t+=5)fix(t,'AR200-fill');
    }
    if(bad)fix(p.time,'AR200-replace');
    else merged.push({time:p.time,lon:p.lon,lat:p.lat,source:'Osean'});
    prev=p.time;wasBad=bad;
  }
  return merged;
}
const xy=p=>[p.lon,p.lat];
function reference(i){
  return plans[F.leg(data,data.clips[i])]?.points||(F.leg(data,data.clips[i])?($('rawRoute').checked?rawReturn:back):base);
}

const calibrations=[],cache=[],fields=['yaw','height','fov','horizon','offset'];
const plans=[null,null];
let base,back,rawReturn,seenClip=-2,lastPlan,epoch=0,active=false,result,failedUntil=0;
let sampleCanvas,pen;
const kinds=['부표','부유물','선박','해안','자선'];
let preferredSide=0;
function invalidateVision(){
  preferredSide=0;
  epoch++;result=null;failedUntil=0;
}
function loadSaved(i){
  if(cache[i])return;
  cache[i]=[];
  get('/vision-'+i+'.json').then(r=>{
    if(data.clips[i].name!==r.name||r.start!==(data.clips[i].metadataStart??data.clips[i].start))throw Error();
    cache[i]=r.frames;
    if(clip===i&&!playing)draw();
  }).catch(()=>{cache[i]=null});
}
async function detectFrame(){
  const current=epoch,t=video.currentTime;
  active=true;
  try{
    const c=sampleCanvas.getContext('2d',{willReadFrequently:true});
    c.drawImage(video,0,0,960,540);
    const res=await fetch('/detect',{method:'POST',headers:{'Content-Type':'application/octet-stream'},
      body:c.getImageData(0,0,960,540).data,signal:AbortSignal.timeout(30000)});
    if(res.status===429){if(epoch===current)failedUntil=performance.now()+180;return}
    if(!res.ok)throw Error();
    const output=await res.json();
    if(epoch===current)result={t,...output};
  }catch{
    if(epoch===current)failedUntil=performance.now()+3000;
  }finally{
    active=false;
    if(!playing)draw();
  }
}
function frameAt(seconds){
  if(data.review){
    const entry=F.recent(reviewRows[clip],seconds+1e-6,.52);
    return entry?{t:entry[0],visual:entry[3],boxes:entry[4]||[]}:null;
  }
  if($('engine').value==='off')return null;
  if($('engine').value==='saved'){
    const frames=cache[clip];
    if(!frames)return null;
    const entry=frames[prior(frames,seconds)];
    return entry&&seconds-entry[0]<.52?{t:entry[0],boxes:entry[1],device:'저장',ms:entry[2]}:null;
  }
  return result&&seconds>=result.t-.04&&seconds-result.t<=.35?result:null;
}
function calibrationAt(cal,visual){
  return {...cal,visual:cal.autoY?visual:null,roll:cal.autoY&&visual?visual[1]:0};
}
function depthAt(sync,pos){
  return data.review?F.depthField(soundings,sync,pos,depthSettings()):null;
}
function setupExperiment(){
  sampleCanvas=document.createElement('canvas');
  sampleCanvas.width=960;sampleCanvas.height=540;
  pen=$('ar').getContext('2d');
  base=(data.tracks[0]?.points||[]).map(p=>[p.lon,p.lat]);
  back=returnReference(data,gps).map(xy);
  rawReturn=(data.tracks[1]?.points||[]).map(xy);
  $('rawRoute').onchange=()=>{showPlan();draw()};
  for(const c of data.clips){
    const cal={autoY:$('autoY').checked};
    for(const id of fields)cal[id]=Number($(id).value);
    if(data.review)cal.horizon=data.review.horizons[calibrations.length];
    calibrations.push(cal);
  }
  $('sample').onclick=()=>reviewNext(false,true,false,true);
  $('match').onclick=()=>reviewNext(false,true,true);
  $('turn').onclick=()=>{
    let best=0,at;
    for(const row of meters){
      const t=row[0],i=which(t),after=meters[prior(meters,t+20)];
      if(i<0||which(t+20)!==i||!Number.isFinite(row[3])||!Number.isFinite(after?.[3]))continue;
      const change=Math.abs((row[3]-after[3]+540)%360-180);
      if(change>best){best=change;at=t}
    }
    if(at){setPlaying(false);autoFollow(true);seek(at)}
  };
  $('pathOn').onchange=$('coast').onchange=()=>draw();
  $('engine').onchange=()=>{invalidateVision();if(clip>=0&&$('engine').value==='saved')loadSaved(clip);draw()};
  $('review').onclick=()=>reviewNext();
  $('nextAvoid').onclick=()=>reviewNext(true);
  $('example').onclick=()=>reviewNext(true,true);
  for(const key of ['corridor','beam','extra'])$(key).onchange=()=>{
    if(key!=='corridor'&&(!$(key).value||!$(key).checkValidity()))$(key).value=$(key).defaultValue;
    preferredSide=0;draw();
  };
  $('leg').onchange=showPlan;
  $('resetPlan').onclick=()=>{plans[$('leg').value]=null;showPlan();draw()};
  $('plan').onchange=async()=>{
    const leg=$('leg').value,file=$('plan').files[0];if(!file)return;
    try{
      if(file.size>2000000)throw Error();
      const xml=new DOMParser().parseFromString(await file.text(),'application/xml');
      const routes=xml.getElementsByTagNameNS('*','rte');
      if(xml.querySelector('parsererror')||routes.length!==1)throw Error();
      const parsed=Array.from(routes[0].getElementsByTagNameNS('*','rtept'),node=>{
        const lon=Number(node.getAttribute('lon')||NaN),lat=Number(node.getAttribute('lat')||NaN);
        if(!(Math.abs(lat)<=90&&Math.abs(lon)<=180))throw Error();
        return [lon,lat];
      });
      if(parsed.length<2||parsed.length>5000)throw Error();
      plans[leg]={points:parsed,name:file.name};showPlan();draw();
    }catch{$('plan').value='';$('planInfo').textContent='경로 변경 실패 · 단일 rte와 경유지 2~5,000개가 필요합니다.'}
  };
  for(const id of [...fields,'autoY'])$(id).onchange=()=>{
    const cal=calibrations[clip];
    if(!cal)return;
    if(id==='autoY')cal.autoY=$(id).checked;
    else{
      if(!$(id).value||!$(id).checkValidity())$(id).value=cal[id];
      cal[id]=Number($(id).value);
    }
    draw();
  };
  video.addEventListener('seeked',()=>draw());
  video.addEventListener('loadeddata',()=>draw());
  setInterval(()=>{
    if(clip<0||document.hidden)return;
    if(!playing&&failedUntil&&performance.now()>=failedUntil){failedUntil=0;draw()}
    if($('engine').value==='live'&&!active&&performance.now()>=failedUntil&&video.readyState>=2&&!video.seeking&&
        (!result||Math.abs(result.t-video.currentTime)>.025))detectFrame();
  },120);
}
function showPlan(){
  const active=plans[$('leg').value];
  $('plan').value='';
  $('planInfo').textContent=active?active.name+' · '+active.points.length+'개 경유지':$('leg').value==='0'?'출항 GPX':$('rawRoute').checked?'복귀 원본':'복귀 GPX + AR200';
}
function caption(text,x,y,color){
  pen.font='bold 17px -apple-system, sans-serif';
  const w=pen.measureText(text).width+18;
  x=Math.max(1,Math.min(959-w,x));y=Math.max(1,Math.min(510,y));
  pen.fillStyle='#041421e0';pen.fillRect(x,y,w,28);
  pen.fillStyle=color;pen.fillText(text,x+9,y+20);
}
function trace(pixels){
  pen.beginPath();
  let visible=false;
  for(const p of pixels){
    if(!p){visible=false;continue}
    if(visible)pen.lineTo(...p);else pen.moveTo(...p);
    visible=true;
  }
  pen.lineJoin='round';pen.lineCap='round';
  for(const [color,w] of [['#082556c9',11],['#228aff',7],['#c3f7ff',2]]){
    pen.lineWidth=w;pen.strokeStyle=color;pen.stroke();
  }
}
function drawExperiment(pos,vals,sync){
  pen.clearRect(0,0,960,540);
  let cal=calibrations[clip];const leg=F.leg(data,data.clips[clip]);
  if(clip!==seenClip){
    seenClip=clip;
    for(const id of [...fields,'autoY'])$(id).disabled=!cal;
    if(cal){
      $('leg').value=String(leg);showPlan();
      for(const id of fields)$(id).value=cal[id];
      $('autoY').checked=cal.autoY;
      if($('engine').value==='saved')loadSaved(clip);
    }
  }
  const plan=plans[leg]?.points;
  $('rawRoute').disabled=!leg||Boolean(plan);
  const ref=reference(clip);
  const heading=Number.isFinite(vals[3])&&Number.isFinite(vals[12])?(vals[3]+vals[12]+360)%360:null;
  const enabled=cal&&$('pathOn').checked;
  const path=enabled?trialPath(pos,ref,heading):null;
  if(ready){
    // The historical reference often duplicates the recorded track.
    const activePlan=enabled&&(plan||$('fullTrial').checked)?ref:null;
    if(activePlan!==lastPlan){
      map.getSource('trial').setData(fc(activePlan?.length>=2?[line(activePlan)]:[]));
      lastPlan=activePlan;
    }
    map.getSource('aim').setData(fc(path?[line(path.geo)]:[]));
  }
  $('check').textContent='';$('depthNote').textContent='경로 대기';
  const sensors=F.sample(sync,pos,vals,ais,echoes);
  const chart=coast(pos);
  renderSensors(pos,sensors);
  const opts={sensors,chart,depth:depthAt(sync,pos),beam:Number($('beam').value)||3.6,extra:Number($('extra').value)||1.5,requireRadar:!!data.review,priorSide:$('engine').value==='live'?preferredSide:0};
  if(!cal||video.readyState<2||video.seeking||Math.abs(video.currentTime-(now-data.clips[clip].start))>.45){
    drawAvoidance(null,{},null,null,opts);
  }
  $('mode').textContent=cal?(plan?'계획 GPX':leg?$('rawRoute').checked?'시험 · 복귀 GPX 원본':'시험 · 복귀 GPX + AR200':'시험 · 출항 GPX'):'영상 공백';
  $('vision').textContent='';
  if(!cal)return;
  if(video.readyState<2||video.seeking||Math.abs(video.currentTime-(now-data.clips[clip].start))>.45){
    $('vision').textContent='프레임 대기';return;
  }
  const frame=frameAt(now-data.clips[clip].start),boxes=frame?.boxes||[];
  if(data.review)cal=calibrationAt(cal,frame?.visual);
  const {auto,y0}=horizonEstimate(cal,boxes);
  const lost=data.review&&cal.autoY&&!auto;
  const projected=path?projectPath(path,heading,cal,y0):[];
  const cut=path&&!lost?F.visibleEnd(path.local,projected,y0,chart,cal.roll):0;
  if(data.review&&!lost&&$('boundary').checked){
    pen.save();pen.strokeStyle='#73f7e4';pen.lineWidth=1.5;pen.setLineDash([9,6]);
    pen.beginPath();pen.moveTo(0,F.horizonY(0,y0,cal.roll));pen.lineTo(960,F.horizonY(960,y0,cal.roll));pen.stroke();pen.restore();
  }
  const pixels=projected.slice(0,cut);
  const inView=pixels.some(p=>p&&p[0]>=0&&p[0]<960&&p[1]>=0&&p[1]<540);
  if(inView)trace(pixels);
  const gate=!data.review&&path&&auto&&chart?.opening(path.local,heading+cal.yaw,cal.fov);
  if(gate&&inView){
    const x=deg=>480+Math.tan(deg*rad)*480/Math.tan(cal.fov*rad/2);
    const mid=x(gate.bearing),l=Math.max(5,x(gate.left)),r=Math.min(954,x(gate.right));
    const y=y0-13;
    pen.save();pen.strokeStyle='#8affee';pen.lineWidth=3;
    pen.beginPath();
    for(const [p,d] of [[l,1],[r,-1]]){
      pen.moveTo(p,y);pen.lineTo(p,y-19);pen.lineTo(p+12*d,y-19);
    }
    pen.stroke();pen.fillStyle='#79ffde';
    pen.beginPath();pen.moveTo(mid-8,y-16);pen.lineTo(mid+8,y-16);pen.lineTo(mid,y-4);pen.fill();
    caption('지도상 수로 방향',mid-75,y-52,'#81ffe7');pen.restore();
    $('sea').textContent='계획선 전방 · 지도상 수로';
  }
  const evaluation={path,heading,auto,y0,hits:boxes.filter(b=>b[0]<3&&crosses(projected,b))};
  const out=(frame||data.review)?inspectCorridor(evaluation,boxes,cal,opts):null;
  if(out)out.cut=Math.min(cut,out.limit??cut);
  if(data.review){
    const d=out.choice?.depth||out.depth;
    const note=$('depthNote');
    note.className=d?.ok?'mint':'amber';
    if(d)note.textContent='필요 수심 '+num(d.required)+' m · '+(!d.covered?'주변 수심 미확인':(out.choice?'우회':'기준선')+' 주변 최저 '+num(d.min)+' m'+(d.shallow?' · 수심 부족':''));
  }
  if(out?.matched)$('scan').textContent+=' · 영상 일치 '+out.matched;
  if(out?.hazards)$('forecast').textContent+=' · 경로 간섭 '+out.hazards;
  preferredSide=out?.choice?.side||0;
  drawAvoidance(pos,evaluation,out,cal,opts);
  const message=!enabled?'시험선 꺼짐':!pos||heading===null?'위치·방위 공백':!path?'경로 끝 또는 범위 밖':
    (inView?'':'화각 밖 · ')+(path.delta<0?'좌 ':'우 ')+num(Math.abs(path.delta))+'° · 경로까지 '+num(path.distance)+' m';
  caption(kst(sync)+'  '+message,14,14,'#bcf1ff');
  caption($('mode').textContent+' · '+(lost?'수평선 미확인':cal.visual?(cal.visual[3]==='held'?'직전 경계 유지':'수면 경계 추정'):auto?'해안 기준':'수동 Y')+' · 모의 계산',14,497,'#ffe1a5');
  const hits=[];
  let count=0;
  const used=[];
  for(const box of boxes){
    const [kind,confidence,x,y,u,v]=box;
    if(kind>=3&&!$('coast').checked)continue;
    const obj=out?.objects.find(o=>o.box===box);
    const conflict=obj&&out.hits.has(obj);
    const hit=kind<3&&inView&&crosses(projected,box);
    if(hit)hits.push(kinds[kind]);
    if(kind<3)count++;
    const color=hit||conflict?'#ff6066':kind>=3?'#8fe0cf':'#ffcf60';
    pen.strokeStyle=color;pen.lineWidth=2.5;
    pen.strokeRect(x-2,y-2,u-x+4,v-y+4);
    let ly=y-33;
    const labelX=Math.min(x,762);
    while(ly>30&&used.some(([a,b])=>Math.abs(labelX-a)<198&&Math.abs(ly-b)<28))ly-=29;
    used.push([labelX,ly]);
    const dist=kind>=3?'':obj?(obj.source?' · '+obj.source.slice(6)+' ':' · 약 ')+Math.round(obj.distance)+'m':' · 거리 미정';
    caption((conflict?'경로 내 · ':hit?'겹침 · ':'')+kinds[kind]+' '+Math.round(confidence*100)+'%'+dist,x-2,ly,color);
  }
  if(data.review){
    $('vision').textContent=lost?'경계 미확인 · 투영 보류':auto?'경계 Y '+num(y0/5.4)+'% · 기울기 '+num(cal.roll,2)+'°'+(cal.visual[3]==='held'?' · 유지':''):'수평선 '+num(cal.horizon)+'% · 수동';
    $('check').textContent=data.review.ship?'선박 검출 '+count+'개':'레이더·AIS · 해도 수심';
  }else if(frame){
    $('vision').textContent='후보 '+count+'개 · '+frame.device.toUpperCase()+' '+frame.ms+' ms';
    $('check').textContent=hits.length?'화면상 겹침 · '+hits.join(', '):'Resonance 11s · 물체 후보';
    if(hits.length)caption('화면상 겹침 '+hits.length+'건',780,14,'#ff9393');
  }else{
    const status=$('engine').value==='off'?'인식 꺼짐':$('engine').value==='saved'?'저장 결과 대기':failedUntil>performance.now()?'추론 오류 · 재시도 중':'추론 대기';
    $('vision').textContent=status;
    caption(status,790,14,'#ffe1a5');
  }
}

function horizonEstimate(cal,boxes){
  if(cal.visual)return {auto:true,y0:cal.visual[0]};
  if('visual' in cal)return {auto:false,y0:cal.horizon*5.4};
  const coast=boxes.filter(b=>b[0]===3&&b[4]-b[2]>320&&b[5]>95&&b[5]<440)
    .sort((a,b)=>b[1]-a[1])[0];
  const auto=Boolean(cal.autoY&&coast);
  return {auto,y0:auto?coast[5]-4:cal.horizon*5.4};
}
function evaluateFrame(ship,row,ref,cal,boxes){
  const heading=Number.isFinite(row?.[3])&&Number.isFinite(row?.[12])?(row[3]+row[12]+360)%360:null;
  const path=trialPath(ship,ref,heading);
  const {auto,y0}=horizonEstimate(cal,boxes);
  const pixels=path?projectPath(path,heading,cal,y0):[];
  return {heading,path,y0,auto,hits:boxes.filter(b=>b[0]<3&&crosses(pixels,b))};
}
async function reviewNext(detour=false,global=false,match=false,sample=false){
  if(!global&&clip<0)return;
  setPlaying(false);
  const b=$(sample?'sample':match?'match':detour?global?'example':'nextAvoid':'review'),label=b.textContent;
  const startEpoch=epoch;
  b.disabled=true;b.textContent='분석 중';
  try{
    const indices=global?data.clips.map((_,i)=>i):[clip];
    let best=-Infinity,stamp=null;
    for(const i of indices){
      const c=data.clips[i],ref=reference(i);
      if(!data.review&&!cache[i]?.length){
        const parsed=await get('/vision-'+i+'.json');
        if(parsed.name!==c.name||parsed.start!==(c.metadataStart??c.start))throw Error();
        cache[i]=parsed.frames;
      }
      const rows=data.review?reviewRows[i]:cache[i],first=global?0:prior(rows,now-c.start+1)+1;
      for(let k=0;k<rows.length;k++){
        if(k%160===0)await new Promise(resolve=>setTimeout(resolve,0));
        if(epoch!==startEpoch)return;
        const [t,observations,,visual,shipBoxes]=rows[(first+k)%rows.length];
        const cal=data.review?calibrationAt(calibrations[i],visual):calibrations[i];
        const boxes=data.review?(shipBoxes||[]):observations;
        const time=c.start+t+cal.offset;
        const ship=F.recent(gps,time,2),row=F.recent(meters,time,1);
        if(!ship||!row)continue;
        const e=evaluateFrame(ship,row,ref,cal,boxes);
        let score=0;
        if(match||detour){
          const sensors=F.sample(time,ship,row,ais,echoes);
          const o=inspectCorridor(e,boxes,cal,{beam:+$('beam').value,extra:+$('extra').value,sensors,chart:coast(ship),depth:depthAt(time,ship),requireRadar:!!data.review});
          if(match?!o.matched:!o.choice)continue;
          score=Math.max(0,...o.objects.filter(x=>match?x.source:o.hits.has(x)).map(x=>x.box[1]))+(o.matched?1:0);
        }else if(sample){
          score=Math.max(0,...boxes.filter(x=>x[0]<3).map(x=>x[1]));
          if(!score)continue;
        }else if(!e.hits.length)continue;
        if(!global||match){
          const wait=c.start+t-now;
          if(match)score=-(wait>1?wait:wait+data.end-data.start);
          else{stamp=c.start+t;break}
        }
        if(score>best){best=score;stamp=c.start+t}
      }
    }
    if(stamp!=null){
      if(detour)$('corridor').checked=true;
      $('pathOn').checked=true;if(!data.review)$('engine').value='saved';autoFollow(true);
      seek(stamp+.001);
      if(data.review)showDecks();
    }else b.textContent='해당 후보 없음';
  }catch{b.textContent='저장 결과 없음'}
  finally{
    if(b.textContent==='분석 중'){b.textContent=label;b.disabled=false}
    else setTimeout(()=>{b.disabled=false;b.textContent=label},2000);
  }
}
if(typeof module!=='undefined')module.exports={calibrationAt,returnReference,trialPath,projectPath,crosses,evaluateFrame};

// All new paths use the same lens projection and time sample as the blue reference.
const planner=typeof module==='undefined'?Avoidance:require('./avoidance.js');
function inspectCorridor(e,boxes,cal,options={}){
  const {path,heading,y0,auto}=e;
  const project=local=>projectPath({local},heading,cal,y0);
  const beam=options.beam??3.6,extra=options.extra??1.5;
  const enabled=(!cal.autoY||auto)&&Number.isFinite(heading);
  const unknown=boxes.filter(b=>b[0]<3&&!planner.measure(b,heading,cal,y0));
  // Only assess the viewable part. Near blind water is not classified as clear.
  function visible(local,pad){
    if(options.chart&&!options.chart.strip(local,pad))return false;
    const stations=planner.stations(local);
    for(const amount of [-pad,0,pad]){
      const pixels=project(planner.shift(stations,amount)).slice(4);
      if(!pixels.length||pixels.some(p=>!p||p[0]<0||p[0]>960||p[1]<F.horizonY(p[0],y0,cal.roll)+3||p[1]>540))return false;
      if(unknown.some(box=>crosses(pixels,box)))return false;
      for(const [x,y] of pixels){
        if(boxes.some(([k,,l,t,r,b])=>k===3&&x>=l&&x<=r&&y>=t&&y<=b))return false;
      }
    }
    return true;
  }
  const result=planner.calculate(path,heading,cal,enabled?y0:NaN,boxes,{
    beam,extra,depth:options.depth,sensors:options.sensors,priorSide:options.priorSide,visible,
    unknownConflict:e.hits.some(box=>unknown.includes(box))
  });
  result.matched=result.objects.filter(o=>o.source).length;
  result.hazards=[...result.hits].filter(o=>o.source&&o.source!=='DEPTH').length;
  if(result.depth?.shallow&&!result.choice)result.reason='수심 부족 · 우회 미확보';
  if(path&&options.chart&&!options.chart.strip(path.local.slice(0,91),result.pad)){
    result.choice=null;result.reason='지도상 육지 또는 수면 경계';
  }
  if(options.requireRadar&&options.sensors?.radarAge==null){
    result.choice=null;result.reason='레이더 공백 · 시험선만 표시';
  }
  if(!enabled){result.choice=null;result.reason='수평선·방위 미확인'}
  if(path&&Math.abs(path.delta)>=75){result.choice=null;result.reason='진입각 범위 초과'}
  return result;
}
function drawStrip(local,heading,cal,y0,beam,extra){
  const steps=planner.stations(local);
  const edge=width=>projectPath({local:planner.shift(steps,width)},heading,cal,y0);
  const center=edge(0),left=edge(-beam/2),right=edge(beam/2);
  const outer=[edge(-beam/2-extra),edge(beam/2+extra)];
  let lo=center.findIndex((p,i)=>p&&p[1]<760&&left[i]&&right[i]&&outer.every(a=>a[i]));
  if(lo<0)return;
  let hi=lo;
  while(hi<center.length&&center[hi]&&left[hi]&&right[hi]&&outer.every(a=>a[hi]))hi++;
  function stroke(points,color,width,dash=[]){
    pen.beginPath();pen.setLineDash(dash);
    for(const p of points.slice(lo,hi))pen.lineTo(...p);
    pen.strokeStyle=color;pen.lineWidth=width;pen.stroke();
  }
  pen.save();pen.lineJoin='round';pen.lineCap='round';
  pen.beginPath();
  for(const p of left.slice(lo,hi).concat(right.slice(lo,hi).reverse()))pen.lineTo(...p);
  pen.fillStyle='#ff45ae50';pen.fill();
  for(const border of outer)stroke(border,'#ffd5ee',1.8,[7,5]);
  for(const border of [left,right])stroke(border,'#ff78c3',2.4);
  stroke(center,'#310e28',7);stroke(center,'#ff45ae',4);
  pen.restore();
}
function drawAvoidance(pos,e,out,cal,opts){
  const {heading,y0,path}=e,choice=out?.choice;
  const active=$('corridor').checked;
  if(ready){
    const lonScale=pos?111195*Math.cos(pos[1]*rad):1;
    const lngLat=([x,y])=>[pos[2]+x/lonScale,pos[1]+y/111195];
    map.getSource('bypass').setData(fc(active&&choice?[line(choice.local.map(lngLat))]:[]));
    map.getSource('contacts').setData(fc(pos&&out?out.objects.map(o=>point(lngLat(o.center),{blocked:out.hits.has(o)})):[]));
  }
  if(active&&path&&out){
    if(choice){
      const visible=F.visibleEnd(choice.local,projectPath(choice,heading,cal,y0),y0,opts.chart,cal.roll);
      drawStrip(choice.local.slice(0,visible),heading,cal,y0,opts.beam,opts.extra);
    }
    else if(!out.hits.size&&out.reason==='추정 범위 내 간섭 미검출'){
      drawStrip(path.local.slice(0,out.cut),heading,cal,y0,opts.beam,opts.extra);
    }
  }
  const sorted=(out?.objects||[]).slice().sort((a,b)=>Number(out.hits.has(b))-Number(out.hits.has(a))||a.distance-b.distance);
  const o=sorted[0];
  $('rangeNote').textContent=o?(out.hits.has(o)?'경로 내 ':'최근접 ')+kinds[o.box[0]]+' 후보 약 '+num(o.distance,0)+' m · ±4px 적용 시 '+Math.floor(o.near)+'–'+Math.ceil(o.far)+' m':'단안 거리 추정 대기';
  const hold=out&&(out.depth&&!out.depth.ok||out.reason?.startsWith('수평선')||out.hits.size||out.reason==='경로상 거리 미정'||out.reason?.startsWith('지도상')||out.reason?.startsWith('레이더 공백'));
  const status=!out?'계산 대기':choice?(choice.side<0?'좌현':'우현')+' 우회 후보 · '+choice.width+' m 편위 · '+Math.round(choice.finish)+' m 후 복귀':(hold?'보류 · ':'')+out.reason;
  $('avoidNote').textContent=status;
  $('avoidNote').className=choice?'pink':hold?'amber':'';
  if(choice||hold)caption(status,14,50,choice?'#ff9fda':'#ffbe83');
}
if(typeof module!=='undefined')module.exports.inspectCorridor=inspectCorridor;
