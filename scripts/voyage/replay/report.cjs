// Offline review at the same PTS, thresholds and calibration as the default UI.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const F=require('./fusion.js');
const {evaluateFrame,returnReference,inspectCorridor}=require('./overlay.js');
const [folder,output,routeOutput]=process.argv.slice(2);
function read(file){
  const b=fs.readFileSync(path.join(folder,file));
  return JSON.parse(file.endsWith('.gz')?zlib.gunzipSync(b):b);
}
const session=read('session.json'),gps=read('gps.json.gz'),sensors=read('instruments.json.gz');
const chart=F.shore(read('coast.json'),zlib.gunzipSync(fs.readFileSync(path.join(folder,'water.bin.gz'))));
const ais=read('ais.json.gz'),echoes=read('echoes.json.gz');
const ref=session.tracks[0].points.map(p=>[p.lon,p.lat]);
const raw=routeOutput==='--raw';
const back=raw?(session.tracks[1]?.points||[]):returnReference(session,gps);
if(!raw)console.log('return sources',Object.fromEntries(['Osean','AR200-fill','AR200-replace'].map(s=>[s,back.filter(p=>p.source===s).length])));
const cal={height:2,fov:80,yaw:0,autoY:true,horizon:57};
const types=['buoy','floating_debris','other_vessel','shoreline','yacht_part'];
const csv=[['영상','원본 프레임(0부터)','PTS초','KST','선박수신Unix초','위도','경도','진북선수방위','시험경로','경로까지m','목표상대각','수평선기준','Ypx','추론ms','모델후보','신뢰도','왼쪽px','위px','오른쪽px','아래px','화면겹침','추정거리m','접점+4px거리m','접점-4px거리m','경로내','판정','편위m','복귀지점m','출처','보정초','레이더근접m','AIS근접m','AIS최근접예측m','센서간섭수','레이더시차초','레이더예측수','AIS예측수']];
let g=0,m=0;
for(const [i,c] of session.clips.entries()){
  const file=read('vision-'+i+'.json');
  if(file.start!==(c.metadataStart??c.start)||file.name!==c.name||file.frames.length!==Math.ceil(c.frames/30))throw Error('Wrong video');
  const leg=F.leg(session,c);
  const route=leg?back.map(p=>[p.lon,p.lat]):ref;
  const stats={samples:file.frames.length,projected:0,candidates:0,overlaps:0,matched:0,radio:0,ranged:0,blocked:0,detours:0,framesByClass:{}};
  for(const [j,[pts,boxes,ms]] of file.frames.entries()){
    const t=c.start+pts;
    while(g+1<gps.length&&gps[g+1][0]<=t)g++;
    while(m+1<sensors.length&&sensors[m+1][0]<=t)m++;
    const ship=t-gps[g][0]<2&&gps[g][0]<=t?gps[g]:null;
    const row=t-sensors[m][0]<1&&sensors[m][0]<=t?sensors[m]:null;
    const {path:trial,heading,y0,auto,hits}=evaluateFrame(ship,row,route,cal,boxes);
    const signals=F.sample(t,ship,row,ais,echoes);
    const out=inspectCorridor({path:trial,heading,y0,auto,hits},boxes,cal,{sensors:signals,chart:chart(ship)});
    if(out.matched)stats.matched++;
    if(out.hazards)stats.radio++;
    const details=[c.start-(c.metadataStart??c.start),signals.radar[0]?.distance.toFixed(1),signals.ais[0]?.distance.toFixed(1),signals.ais[0]?.cpa?.toFixed(1),out.hazards,signals.radarAge?.toFixed(2),signals.radar.filter(o=>o.velocity).length,signals.ais.filter(o=>o.velocity).length];
    details[0]=details[0].toFixed(1);
    if(out.objects.length)stats.ranged++;
    if(out.hits.size)stats.blocked++;
    if(out.choice)stats.detours++;
    const decision=out.choice?[out.choice.side<0?'좌현 후보':'우현 후보',out.choice.width,Math.round(out.choice.finish)]:[out.reason,null,null];
    if(trial)stats.projected++;
    if(boxes.some(b=>b[0]<3))stats.candidates++;
    if(hits.length)stats.overlaps++;
    for(const k of new Set(boxes.map(b=>types[b[0]])))stats.framesByClass[k]=(stats.framesByClass[k]||0)+1;
    const kst=new Date((t+32400)*1000).toISOString().slice(0,-1)+'+09:00';
    const info=[i+1,j*30,pts,kst,...(ship||[null,null,null]),heading?.toFixed(2),leg?raw?'복귀 GPX 원본':'복귀 GPX + AR200':'출항 GPX',trial?.distance.toFixed(2),trial?.delta.toFixed(2),auto?'해안 추정':'기본값',y0.toFixed(1),ms];
    if(!boxes.length)csv.push([...info,...Array(11),...decision,null,...details]);
    for(const b of boxes){
      const o=out.objects.find(o=>o.box===b);
      csv.push([...info,types[b[0]],...b.slice(1),b[0]<3&&trial?Number(hits.includes(b)):null,
        o?.distance.toFixed(1),o?.near.toFixed(1),o?.far.toFixed(1),o&&trial?Number(out.hits.has(o)):null,...decision,o?.source||(o?"VIDEO":null),...details]);
    }
  }
  console.log(i+1,stats);
}
fs.writeFileSync(output,'\uFEFF'+csv.map(r=>r.join(',')).join('\r\n')+'\r\n',{mode:0o600,flag:'wx'});

if(routeOutput&&!raw){
  const rows=back.map(p=>'<rtept lat="'+p.lat+'" lon="'+p.lon+'"><time>'+new Date(p.time*1000).toISOString()+'</time><name>'+p.source+'</name></rtept>');
  fs.writeFileSync(routeOutput,'<?xml version="1.0" encoding="UTF-8"?>\n<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1" creator="OCC-Net"><rte><name>복귀 항적 기반 모의 시험 전용</name>\n'+rows.join('\n')+'\n</rte></gpx>\n',{mode:0o600,flag:'wx'});
}
