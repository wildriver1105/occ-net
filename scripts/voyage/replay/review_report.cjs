// Re-evaluate the offline review at the original camera timestamps.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const F=require('./fusion.js');
const {returnReference,evaluateFrame,inspectCorridor,calibrationAt}=require('./overlay.js');
const [folder,output,draft='2.1',ukc='0.5',tide='0']=process.argv.slice(2);
const settings={draft:Number(draft),ukc:Number(ukc),tide:Number(tide)};
if(!Object.values(settings).every(Number.isFinite)||settings.draft<=0||settings.ukc<0)throw Error('Invalid depth settings');
const review=path.join(folder,'..','review');
function read(name,root=folder){
  const buf=fs.readFileSync(path.join(root,name));
  return JSON.parse(name.endsWith('.gz')?zlib.gunzipSync(buf):buf);
}
const s=read('session.json',review),samples=read('samples.json',review);
const chart=F.shore(read('coast.json',review),zlib.gunzipSync(fs.readFileSync(path.join(review,'water.bin.gz'))));
const soundings=s.chartTimes.map((t,i)=>[t,read('chart-'+i+'.json.gz').depth||[]]);
const gps=read('gps.json.gz'),ins=read('instruments.json.gz'),ais=read('ais.json.gz'),echo=read('echoes.json.gz');
const xy=p=>[p.lon,p.lat],ref=[s.tracks[0].points.map(xy),returnReference(s,gps).map(xy)];
const lines=[['clip','frame','pts_s','kst','boundary','y_px','roll_deg','support','draft_m','ukc_m','tide_m','required_chart_m','base_min_m','base_covered','base_shallow','detour_min_m','radar_age_s','objects','matched','sensor_hits','decision','ship_decision','shift_m','rejoin_m']];
console.log(settings,'ship',s.review.ship);
for(const [i,c] of s.clips.entries()){
  const camera={height:2,fov:80,yaw:0,autoY:s.review.automatic,horizon:s.review.horizons[i]};
  const counts={total:0,fit:0,held:0,lost:0,depthGap:0,shallow:0,detour:0,base:0,matched:0};
  for(const [j,[pts,,,visual,boxes,original]] of samples[i].entries()){
    const t=c.start+pts,ship=F.recent(gps,t,2),row=F.recent(ins,t,1);
    const sensors=F.sample(t,ship,row,ais,echo);
    const cal=calibrationAt(camera,visual),e=evaluateFrame(ship,row,ref[F.leg(s,c)],cal,boxes);
    const depth=F.depthField(soundings,t,ship,settings);
    const o=inspectCorridor(e,boxes,cal,{sensors,chart:chart(ship),depth,requireRadar:true});
    const ch=o.choice,d=o.depth,status=visual?.[3]||'lost';
    counts.total++;counts[status]++;
    if(d&&!d.covered)counts.depthGap++;
    if(d?.shallow)counts.shallow++;
    if(ch)counts.detour++;
    if(o.matched)counts.matched++;
    if(o.reason==='추정 범위 내 간섭 미검출')counts.base++;
    const decision=ch?(ch.side<0?'좌현 후보':'우현 후보'):o.reason;
    lines.push([i+1,j*30,pts,new Date((t+32400)*1000).toISOString().slice(11,-1),status,
      visual?.[0],visual?.[1],visual?.[2],draft,ukc,tide,d?.required.toFixed(2),d?.min,d?.covered,d?.shallow,ch?.depth.min,
      sensors.radarAge?.toFixed(3),boxes.filter(b=>b[0]<3).length,o.matched,o.hazards,decision,original,ch?.width,ch?.finish.toFixed(1)]);
  }
  console.log(i+1,counts);
}
fs.writeFileSync(output,'\uFEFF'+lines.map(r=>r.join(',')).join('\r\n')+'\r\n',{mode:0o600,flag:'wx'});
