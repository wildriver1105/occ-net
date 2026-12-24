// Independent sensor baseline at the sampled video PTS. FarmNet points never enter planning.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const F=require('./fusion.js');
const {returnReference,evaluateFrame,inspectCorridor}=require('./overlay.js');
const [folder,output]=process.argv.slice(2);
function read(name){
  const buf=fs.readFileSync(path.join(folder,name));
  return JSON.parse(name.endsWith('.gz')?zlib.gunzipSync(buf):buf);
}
const session=read('session.json'),gps=read('gps.json.gz'),meters=read('instruments.json.gz');
const ais=read('ais.json.gz'),echoes=read('echoes.json.gz');
const xy=p=>[p.lon,p.lat],routes=session.tracks.map(tr=>tr.points.map(xy));
const back=returnReference(session,gps).map(xy);
const cal={height:2,fov:80,yaw:0,autoY:false,horizon:57};
const kst=t=>new Date(Math.round((t+32400)*1000)).toISOString().slice(0,-1)+'+09:00';
const table=['clip,frame,pts_s,kst,unix,leg,lat,lon,gps_age_s,instrument_age_s,hdg_true_deg,sog_kn,cog_deg,roll_deg,pitch_deg,wind_kn,depth_m,raw_ref_m,corrected_ref_m,radar_age_s,ais_age_s,radar_count,ais_count,radar_ais_matches,nearest_radar_m,nearest_ais_m,nearest_ais_cpa60_m,nearest_ais_tcpa60_s,raw_hits,corrected_hits,corrected_radar_hits,corrected_ais_hits'];
for(const [i,c] of session.clips.entries()){
  const samples=read('farmnet-'+i+'.json'),leg=F.leg(session,c);
  if(samples.length!==Math.ceil(c.frames/30))throw Error('Missing frame samples');
  for(const [j,[pts]] of samples.entries()){
    const t=c.start+pts,g=F.recent(gps,t,2),m=F.recent(meters,t,1),q=F.sample(t,g,m,ais,echoes);
    function evaluate(route){
      const ev=evaluateFrame(g,m,route||[],cal,[]);
      const out=ev.path?inspectCorridor(ev,[],cal,{sensors:q}):null;
      return {heading:ev.heading,distance:ev.path?.distance,hits:out?[...out.hits]:null};
    }
    const raw=evaluate(routes[leg]),corrected=leg?evaluate(back):raw;
    const vals=[i+1,j*30,pts,kst(t),t,leg?'복귀':'출항',g?.[1],g?.[2],g?t-g[0]:null,m?t-m[0]:null,
      corrected.heading,...[1,2,4,5,6,8].map(k=>m?.[k]),raw.distance,corrected.distance,
      q.radarAge,q.aisAge,q.radar.length,q.ais.length,q.radar.filter(p=>p.source==='RADAR+AIS').length,
      q.radar[0]?.distance,q.ais[0]?.distance,q.ais[0]?.cpa,q.ais[0]?.tcpa,raw.hits?.length,corrected.hits?.length,
      ...['RADAR','AIS'].map(k=>corrected.hits?.filter(o=>o.source.includes(k)).length)];
    table.push(vals.map(v=>typeof v==='number'?Number(v.toFixed(7)):v).join(','));
  }
}
fs.writeFileSync(output,'\ufeff'+table.join('\r\n')+'\r\n',{mode:0o600,flag:'wx'});
