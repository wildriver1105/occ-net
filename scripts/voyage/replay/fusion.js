'use strict';
// Shared between the browser and the CLI. No state carried across seeks.
const Fusion=(()=>{
  const rad=Math.PI/180,kn=.514444;
  const len=v=>Math.hypot(...v);
  const diff=(a,b)=>[a[0]-b[0],a[1]-b[1]];
  const advance=(p,v,t)=>v?[p[0]+v[0]*t,p[1]+v[1]*t]:p.slice();
  function recent(table,t,age){
    let l=0,h=table.length;
    while(l<h){const m=(l+h)>>1;if(table[m][0]<=t)l=m+1;else h=m}
    const p=table[l-1];return p&&t-p[0]<=age?p:null;
  }
  // Display geometry only. Do not bridge gaps or separate GPX legs.
  function trailSegments(rows,maxGap){
    const segments=[];
    let previous=null,segment=[];
    for(const [t,lat,lon] of rows){
      const valid=[t,lat,lon].every(Number.isFinite);
      if(!valid||previous===null||t<=previous||t-previous>maxGap){
        if(segment.length>1)segments.push(segment);
        segment=[];
      }
      if(valid)segment.push([lon,lat]);
      previous=valid?t:null;
    }
    if(segment.length>1)segments.push(segment);
    return segments;
  }
  function leg(session,c){
    if(!c)return 0;
    if(c.leg!=null)return c.leg;
    const mid=(c.start+(c.end??c.start))/2;
    return session.tracks[1]?.points[0]?.time<=mid?1:0;
  }
  function velocity(speed,cog){
    if(!Number.isFinite(speed)||speed<0||speed>=102.2||!Number.isFinite(cog)||cog<0||cog>=360)return null;
    return [Math.sin(cog*rad)*speed*kn,Math.cos(cog*rad)*speed*kn];
  }
  function target(source,center,radius,v,tag,age,horizon){
    const distance=len(center);
    return {source,center,a:center,b:center,radius,velocity:v,tag,age,distance,near:Math.max(0,distance-radius),far:distance+radius,horizon};
  }
  function uniquePairs(left,right,eligible){
    const pairs=[],counts=new Map();
    for(const a of left)for(const b of right)if(eligible(a,b)){
      pairs.push([a,b]);for(const p of [a,b])counts.set(p,1+(counts.get(p)||0));
    }
    return pairs.filter(([a,b])=>counts.get(a)===1&&counts.get(b)===1);
  }
  function sample(t,ship,row,ais,echoes){
    const a=recent(ais,t,5),r=recent(echoes,t,3.5);
    const result={t,ais:[],radar:[],obstacles:[],speed:null,spacing:r?.[1],range:r?r[1]*r[2]:null,
      radarAge:r?t-r[0]:null,aisAge:a?t-a[0]:null};
    if(!ship)return result;
    const xy=p=>[(p[0]-ship[2])*111195*Math.cos(ship[1]*rad),(p[1]-ship[1])*111195];
    const own=velocity(row?.[1],row?.[2]);
    result.speed=own?len(own):null;
    for(const p of a?.[1]||[]){
      const dt=t-p[4];
      if(!Number.isFinite(p[4])||dt<0||dt>30)continue;
      const v=velocity(p[3],p[7]);
      const center=advance(xy(p),v,dt);
      const vessel=target('AIS',center,15+dt*.3,v,p[8]||p[2],dt,60);
      if(own&&v){
        const rel=diff(v,own);
        const tcpa=Math.max(0,Math.min(60,-(rel[0]*center[0]+rel[1]*center[1])/(len(rel)**2||1)));
        vessel.tcpa=tcpa;vessel.cpa=len(advance(center,rel,tcpa));
      }
      result.ais.push(vessel);
    }
    result.ais.sort((a,b)=>a.distance-b.distance);
    for(const p of r?.[3]||[]){
      const dt=t-p[2];if(dt<0||dt>5.5)continue;
      const center=advance(xy(p),p[4],dt);
      result.radar.push(target('RADAR',center,p[3]+r[1]/2+dt*.6,p[4],p[5]?'boundary':'echo',dt,15));
    }
    result.radar.sort((a,b)=>a.distance-b.distance);
    const close=result.ais.filter(o=>o.distance<=550);
    for(const [v,e] of uniquePairs(close,result.radar,(v,e)=>e.tag==='echo'&&len(diff(e.center,v.center))<=Math.min(30,v.radius+e.radius))){
      e.velocity=v.velocity||e.velocity;e.source='RADAR+AIS';e.tag=v.tag;e.horizon=60;
    }
    result.obstacles=[...result.radar,...result.ais].filter(o=>o.distance<=185+o.radius+(o.velocity?len(o.velocity)*o.horizon:0));
    return result;
  }
  function combine(objects,sensors){
    if(!sensors)return objects;
    const signals=sensors.obstacles;
    const paired=new Set();
    for(const [o,s] of uniquePairs(objects,signals,(o,s)=>{
      if(s.tag==='boundary'||(s.source==='AIS'&&o.box[0]!==2))return false;
      const d=len(diff(o.center,s.center));
      const cos=(o.center[0]*s.center[0]+o.center[1]*s.center[1])/(o.distance*s.distance||1);
      return cos>Math.cos(5*rad)&&d<Math.min(20,s.radius+(o.far-o.near)/2)&&s.distance>=o.near-5&&s.distance<=o.far+5;
    })){
      const weight=1/(1+(2*s.radius/Math.max(1,o.far-o.near))**2);
      const center=advance(o.center,diff(s.center,o.center),weight);
      o.center=center;o.distance=len(center);o.source='VIDEO+'+s.source;o.velocity=s.velocity;o.horizon=s.horizon;
      o.radius=Math.max(o.radius,s.radius+len(diff(s.center,center)));
      o.near=Math.min(o.near,s.near);o.far=Math.max(o.far,s.far);
      paired.add(s);
    }
    return objects.concat(signals.filter(o=>!paired.has(o)));
  }
  function shore(meta,bits){
    if(bits.length*8!==meta.width*meta.height)throw Error('수면 지도 크기 불일치');
    return ship=>{
      if(!ship)return null;
      const lat=ship[1]*rad,n=2**meta.zoom;
      const x0=((ship[2]+180)*n/360-meta.x)*meta.size;
      const y0=((1-Math.asinh(Math.tan(lat))/Math.PI)*n/2-meta.y)*meta.size;
      const m=40030173*Math.cos(lat)/(n*meta.size);
      function water(x,y){
        const i=Math.floor(x0+x/m),j=Math.floor(y0-y/m);
        const k=j*meta.width+i;
        return i>=0&&j>=0&&i<meta.width&&j<meta.height&&!!(bits[k>>3]&(1<<(k&7)));
      }
      function sight([x,y]){
        const steps=Math.ceil(Math.hypot(x,y)/m);
        for(let i=1;i<=steps;i++)if(!water(x*i/steps,y*i/steps))return false;
        return true;
      }
      function strip(points,pad){
        for(let i=1;i<points.length;i++){
          const [x,y]=points[i],dx=x-points[i-1][0],dy=y-points[i-1][1];
          const l=Math.hypot(dx,dy)||1;
          for(let k=-3;k<=3;k++){
            const b=k*pad/3;
            if(!water(x+dy*b/l,y-dx*b/l))return false;
          }
        }
        return true;
      }
      // Find the contiguous mapped opening that contains the planned bearing.
      // Never pick a different branch just because it is wider.
      function opening(local,axis,fov){
        const target=local.at(-1);
        if(!target||len(target)<150||!sight(target))return null;
        const bearing=(Math.atan2(...target)/rad-axis+540)%360-180;
        if(Math.abs(bearing)>=fov/2)return null;
        function reach(offset){
          const a=(axis+offset)*rad,x=Math.sin(a),y=Math.cos(a);
          let d=0;
          while(d<1800&&water(x*d,y*d))d+=4;
          return d;
        }
        const distance=reach(bearing);
        if(distance<500)return null;
        let left=bearing,right=bearing;
        while(left> -fov/2+1&&reach(left-1)>distance*.65)left--;
        while(right<fov/2-1&&reach(right+1)>distance*.65)right++;
        if(right-left<4||right-left>=fov-4)return null;
        return {left,right,bearing,distance};
      }
      return {water,sight,strip,opening};
    };
  }
  function horizonY(x,y0,roll=0){
    return y0+(x-480)*Math.tan(roll*rad);
  }
  // Sparse chart soundings only. Check the whole beam and both allowances.
  // A shallow point anywhere inside the search radius vetoes a segment.
  function depthField(snapshots,t,ship,{draft,ukc,tide}){
    const snap=recent(snapshots,t,1200),radius=110;
    const valid=ship&&snap&&[draft,ukc,tide,ship[1],ship[2]].every(Number.isFinite)&&draft>0&&ukc>=0;
    const required=draft+ukc-tide,points=[],hazards=[];
    if(valid){
      const mx=111195*Math.cos(ship[1]*rad);
      for(const {lon,lat,depthM} of snap[1]){
        if(!Number.isFinite(depthM)||!Number.isFinite(lon)||!Number.isFinite(lat))continue;
        const center=[(lon-ship[2])*mx,(lat-ship[1])*111195];
        if(len(center)>360)continue;
        points.push([...center,depthM]);
        if(depthM<required-1e-8)hazards.push({center,a:center,b:center,radius,source:'DEPTH'});
      }
    }
    function assess(local,pad){
      let min=Infinity,covered=local.length>=2&&points.length>0;
      for(let i=1;i<local.length;i++){
        const [x,y]=local[i-1],[u,v]=local[i];
        const reach=pad+Math.hypot(u-x,v-y)/2;
        let near=Infinity;
        for(const [a,b,d] of points){
          const range=Math.hypot(a-(x+u)/2,b-(y+v)/2);
          near=Math.min(near,range);
          if(range<=radius+reach)min=Math.min(min,d);
        }
        if(near+reach>radius)covered=false;
      }
      const shallow=min<required-1e-8;
      return {covered,shallow,ok:covered&&!shallow,required,min:Number.isFinite(min)?min:null};
    }
    return {assess,hazards};
  }
  function visibleEnd(local,pixels,y0,chart,roll=0){
    let end=0;
    for(let i=1;i<local.length;i++){
      const p=pixels[i];
      if(!p)continue;
      if(p[1]<horizonY(p[0],y0,roll)+10||p[0]<0||p[0]>=960||chart&&!chart.sight(local[i]))break;
      end=i+1;
    }
    return end;
  }
  // Both inputs are fixed, comma-free exports. A ship frame may have many boxes.
  function compareReport(local,report,clips){
    const rows=local.trim().split(/\r?\n/),keys=rows.shift().split(',');
    const source=new Map();
    for(const row of rows){
      const values=row.split(',');
      source.set(values[0]+'/'+values[1],Object.fromEntries(keys.map((k,i)=>[k,values[i]===''?null:Number(values[i])])));
    }
    const lines=report.trim().split(/\r?\n/),header=lines.shift().split(',');
    if(header.length!==37||header[2]!=='PTS초'||header[29]!=='보정초')throw Error('Fusion.csv 열 형식을 확인하세요.');
    const seen=new Set(),failed=new Set(),extra=new Set(),fields=new Set();
    for(const line of lines){
      const a=line.split(','),key=a[0]+'/'+a[1],v=source.get(key);
      if(a.length!==37)throw Error('열 개수가 다른 행이 있습니다.');
      if(!v){extra.add(key);continue}
      seen.add(key);
      function check(i,expected,eps){
        const val=i===3?Date.parse(a[i]):Number(a[i]);
        const ok=expected==null?a[i]==='':a[i].trim()!==''&&Math.abs(val-expected)<=eps;
        if(!ok){failed.add(key);fields.add(header[i])}
      }
      check(2,v.pts_s,1e-6);check(3,v.unix*1000,1.1);
      check(4,v.gps_age_s==null?null:v.unix-v.gps_age_s,1e-6);
      check(5,v.lat,1e-7);check(6,v.lon,1e-7);check(7,v.hdg_true_deg,.0051);
      check(9,a[8].includes('원본')?v.raw_ref_m:v.corrected_ref_m,.0051);
      const c=clips[v.clip-1];
      check(29,c.start-(c.metadataStart??c.start),.001);
      check(30,v.nearest_radar_m,.051);check(31,v.nearest_ais_m,.051);
      check(32,v.nearest_ais_cpa60_m,.051);check(34,v.radar_age_s,.0051);
    }
    return {matched:seen.size-failed.size,mismatch:failed.size,missing:source.size-seen.size,extra:extra.size,fields:[...fields]};
  }
  return {sample,combine,advance,recent,trailSegments,leg,shore,visibleEnd,horizonY,depthField,compareReport};
})();
if(typeof module!=='undefined')module.exports=Fusion;
