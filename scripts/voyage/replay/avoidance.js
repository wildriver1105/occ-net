'use strict';
// Monocular replay only. Coordinates are metres east and north from the camera.
const fusion=typeof module==='undefined'?Fusion:require('./fusion.js');
const Avoidance=(()=>{
  const rad=Math.PI/180;
  const norm=([x,y])=>Math.hypot(x,y);
  const clamp=t=>Math.max(0,Math.min(1,t));
  const smooth=t=>clamp(t)**2*(3-2*clamp(t));
  function contact(u,v,heading,cal,y0){
    const f=480/Math.tan(cal.fov*rad/2);
    const roll=(cal.roll||0)*rad,c=Math.cos(roll),s=Math.sin(roll);
    const x0=u-480,y=v-270;
    u=480+x0*c+y*s;v=270+y*c-x0*s;
    const pitch=Math.atan((y0-270)*c/f),a=(heading+cal.yaw)*rad;
    const h=(v-270)/f;
    const d=h*Math.cos(pitch)-Math.sin(pitch);
    if(d<=0)return null;
    const depth=cal.height/d;
    const z=depth*(Math.cos(pitch)+h*Math.sin(pitch)),x=(u-480)/f*depth;
    return [z*Math.sin(a)+x*Math.cos(a),z*Math.cos(a)-x*Math.sin(a)];
  }
  function measure(box,heading,cal,y0){
    const [kind,,left,top,right,bottom]=box;
    if(kind>2||!Number.isFinite(heading)||!Number.isFinite(y0)||
       bottom-fusion.horizonY((left+right)/2,y0,cal.roll)<12||bottom>=538||left<=1||right>=959||right<=left||bottom<=top)return null;
    const u=(left+right)/2;
    const center=contact(u,bottom,heading,cal,y0);
    const a=contact(u,bottom+4,heading,cal,y0),b=contact(u,bottom-4,heading,cal,y0);
    if(!center||!a||!b||norm(center)>120||norm(a)<3||norm(b)>150)return null;
    const edge=contact(right+2,bottom-4,heading,cal,y0);
    const other=contact(left-2,bottom-4,heading,cal,y0);
    if(!edge||!other)return null;
    const radius=Math.max(kind===2?1:.35,...[edge,other].map(p=>Math.hypot(p[0]-b[0],p[1]-b[1])));
    return {box,center,a,b,radius,distance:norm(center),near:norm(a),far:norm(b)};
  }
  // Distance to the capsule axis. Both the near and far contact limits matter.
  function axisDistance(p,obj){
    const dx=obj.b[0]-obj.a[0],dy=obj.b[1]-obj.a[1];
    const x=p[0]-obj.a[0],y=p[1]-obj.a[1];
    const u=clamp((x*dx+y*dy)/(dx*dx+dy*dy||1));
    return Math.hypot(x-u*dx,y-u*dy);
  }
  function stations(points){
    let s=0;
    return points.map(([x,y],i)=>{
      const a=points[Math.max(0,i-1)],b=points[Math.min(points.length-1,i+1)];
      const dx=b[0]-a[0],dy=b[1]-a[1],l=Math.hypot(dx,dy)||1;
      if(i)s+=Math.hypot(x-a[0],y-a[1]);
      return {s,x,y,nx:dy/l,ny:-dx/l};
    });
  }
  function shift(stations,amount){
    return stations.map(({s,x,y,nx,ny})=>{
      const v=typeof amount==='function'?amount(s):amount;
      return [x+v*nx,y+v*ny];
    });
  }
  // Cover the entire segment by adding half its length at the midpoint.
  function swept(points,objects,pad,quick=false,speed=null){
    const hits=new Set();
    let start=Infinity,end=0,margin=Infinity,s=0;
    for(let i=0;i<points.length;i++){
      const p=points[i],q=points[i+1]||p;
      const step=Math.hypot(q[0]-p[0],q[1]-p[1]);
      const mid=[(p[0]+q[0])/2,(p[1]+q[1])/2];
      for(const obj of objects){
        let relative=mid,uncertainty=0;
        if(obj.velocity&&speed>.25){
          const dt=(s+step/2)/speed;
          const tau=Math.min(dt,obj.horizon);
          // Cover target motion over the whole segment. After the forecast
          // horizon keep the last predicted contact, without extrapolating forever.
          relative=fusion.advance(mid,obj.velocity,-tau);
          uncertainty=norm(obj.velocity)*step/(2*speed)+tau*(obj.source.includes('AIS')?.15:.45);
        }
        const gap=axisDistance(relative,obj)-obj.radius-pad-step/2-uncertainty;
        margin=Math.min(margin,gap);
        if(gap<=0){
          if(quick)return null;
          hits.add(obj);start=Math.min(start,s);end=Math.max(end,s+step);
        }
      }
      s+=step;
    }
    return {hits,start,end,margin};
  }
  function curvatureOK(points){
    let previous=null;
    for(let i=1;i<points.length;i++){
      const a=points[i-1],b=points[i];
      const dx=b[0]-a[0],dy=b[1]-a[1],d=Math.hypot(dx,dy);
      if(d<.1)return false;
      const angle=Math.atan2(dx,dy);
      if(previous!==null&&Math.cos(angle-previous)<Math.cos(Math.min(.6,d/12)))return false;
      previous=angle;
    }
    return true;
  }
  function calculate(path,heading,cal,y0,boxes,options={}){
    const {beam=3.6,extra=1.5,priorSide=0,visible=()=>true,unknownConflict=false}=options;
    const pad=beam/2+extra;
    const objects=boxes.map(b=>measure(b,heading,cal,y0)).filter(Boolean);
    const all=fusion.combine(objects,options.sensors).concat(options.depth?.hazards||[]);
    const speed=options.sensors?.speed;
    const out={objects,all,pad,hits:new Set(),choice:null,reason:''};
    if(!path||!Number.isFinite(heading)){out.reason='계획선 대기';return out}
    const track=stations(path.local).filter(p=>p.s<=180);
    const base=shift(track,0);
    const blocked=swept(base,all,pad,false,speed);
    out.hits=blocked.hits;
    out.limit=base.length;
    out.depth=options.depth?.assess(base,pad);
    if(out.depth&&!out.depth.covered){out.reason='수심 미확인';return out}
    if(blocked.hits.size&&options.sensors&&!(speed>.25)){out.reason='자선 속도 미확인';return out}
    if(unknownConflict){out.reason='경로상 거리 미정';return out}
    if(!blocked.hits.size){out.reason='추정 범위 내 간섭 미검출';return out}
    if(blocked.start<9||track.at(-1).s-blocked.end<10){out.reason='우회·복귀 공간 부족';return out}
    let best=Infinity;
    const before=Math.min(52,blocked.start),after=Math.min(52,track.at(-1).s-blocked.end);
    for(let width=2;width<=24;width+=1){
      if(width>best+2||1.5*width/Math.min(before,after)>.68)break;
      for(const side of [-1,1]){
        const finish=Math.min(track.at(-1).s,blocked.end+after);
        const pts=shift(track,s=>side*width*smooth((s-blocked.start+before)/before)*smooth((finish-s)/after));
        const test=swept(pts,all,pad,true,speed);
        if(!test)continue;
        const depth=options.depth?.assess(pts,pad);
        if(depth&&!depth.ok)continue;
        const local=pts.slice(0,track.findIndex(p=>p.s>=finish)+1);
        if(local.length<2||!curvatureOK(local)||!visible(local,pad))continue;
        const score=width+(priorSide&&priorSide!==side?2:0)-Math.min(1,test.margin*.55);
        if(score<best){
          best=score;out.choice={local,depth,side,width,finish,margin:test.margin};
        }
      }
    }
    if(!out.choice)out.reason='폭·시야·곡률 조건 미충족';
    return out;
  }
  return {measure,calculate,stations,shift,contact,swept};
})();
if(typeof module!=='undefined')module.exports=Avoidance;
