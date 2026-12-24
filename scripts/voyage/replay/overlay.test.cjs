const {test}=require('node:test');
const assert=require('node:assert/strict');
const {trialPath,projectPath,crosses,returnReference,evaluateFrame}=require('./overlay.js');
const ship=[0,0,0],north=[[0,0],[0,.005]];
const cal={yaw:0,height:2,fov:80,autoY:true,horizon:57};
test('mirrored branches diverge given the same vessel position and heading',()=>{
  const a=trialPath(ship,[[0,0],[.001,.002]],0);
  const b=trialPath(ship,[[0,0],[-.001,.002]],0);
  assert.ok(a.delta>0&&b.delta<0);
  assert.ok(projectPath(a,0,cal,270)[20][0]>480);
  assert.ok(projectPath(b,0,cal,270)[20][0]<480);
});
test('no pose, distant routes and rays behind camera',()=>{
  assert.equal(trialPath(null,north,0),null);
  assert.equal(trialPath(ship,north,null),null);
  assert.equal(trialPath(ship,[[1,1],[2,2]],0),null);
  assert.ok(projectPath(trialPath(ship,north,0),180,cal,270).every(p=>!p));
});
test('screen intersections exclude own vessel and coast',()=>{
  const row=[];row[3]=8;row[12]=-8;
  const boxes=[[0,.6,470,330,492,350],[4,.9,470,330,492,350],[3,.9,0,100,960,274]];
  const r=evaluateFrame(ship,row,north,cal,boxes);
  assert.equal(r.heading,0);
  assert.deepEqual(r.hits,[boxes[0]]);
  assert.ok(!crosses([[1,0],[1,100]],[2,.9,11,12,20,50]));
});
test('return fixes come from matching timestamps and preserve original GPX',()=>{
  const points=[{time:10,error:2,lat:1,lon:2},{time:20,error:500,lat:2,lon:4}];
  const path=returnReference({tracks:[{}, {points}],clips:[{}, {start:0,leg:1}]},Array.from({length:21},(_,i)=>[i,i,0]));
  assert.deepEqual(path.map(p=>p.lat),[0,5,1,15,20]);
  assert.equal(points[1].lat,2);
});
const avoidance=require('./avoidance.js');
const {inspectCorridor}=require('./overlay.js');
test('inverse water projection recovers the contact, with yaw and pitch',()=>{
  const c={...cal,yaw:7},az=18;
  const [[x,y]]=projectPath({local:[[11,32]]},az,c,310);
  const contact=avoidance.measure([0,.8,x-3,y-7,x+3,y],az,c,310);
  assert.ok(Math.abs(contact.distance-Math.hypot(11,32))<1e-6);
  assert.ok(contact.near<contact.distance&&contact.distance<contact.far);
  assert.equal(avoidance.measure([0,.8,450,310,465,315],az,c,310),null);
  assert.equal(avoidance.measure([0,.8,450,310,465,540],az,c,310),null);
});
const obstacle=[0,.6,476,289,484,296];
const example={heading:0,y0:270,auto:true,path:trialPath(ship,north,0),hits:[obstacle]};
test('detour fully clears the contact envelope and rejoins the route',()=>{
  const r=inspectCorridor(example,[obstacle],cal);
  assert.equal(r.hits.size,1);
  assert.ok(r.choice);
  assert.equal(avoidance.swept(r.choice.local,r.objects,r.pad).hits.size,0);
  assert.deepEqual(r.choice.local[0],[0,0]);
  assert.equal(r.choice.local.at(-1)[0],0);
  const other=inspectCorridor(example,[obstacle],cal,{priorSide:-r.choice.side});
  assert.equal(other.choice.side,-r.choice.side);
});
test('withhold on near obstruction, missing horizon and obstructed alternatives',()=>{
  assert.equal(inspectCorridor(example,[[0,.7,476,410,484,430]],cal).choice,null);
  assert.equal(inspectCorridor({...example,auto:false},[obstacle],cal).choice,null);
  assert.equal(inspectCorridor(example,[obstacle,[3,.7,0,200,960,350]],cal).choice,null);
  const unknown=[2,.8,470,262,490,275];
  assert.equal(inspectCorridor({...example,hits:[unknown]},[unknown,obstacle],cal).choice,null);
});
test('hull width, lateral allowance and a second object constrain the selected side',()=>{
  const second=[0,.8,410,289,418,296];
  const other=inspectCorridor(example,[obstacle,second],cal);
  assert.ok(other.choice&&other.choice.side===1);
  const small=inspectCorridor(example,[obstacle],cal,{beam:2,extra:1});
  const big=inspectCorridor(example,[obstacle],cal,{beam:5,extra:1.5});
  assert.equal(inspectCorridor(example,[obstacle],cal,{beam:5,extra:3}).choice,null);
  assert.ok(big.choice.width>small.choice.width);
});

const fusion=require('./fusion.js');
test('AIS at the passage time, stale reports, future updates and missing pose',()=>{
  const p=[60/111195,60/111195,123,2/.514444,100,null,null,270,'vessel'];
  const row=[100,2/.514444,0];
  const at=(t,report)=>fusion.sample(t,ship,row,[[t,[report]]],[]);
  const sample=at(100,p),v=sample.ais[0];
  assert.ok(Math.abs(v.tcpa-30)<1e-6&&v.cpa<1e-6);
  const path=Array.from({length:81},(_,i)=>[0,i*2]);
  assert.equal(avoidance.swept(path,[v],3,false,2).hits.size,1);
  assert.equal(avoidance.swept(path,[v],3,false,6).hits.size,0);
  assert.equal(at(131,p).ais.length,0);
  assert.equal(at(99,p).ais.length,0);
  assert.equal(fusion.sample(100,null,row,[[100,[p]]],[]).ais.length,0);
  assert.equal(fusion.recent([[99],[102]],100,2)[0],99);
});
test('only unique camera and radar matches can influence visual distance',()=>{
  const view=()=>({center:[0,44],distance:44,near:35,far:53,radius:3,box:[0]});
  const echo=[0,40/111195,100,3,null,false];
  const sample=(t,...rows)=>fusion.sample(t,ship,null,[],[[100,8,200,rows]]);
  const fused=fusion.combine([view()],sample(100,echo));
  assert.equal(fused.length,1);
  assert.equal(fused[0].source,'VIDEO+RADAR');
  assert.ok(fused[0].distance<44&&fused[0].distance>40);
  assert.equal(fusion.combine([view()],sample(100,echo,echo)).length,3);
  assert.equal(fusion.combine([view()],sample(100,[...echo.slice(0,5),true])).length,2);
  assert.equal(sample(104,echo).obstacles.length,0);
});
test('a strip of land hides the water behind it, and out-of-map is unknown',()=>{
  const size=8,meta={width:size,height:size,size,zoom:0,x:0,y:0};
  const bits=new Uint8Array(8).fill(255);bits[2]=0;
  const s=fusion.shore(meta,bits)(ship),m=40030173/8;
  assert.ok(s.water(0,2.5*m)&&!s.sight([0,2.5*m]));
  assert.ok(!s.water(-10*m,0));
  const points=[[0,0],[0,.5*m],[0,2.5*m]],pixels=points.map(()=>[480,320]);
  assert.equal(fusion.visibleEnd(points,pixels,270,s),2);
});
test('sensor-only review withholds a corridor during radar gaps or over mapped land',()=>{
  const manual={...cal,autoY:false};
  const view={...example,auto:false,hits:[]};
  const sensors={obstacles:[],radarAge:null};
  const options={requireRadar:true,sensors,chart:{strip:()=>true}};
  const gap=inspectCorridor(view,[],manual,options);
  assert.equal(gap.choice,null);
  assert.match(gap.reason,/레이더 공백/);
  sensors.radarAge=0;
  assert.match(inspectCorridor(view,[],manual,options).reason,/미검출/);
  options.chart.strip=()=>false;
  assert.match(inspectCorridor(view,[],manual,options).reason,/지도상/);
});
test('sensor comparison groups detections by frame and reports missing samples',()=>{
  const csv='clip,frame,pts_s,unix,hdg_true_deg\n1,0,0,100,25\n1,30,0.5,100.5,25';
  const h=Array(37).fill(''),a=Array(37).fill('');
  h[2]='PTS초';h[7]='방위';h[29]='보정초';
  a[0]='1';a[1]='0';a[2]='0';a[3]=new Date(100000).toISOString();a[7]='25';a[29]='-1';
  const evaluate=hdg=>fusion.compareReport(csv,[h,a,a.map((v,i)=>i===7?hdg:v)].join('\n'),[{start:100,metadataStart:101}]);
  assert.deepEqual(evaluate('25'),{matched:1,mismatch:0,missing:1,extra:0,fields:[]});
  assert.deepEqual(evaluate('24'),{matched:0,mismatch:1,missing:1,extra:0,fields:['방위']});
});

test('rolled horizon and inverse projection agree across the frame',()=>{
  const {calibrationAt}=require('./overlay.js');
  for(const roll of [-5,4]){
    const c=calibrationAt(cal,[310,roll,.7,'fit']);
    const e=evaluateFrame(ship,[0,0,0,0,...Array(8),0],north,c,[]);
    assert.equal(e.y0,310);
    for(const p of [[-12,30],[11,32]]){
      const [[x,y]]=projectPath({local:[p]},0,c,310);
      const [u,v]=avoidance.contact(x,y,0,c,310);
      assert.ok(Math.hypot(u-p[0],v-p[1])<1e-8);
    }
  }
  const missing=calibrationAt(cal,null);
  const e=evaluateFrame(ship,[0,0,0,0,...Array(8),0],north,missing,[[3,.9,0,100,960,300]]);
  assert.equal(e.auto,false);
  assert.equal(inspectCorridor(e,[],missing).reason,'수평선·방위 미확인');
});

const depthAt=(x,d,tide=0,time=10)=>fusion.depthField([[10,
  [[0,0,8],[0,150,8],[x,88,d]].map(([a,b,depthM])=>({lon:a/111195,lat:b/111195,depthM}))
]],time,ship,{draft:2.1,ukc:.5,tide});
test('shallow sounding changes the route and the selected strip is checked again',()=>{
  const run=(...args)=>inspectCorridor({...example,hits:[]},[],cal,{depth:depthAt(...args)});
  const r=run(106,2.5);
  assert.ok(r.depth.shallow);
  assert.equal(r.hazards,0);
  assert.equal(r.choice.side,-1);
  assert.equal(r.choice.depth.min,8);
  assert.equal(run(-106,2.5).choice.side,1);
  assert.equal(run(106,2.5,.1).hits.size,0);
  assert.equal(run(106,2.6).hits.size,0);
  assert.equal(run(106,2.6,-.1).hits.size,1);
  assert.match(run(0,-.2).reason,/수심 부족/);
});
test('missing, stale, future or incomplete soundings suppress a detour',()=>{
  for(const depth of [depthAt(0,6,0,9),depthAt(0,6,0,1211),depthAt(0,6,NaN),
    fusion.depthField([[10,[{lat:0,lon:0,depthM:10}]]],10,ship,{draft:2.1,ukc:.5,tide:0})]){
    const o=inspectCorridor(example,[obstacle],cal,{depth});
    assert.equal(o.choice,null);
    assert.equal(o.reason,'수심 미확인');
  }
});

test('display trails preserve fixes, omit isolated points and break at recording gaps',()=>{
  const rows=[[0,35,128],[60,36,129],[121,37,130],[122,38,131],
    [123,null,null],[124,40,130],[123,41,131],[125,42,132]];
  assert.deepEqual(fusion.trailSegments(rows,60),[
    [[128,35],[129,36]],[[130,37],[131,38]],[[131,41],[132,42]]
  ]);
  assert.deepEqual(fusion.trailSegments([[1,0,1],[4,0,2]],2),[]);
  assert.deepEqual(fusion.trailSegments([],2),[]);
});
