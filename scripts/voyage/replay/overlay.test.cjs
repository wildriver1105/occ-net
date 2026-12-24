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
  const path=returnReference({tracks:[{}, {points}],clips:[{}, {start:0}]},Array.from({length:21},(_,i)=>[i,i,0]));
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
