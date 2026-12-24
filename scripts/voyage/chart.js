(() => {
 const $=id=>document.getElementById(id),lonlat=p=>[p.lon,p.lat];
 let map,follow=true,history=[],last=null,frames=null,stream;
 const marker=(p,color,radius)=>({type:"Feature",geometry:{type:"Point",coordinates:lonlat(p)},properties:{color,radius}});
 const fc=features=>({type:'FeatureCollection',features});
 function marineLayers(){
   let tag='',current;
   const colors={VI_WRECKS_P:'#782b91',VI_UWTROC_P:'#d1322b',VI_OBSTRN_P:'#e25619',V_SVC_BUOY_A01:'#207b38',V_SVC_BUOY_A02:'#1065ba',VI_MARCUL_A:'#bd8304',VI_CBLOHD_L:'#c53682',VI_CBLSUB_L:'#814383',VI_PIPSOL_L:'#725874',VI_ACHARE_A:'#366da1',VI_TSSLPT_A:'#855aaf',VI_PONTON_A:'#5a6176',VI_FLODOC_A:'#65707f',VI_DEPARE_A:'#477eb7',VI_DEPCNT_L:'#33677e',OSM_REEF_A:'#bc415c'};
   const labels={VI_WRECKS_P:'침선',VI_UWTROC_P:'암초',VI_OBSTRN_P:'수중장애물',V_SVC_BUOY_A01:'고정 표지',V_SVC_BUOY_A02:'부표',VI_MARCUL_A:'양식장',VI_CBLOHD_L:'해상 전선',VI_CBLSUB_L:'해저 케이블',VI_PIPSOL_L:'해저 파이프라인',VI_ACHARE_A:'정박지',VI_TSSLPT_A:'통항분리대',VI_PONTON_A:'부잔교',VI_FLODOC_A:'부선거',VI_DEPARE_A:'수심구역',VI_DEPCNT_L:'등심선',OSM_REEF_A:'산호초'};
   const groups={hazards:['hazard'],aids:['aid'],areas:['areas','edges'],soundings:['soundings']};
   map.addSource('khoa',{type:'geojson',data:fc([])});
   const color=['get','ink'];
   map.addLayer({id:'areas',type:'fill',source:'khoa',filter:['==','$type','Polygon'],paint:{'fill-color':color,'fill-opacity':0.23}});
   map.addLayer({id:'edges',type:'line',source:'khoa',filter:['in','$type','LineString','Polygon'],paint:{'line-color':color,'line-width':1.6,'line-dasharray':[3,2]}});
   for(const id of ['aid','hazard']){
     map.addLayer({id,type:'circle',source:'khoa',filter:['==','category',id],minzoom:9,paint:{'circle-radius':['interpolate',['linear'],['zoom'],9,2,14,5],'circle-color':color,'circle-stroke-width':1,'circle-stroke-color':'#ffffff'}});
   }
   map.addLayer({id:'soundings',type:'symbol',source:'khoa',minzoom:11,filter:['==','category','depth'],layout:{'text-field':['get','text'],'text-font':['Noto Sans Medium'],'text-size':12,'text-padding':9},paint:{'text-color':'#103b5a','text-halo-color':'#f4faff','text-halo-width':1.5}});
   for(const [key,ids] of Object.entries(groups)){
     $(key).onchange=()=>ids.forEach(id=>map.setLayoutProperty(id,'visibility',$(key).checked?'visible':'none'));
     $(key).onchange()
   }
   map.on('click',ev=>{
      const layers=['hazard','aid','soundings','edges','areas'];
      if(map.getLayer('points')&&map.queryRenderedFeatures(ev.point,{layers:['points']}).length)return;
      const f=map.queryRenderedFeatures(ev.point,{layers})[0];
      if(f)new maplibregl.Popup().setLngLat(ev.lngLat).setText(f.properties.title).addTo(map)
   });
   function coverage(){
     if(!current)return;
     const [west,south,east,north]=current.bounds,b=map.getBounds();
     const outside=b.getWest()<west||b.getSouth()<south||b.getEast()>east||b.getNorth()>north;
     const warn=current.failed.length?'일부 미수신':Date.now()/1000-current.timestamp>1200?'갱신 지연':outside?'화면 일부가 수심 범위 밖':'';
     $('khoa').className=warn?'warn':'';
     $('khoa').textContent='nav.local · 해도 조회 '+new Date(current.timestamp*1000).toLocaleTimeString('ko-KR',{timeZone:'Asia/Seoul'})+' · 수심 '+current.layers.depth.length.toLocaleString('ko-KR')+'점'+(warn?' · '+warn:'');
   }
   map.on('moveend',coverage);
   async function reload(){
     try{
       const response=await fetch('/marine-chart',{headers:tag?{'If-None-Match':tag}:{},signal:AbortSignal.timeout(12000)});
       if(response.status!==304){
         if(!response.ok)throw Error();
         const data=await response.json(),features=[];
         for(const [layer,objects] of Object.entries(data.layers)){
           if(layer==='depth'){
             for(const p of objects){
               if(!Number.isFinite(p.depthM))continue;
               features.push({type:'Feature',geometry:{type:'Point',coordinates:lonlat(p)},properties:{category:'depth',text:String(p.depthM),title:'해도 수심 '+p.depthM+' m · 조위 미보정'}})
             }
             continue
           }
           for(const x of objects){
             if(!x?.geometry)continue;
             const p=x.properties||{},category=layer.startsWith('V_SVC')?'aid':layer.endsWith('_P')?'hazard':'area';
             const title=[labels[layer],p.label,p.detail,p.depthM!=null?p.depthM+' m':null].filter(Boolean).join(' · ');
             features.push({type:'Feature',geometry:x.geometry,properties:{ink:colors[layer]||'#4b6871',title,category}})
           }
         }
         map.getSource('khoa').setData(fc(features));
         tag=response.headers.get('ETag');current=data;
       }
       coverage()
     }catch{$('khoa').textContent='해도 갱신 실패 · 기존 자료가 남아 있을 수 있습니다';$('khoa').className='warn'}
     setTimeout(reload,15000)
   }
   reload()
 }
 async function start(center){
   const style=await (await fetch('/map-style.json')).json();
   delete style.sources.seamark;
   style.layers=style.layers.filter(l=>l.source!=='seamark');
   style.sources.basemap.tiles=style.sources.basemap.tiles.map(t=>location.origin+t);
   for(let k of ['glyphs','sprite'])style[k]=location.origin+style[k];
   map=new maplibregl.Map({container:'map',style,center,zoom:12.7,maxZoom:18,minZoom:5,dragRotate:false,pitchWithRotate:false,attributionControl:false});
   map.addControl(new maplibregl.NavigationControl({showCompass:false}),'top-right');
   map.addControl(new maplibregl.ScaleControl({unit:'metric'}),'bottom-left');
   const release=()=>{follow=false;$('center').textContent='자선으로 이동'};
   map.on('dragstart',release);
   for(const e of ['pointerdown','wheel'])map.getCanvas().addEventListener(e,release,{capture:true,passive:true});
   $('center').onclick=()=>{follow=true;$('center').textContent='자선 추적 중';if(last?.own)map.easeTo({center:lonlat(last.own)})};
   map.on('load',()=>{
     marineLayers();
     map.addSource('track',{type:'geojson',data:fc([])});
     map.addLayer({id:'track',type:'line',source:'track',paint:{'line-color':'#10626f','line-width':3}});
     map.addSource('points',{type:'geojson',data:fc([])});
     map.addLayer({id:'points',type:'circle',source:'points',paint:{'circle-radius':['get','radius'],'circle-color':['get','color'],'circle-stroke-width':2,'circle-stroke-color':'#092331'}});
     map.on('click','points',ev=>{
       const f=ev.features[0];
       new maplibregl.Popup().setLngLat(f.geometry.coordinates).setText(f.properties.title).addTo(map)
     });
     render(last);
   })
 }
 function render(d){
   if(!map?.getSource('points'))return;
   const points=[];
   if(follow){
     $('center').textContent=d?.own?'자선 추적 중':'GPS 대기';
     if(d?.own&&!map.isMoving())map.setCenter(lonlat(d.own));
   }
   for(const t of d?.targets||[]){
     const p=marker(t,t.cls==='AtoN'?'#ffd15d':'#51c2ff',5);
     p.properties.title=(t.name||t.cls||'AIS')+' · '+t.mmsi+' · '+Math.round(d.timestamp-t.posAt)+'초 전'+(t.distance_m!=null?' · '+(t.distance_m/1852).toFixed(2)+' NM':'')+(t.sogKn!=null?' · '+t.sogKn+' kn':'');
     points.push(p)
   }
   for(const [p,color,title,r] of [[d?.phone,'#c199ff','오씨안 앱',10],[d?.own,'#14efa3','선박 GPS',7]]){
     if(!p)continue;
     const x=marker(p,color,r);x.properties.title=title+' · '+p.lat.toFixed(6)+', '+p.lon.toFixed(6);points.push(x)
   }
   map.getSource('points').setData(fc(points));
   map.getSource('track').setData(fc(history.length<2?[]:[{type:'Feature',geometry:{type:'LineString',coordinates:history.map(lonlat)},properties:{}}]));
 }
 async function update(){
   try{
     let d=await (await fetch('/positions',{signal:AbortSignal.timeout(3500)})).json();
     if(!d.timestamp)throw Error();
     if(d.own&&d.own.timestamp!==history.at(-1)?.timestamp){
       if(d.own.timestamp-history.at(-1)?.timestamp>8)history=[];
       history.push(d.own);history=history.slice(-900);
     }
     last=d;
     $('summary').textContent=(d.own?'선박 GPS '+d.own.lat.toFixed(5)+'°, '+d.own.lon.toFixed(5)+'°':'선박 GPS 대기')+' · '+(d.ais?'AIS '+d.targets.length+'개':'AIS 대기')+(d.delta_m!=null?' · 앱과 '+d.delta_m+' m 차이':'');
     if(!map){
       if(d.own)await start(lonlat(d.own));
       else {
         // Use the stored chart extent only as the viewport. Never invent a fix.
         const res=await fetch('/marine-chart',{signal:AbortSignal.timeout(4000)});
         if(res.ok){
           const {bounds:[w,s,e,n]}=await res.json();
           await start([(w+e)/2,(s+n)/2]);
         }else if(d.targets.length)await start(lonlat(d.targets[0]));
       }
     }
     render(d)
   }catch{last=null;$('summary').textContent='최신 위치 확인 불가 · 재시도 중';render(null)}
   setTimeout(update,2000)
 }
 update();
 const video=$('stream');
 function halt(){
   if(stream)stream.abort();
   if(frames)URL.revokeObjectURL(frames);
   stream=null;frames=null;video.hidden=true;video.removeAttribute('src')
 }
 async function watch(name){
   halt();
   const controller=stream=new AbortController();
   let timer;
   const reset=()=>{clearTimeout(timer);timer=setTimeout(()=>controller.abort(),20000)};
   try{
     reset();
     const res=await fetch('/live/'+name,{signal:controller.signal,headers:{'X-Viewer':sessionStorage.viewer||''}});
     if(res.status===403){sessionStorage.removeItem('viewer');$('unlock').hidden=false;return}
     if(!res.ok)throw Error();
     $('unlock').hidden=true;
     const reader=res.body.getReader();
     let bytes=new Uint8Array(0);
     while(true){
       const {value,done}=await reader.read();if(done)break;
       let buf=new Uint8Array(bytes.length+value.length);buf.set(bytes);buf.set(value,bytes.length);
       while(buf.length>=4){
         const n=new DataView(buf.buffer,buf.byteOffset).getUint32(0);
         if(n>3000000)throw Error();
         if(buf.length<4+n)break;
         const next=URL.createObjectURL(new Blob([buf.subarray(4,4+n)],{type:'image/jpeg'}));
         if(frames)URL.revokeObjectURL(frames);
         frames=next;video.src=next;video.hidden=false;buf=buf.subarray(4+n);reset()
       }
       bytes=buf;
     }
   }catch{}finally{clearTimeout(timer);if(stream===controller)halt()}
 }
 $('view').onclick=()=>{sessionStorage.viewer=$('key').value.trim();$('key').value='';$('unlock').hidden=true};
 window.rayVideo=(cams)=>{
   const name=Object.keys(cams).find(k=>k.startsWith('ray-')&&cams[k].status==='recording');
   $('video-note').textContent=name?'RayNet 녹화 중 · 영상은 수 초 지연될 수 있습니다':'RayNet 영상 대기 중 · 자동 재연결';
   if(!name){halt();$('unlock').hidden=true;return}
   if(!stream){if(!sessionStorage.viewer)$('unlock').hidden=false;else watch(name)}
 };
})();
