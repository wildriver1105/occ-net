"use strict";
const $ = (id) => document.getElementById(id),
  el = (tag) => document.createElement(tag);
const mint = "#57e0ca",
  magenta = "#ff45ae",
  amber = "#ffc575",
  blue = "#79bcff",
  rad = Math.PI / 180;
const modes = {
  demo: "합성 시연",
  sensor: "실선 · 센서",
  live: "실선 · 카메라",
  stop: "입력 대기",
  replay: "녹화 재생",
};
const messages = {
  ok: "자세 보정 중",
  waiting_for_sensors: "센서 대기",
  stopped: "카메라와 센서를 연결하세요",
  connecting: "연결 중",
  finished: "재생 종료",
  missing_variation: "자편각 미수신",
  stale: "업데이트 지연",
  no_fix: "위치 미확정",
  gateway_disconnected: "게이트웨이 연결 끊김",
  gap_roll: "롤 수신 간격 초과",
  gap_pitch: "피치 수신 간격 초과",
  gap_heading: "방위 수신 간격 초과",
  jump_position: "위치 급변",
  jump_roll: "롤 급변",
  jump_pitch: "피치 급변",
  jump_heading: "방위 급변",
  offline: "웹 서버 연결 끊김",
  out_of_sync: "시간차 초과",
  waiting: "영상 대기",
  camera_below_plane: "렌즈 높이 확인",
};
let info,
  state = {},
  paused = false,
  leveled = true,
  history = [],
  revision = 0,
  scale = 1,
  draft;
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "—");
function surface(id) {
  const canvas = $(id),
    w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = Math.min(2, devicePixelRatio);
  canvas.width = w * d;
  canvas.height = h * d;
  const ctx = canvas.getContext("2d");
  ctx.scale(d, d);
  return [ctx, w, h];
}
function path(c, points, color, width = 1, fill = false) {
  if (!points.length) return;
  c.beginPath();
  for (let [x, y] of points) c.lineTo(x, y);
  c.lineWidth = width;
  if (fill) {
    c.fillStyle = color;
    c.fill();
  } else {
    c.strokeStyle = color;
    c.stroke();
  }
}
function circle(c, x, y, r, color, fill = false) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  if (fill) {
    c.fillStyle = color;
    c.fill();
  } else {
    c.strokeStyle = color;
    c.lineWidth = 1;
    c.stroke();
  }
}
function metrics(p) {
  for (const [id, k, col] of [
    ["rc", "roll", mint],
    ["pc", "pitch", blue],
  ]) {
    let [c, w, h] = surface(id);
    if (!p) continue;
    path(
      c,
      [
        [0, h / 2],
        [w, h / 2],
      ],
      "#355363",
    );
    path(
      c,
      history.map((v, i) => [
        w - ((history.length - i - 1) * w) / 75,
        h / 2 - (v[k] * h) / (k === "roll" ? 70 : 24),
      ]),
      col,
      1.8,
    );
  }
  const [c, w, h] = surface("compass");
  if (!p) return;
  c.translate(w / 2, h / 2);
  c.rotate(p.heading * rad);
  const r = w / 2 - 2;
  circle(c, 0, 0, r, "#537887");
  for (let i = 0; i < 24; i++) {
    path(
      c,
      [
        [0, -r],
        [0, -r + (i % 6 ? 3 : 6)],
      ],
      "#86aab8",
    );
    c.rotate(15 * rad);
  }
  path(
    c,
    [
      [0, -r * 0.77],
      [-r * 0.26, r * 0.48],
      [0, r * 0.27],
      [r * 0.26, r * 0.48],
    ],
    mint,
    1,
    true,
  );
}
const radarForm = $("radarForm");
$("radarToggle").onclick = () => {
  radarForm.hidden = !radarForm.hidden;
  $("radarToggle").setAttribute("aria-expanded", String(!radarForm.hidden));
};
function resetRadars() {
  $("radarKey").replaceChildren(new Option("서버에서 조회하세요", ""));
  $("radarKey").disabled = $("radarStart").disabled = true;
}
for (const id of ["radarHost", "radarPort", "radarTLS"])
  $(id).oninput = resetRadars;

async function radarRequest(action) {
  const host = $("radarHost").value.trim(),
    port = $("radarPort").valueAsNumber,
    tls = $("radarTLS").checked;
  const busy = ["radarDiscover", "radarStart", "radarStop"];
  if (action !== "disconnect" && !radarForm.reportValidity()) return;
  if (action === "discover") resetRadars();
  $("radarError").textContent = "";
  for (const id of busy) $(id).disabled = true;
  try {
    const response = await fetch("/radar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action, host, port, tls, key: $("radarKey").value,
        mount: {
          forward: $("radarForward").valueAsNumber,
          right: $("radarRight").valueAsNumber,
          height: $("radarHeight").valueAsNumber,
          yaw: $("radarYaw").valueAsNumber,
        },
      }),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    if (action === "discover") {
      if (host !== $("radarHost").value.trim() ||
          port !== $("radarPort").valueAsNumber || tls !== $("radarTLS").checked) return;
      if (!result.devices.length) throw Error("등록된 레이더가 없습니다.");
      $("radarKey").replaceChildren(...result.devices.map((d) =>
        new Option(d.name === d.id ? d.name : d.name + " · " + d.id, d.id)));
      $("radarKey").disabled = false;
    } else {
      paused = false;
      $("pause").textContent = "표시 일시정지";
      if (action === "connect" && !radarForm.hidden) $("radarToggle").click();
    }
  } catch (err) {
    if (radarForm.hidden) $("radarToggle").click();
    $("radarError").textContent = err.message;
  } finally {
    for (const id of busy) $(id).disabled = false;
    $("radarStart").disabled = $("radarKey").disabled;
  }
}
radarForm.onsubmit = (event) => {
  event.preventDefault();
  radarRequest("discover");
};
$("radarStart").onclick = () => radarRequest("connect");
$("radarStop").onclick = () => radarRequest("disconnect");
function radarStatus(r) {
  $("radarStop").hidden = $("radarReadout").hidden = !r;
  $("radarState").textContent = r
    ? [r.key, r.message, r.age_s == null ? "" : fmt(r.age_s) + "초 전"].filter(Boolean).join(" · ")
    : "Signal K 미연결";
  $("radarState").className = r?.status === "ok" ? "ok" : "";
  if (!r) return;
  const l = r.layer;
  $("radarCounts").textContent = l
    ? [`반사 ${l.echoes}`, r.doppler ? `접근 ${l.approaching} / 이탈 ${l.receding}` : "도플러 구분 없음",
       `점유 ${l.occupied}칸`, `카메라 일치 ${l.matched}`].join(" · ")
    : "";
  $("radarInfo").textContent = [
    r.range_m ? "수신 범위 " + r.range_m + " m" : "",
    r.spokes ? "누적 " + r.spokes + "개 스포크" : "",
    r.unstamped ? "수신 시각 대체 " + r.unstamped : "",
    r.rejected ? "제외 " + r.rejected : "",
    r.classified === false ? "강도 범례 부족 · 점유 보류" : "",
    l?.skipped ? "자세 미동기화 " + l.skipped : "",
    l ? (l.aligned ? "위치·자세 보정" : "상대 위치 미리보기 · 항로 미반영") :
      r.status === "ok" ? "실선 입력과 동기화 대기" : "",
  ].filter(Boolean).join(" · ");
}
function plotRadar(c, radius, xy) {
  const layer = state.radar?.layer;
  if (!layer) return;
  c.save();
  c.beginPath();
  c.arc(0, 0, radius, 0, Math.PI * 2);
  c.clip();
  const echoes = $("radarEcho").checked, doppler = $("radarDoppler").checked,
    occupied = $("radarOccupied").checked;
  for (const [f, r, strength, sign, used] of layer.points) {
    const [x,y] = xy([f / 10, r / 10]);
    if (sign ? doppler : echoes) {
      c.globalAlpha = sign ? 1 : 0.2 + 0.8 * strength / 255;
      c.fillStyle = sign > 0 ? "#ff686e" : sign < 0 ? "#69aaff" : "#74e2b4";
      const d = sign ? 5 : 3;
      c.fillRect(x - d / 2, y - d / 2, d, d);
    }
    if (used && occupied) {
      c.globalAlpha = 0.9;
      circle(c, x, y, 5, "#ffcf88");
    }
  }
  c.restore();
}
const watchForm = $("watchForm"), watchShip = $("watchShip");
const caseNames = {
  head_on: "정면", starboard_crossing: "우현 횡단", port_crossing: "좌현 횡단",
  overtaking: "자선 추월 중", overtaken: "상대선 추월 중", priority: "특수 상태",
  draught: "흘수제약", fixed: "정지 표적", sailing: "범선·동력선",
  same: "같은 현 바람", opposite: "반대 현 바람", uncertain_tack: "풍상선 바람 미확인",
  unknown_tack: "바람 확인 필요", restricted: "제한 시계", special: "특별 수역",
  monitor: "관찰", unknown: "정보 부족",
};
function dutyLabel(d) {
  const duty = { monitor:"관찰", both:"양선 우현 변침", give_way:"자선 피항",
    assist:"충돌 회피 협력 필요", stand_on:"유지선", avoid:"접근 회피", review:"판단 유보" }[d.duty];
  const constraint = { astern:"선수 횡단 제외", no_port:"좌현 변침 제한",
    no_starboard:"우현 변침 제한", maintain:"침로·속력 유지", assist:"협력 동작 검토",
    hold:"추천 보류" }[d.action];
  return [d.conditional ? "조건부" : "", d.rule + "조 " + caseNames[d.case], duty, constraint].filter(Boolean).join(" · ");
}
let watchSession;
function loadWatch() {
  const target = state.traffic?.targets.find(s => s.mmsi === watchShip.value);
  const obs = target?.observation;
  for (const key of ["kind","sight","own_tack","target_tack"]) {
    const input = watchForm.elements.namedItem(key);
    input.value = obs?.[key] ?? input.options[0].value;
  }
  for (const key of ["inaction","emergency"]) {
    watchForm.elements.namedItem(key).checked = !!obs?.[key];
  }
  watchSight();
  $("watchMessage").textContent = target ? "" : "AIS 상대선 수신 대기";
}
function watchSight() {
  const visual = watchForm.elements.namedItem("sight").value === "visual";
  for (const key of ["inaction","emergency"]) {
    const check = watchForm.elements.namedItem(key);
    if (!visual) check.checked = false;
    check.disabled = !visual;
  }
}
watchForm.elements.namedItem("sight").onchange = watchSight;
function watchOptions(ships) {
  const previous = watchShip.value;
  const ids = ships.map(s => s.mmsi).sort();
  const reset = watchSession !== state.session;
  if (reset || ids.join() !== Array.from(watchShip.options,o => o.value).join()) {
    watchSession = state.session;
    watchShip.replaceChildren(...ids.map(id => new Option(id,id)));
    if (!reset && ids.includes(previous)) watchShip.value = previous;
    else loadWatch();
  }
  $("watchApply").disabled = $("watchReset").disabled = !state.session || !ships.length || paused;
}
$("watchOpen").onclick = () => {
  watchForm.hidden = !watchForm.hidden;
  $("watchOpen").setAttribute("aria-expanded",String(!watchForm.hidden));
  if (!watchForm.hidden) loadWatch();
};
watchShip.onchange = loadWatch;
async function saveWatch(clear) {
  try {
    if (paused || !state.session || !watchShip.value) throw Error("수신 상태를 확인하세요.");
    const selected = watchShip.value;
    await deviceRequest("/observation", {
      ...Object.fromEntries(new FormData(watchForm)), session:state.session,
      emergency:watchForm.elements.namedItem("emergency").checked,
      mmsi:watchShip.value, inaction:watchForm.elements.namedItem("inaction").checked, clear,
    },new AbortController());
    if (clear) {
      watchForm.reset();
      watchShip.value = selected;
      watchSight();
    }
    $("watchMessage").textContent = clear ? "관측 해제됨" : "관측 적용됨";
  } catch (err) {
    $("watchMessage").textContent = err.message;
  }
}
watchForm.onsubmit = event => { event.preventDefault(); saveWatch(false); };
$("watchReset").onclick = () => saveWatch(true);
function trafficStatus(traffic) {
  const ships = traffic?.targets ?? [], alerts = ships.filter((s) => s.alert);
  watchOptions(ships);
  const summary = $("watchAlert");
  summary.hidden = !alerts.length;
  const modes = state.propulsion ?? ["power"];
  if (alerts.length) {
    const first = alerts[0];
    const lines = modes.map(mode => (mode === "power" ? "기주 " : "범주 ") + dutyLabel(first.rules[mode]));
    summary.textContent = first.mmsi + "  " + lines.join(" / ") + " · 선장 확인 필요";
  }
  $("aisDetails").hidden = !ships.length;
  const status = $("aisStatus");
  status.className = alerts.length ? "aisAlert" : "";
  status.textContent = ships.length
    ? `${ships.length}척 · ${alerts.length ? "근접 주의 " + alerts.length + "척" : "예측 " + traffic.horizon_s + "초"}` +
      (!traffic.own_motion ? " · 자선 대지속력·침로 확인" : "") +
      (ships.some((s) => !s.velocity_fr) ? " · 상대선 이동 정보 부족" : "")
    : "선박 신호 대기";
  if (traffic?.expired) status.textContent += ` · 만료 ${traffic.expired}척`;
  $("aisRows").replaceChildren(...ships.map((s) => {
    const row = el("tr");
    if (s.alert) row.className = "aisAlert";
    const label = el("th"), sources = el("small");
    sources.textContent = [
      s.radar ? "레이더" : "", ...s.cameras,
      !s.accurate ? "저정확도" : "", s.jump ? "위치 급변 제외" : "",
    ].filter(Boolean).join(" · ") || "AIS 단독";
    label.append((s.alert ? "주의 " : "") + s.mmsi, sources);
    const rules = el("td");
    rules.className = "watchRules";
    for (const mode of modes) {
      const detail = el("div");
      detail.textContent = (mode === "power" ? "기주 " : "범주 ") + dutyLabel(s.rules[mode]);
      rules.append(detail);
    }
    if (s.observation) {
      const note = el("small");
      note.textContent = "관측 적용 · " + Math.ceil(120 - state.timestamp + s.observation.time) + "초 남음";
      rules.append(note);
    }
    if (s.forecast) {
      const f = s.forecast, trend = el("small");
      trend.className = "forecast";
      trend.textContent = `변화 지속 시 ${fmt(f.cpa_m)} m / ${fmt(f.tcpa_s,0)}초 · ${fmt(f.turn_dps)}°/s · ${fmt(f.accel_mps2,2)} m/s²`;
      rules.append(trend);
    }
    row.append(label,rules);
    const tcpa = s.tcpa_s;
    for (const value of [
      fmt(s.range_m) + " m",
      fmt(s.sog_kn) + " kn / " + fmt(s.cog_deg) + "°",
      s.cpa_m == null ? "—" : fmt(s.cpa_m) + " m",
      tcpa == null ? "—" : tcpa < 0 ? "이탈" : fmt(tcpa, 0) + "초",
      fmt(s.age_s) + "초",
    ]) {
      const cell = el("td");
      cell.textContent = value;
      row.append(cell);
    }
    row.title = `이격 기준 ${fmt(s.clearance_m)} m` +
      (s.radar ? ` · 레이더 위치차 ${fmt(s.radar_error_m)} m` : "");
    return row;
  }));
  if (ships.length)
    $("aisNote").textContent = `실선은 60초 등속 예상 · 주황 점선은 변침·가감속 지속 가정 · 현 속력과 침로 기준 최근접 거리(CPA)와 남은 시간(TCPA) · 주의 기준 ${traffic.horizon_s}초 이내 · 조타용 아님`;
}
function plotTraffic(c, radius, xy) {
  if (!$("showAIS").checked) return;
  c.save();
  c.font = "bold 12px Menlo, monospace";
  c.lineJoin = "round";
  for (const s of [...(state.traffic?.targets ?? [])].reverse()) {
    const [x,y] = xy(s.fr);
    if (Math.hypot(x,y) > radius) continue;
    const color = s.alert ? "#ff8588" : "#91dfff";
    const [dx,dy] = xy(s.velocity_fr ?? [0,0]);
    if (s.forecast) {
      c.save();
      c.setLineDash([4,4]);
      path(c,s.forecast.fr.map(xy),amber,2);
      c.restore();
    }
    c.save();
    c.translate(x,y);
    if (dx || dy) {
      c.rotate(Math.atan2(dy,dx) + Math.PI/2);
      const end = -60 * Math.hypot(dx,dy);
      path(c, [[0,0],[0,end]], color, 1.5);
      path(c, [[0,-8],[-6,6],[0,3],[6,6],[0,-8]], color, 1, true);
    } else circle(c,0,0,5,color,true);
    if (s.alert) circle(c,0,0,11,color);
    c.restore();
    c.textAlign = x > radius - 88 ? "right" : "left";
    const anchor = x + (c.textAlign === "right" ? -12 : 12);
    c.strokeStyle = "#07151e";
    c.lineWidth = 4;
    c.strokeText(s.mmsi,anchor,y+4);
    c.fillStyle = color;
    c.fillText(s.mmsi,anchor,y+4);
  }
  c.restore();
}
const encLabels = {
  TSSLPT: "통항분리 통항로", FAIRWY: "협수로 후보", TSELNE: "분리선",
  TSEZNE: "분리대", ISTZNE: "연안통항대", PRCARE: "주의 해역",
  TSSCRS: "통항 교차부", TSSRON: "회전수역", LNDARE: "육지",
  DEPARE: "수심 여유 부족·미상", DRGARE: "준설 수심 부족·미상", UNSARE: "미측량 구역",
  channel_edge: "항로 경계 여유 부족", channel_cross: "항로 횡단 확인 필요",
  channel_unknown: "항로 축·방향 확인 필요", tss_flow: "통항 방향 또는 횡단각 불일치",
  tss_unknown: "IMO 채택·통항 방향 확인 필요", non_impede: "통항 선박 진로 방해 우려",
  coverage: "해도 범위 이탈",
};
function encHold(plan) {
  return "해도 조건으로 보류 · " + (encLabels[plan?.chart_reason] || "현장 확인 필요");
}
function encZone(z) {
  const label = encLabels[z.layer] || z.layer;
  if (z.layer !== "TSSLPT") return label;
  return label + (z.CATTSS === 1 && z.ORIENT >= 0 && z.ORIENT < 360
    ? " · 진방위 " + fmt(z.ORIENT, 1) + "°" : " · 적용 확인 필요");
}
function encStatus(s) {
  const a = s.chart, zones = a?.nearby || [];
  const here = zones.filter(z => z.inside).map(encZone);
  const near = zones.filter(z => !z.inside)
    .map(z => encZone(z) + " " + fmt(z.distance_m, 0) + " m");
  const line = $("encStatus");
  line.className = a?.status === "outside" || a?.crossing ? "aisAlert" : "";
  line.textContent = !a ? "미등록 · 해도 제약 꺼짐"
    : a.status === "waiting" ? "위치·자세 대기"
    : a.status === "outside" ? "해도 범위 밖 · 추천 보류"
    : here.join(" / ") || (near.length ? "접근 구역 · " + near[0] : "반경 500 m 내 표시된 통항 구역 없음");
  if (a?.warning) {
    line.className = "aisAlert";
    line.textContent += " · 목적지 직선 " + fmt(a.warning.distance_m, 0) + " m 앞 " +
      (encLabels[a.warning.reason] || "해도 확인");
  }
  if (a?.crossing) line.textContent += " · 횡단 검토 중";
  if (a?.protected?.length) line.textContent += " · 통항선 주의 " + a.protected.length + "척";
  $("encSource").textContent = a?.source || "S-57 셀을 변환한 GeoJSON을 입력 대기 상태에서 등록하세요.";
  $("encNear").textContent = near.slice(0, 4).join(" / ");
  $("encFile").disabled = s.mode !== "stop";
  $("encClear").disabled = !a || s.mode !== "stop";
  $("encCross").disabled = paused || a?.status !== "active" || s.destination?.status !== "tracking";
  $("encCross").textContent = a?.crossing ? "횡단 검토 중지" : "불가피한 횡단 검토 · 2분";
  $("encCross").setAttribute("aria-pressed", String(!!a?.crossing));
}
$("encToggle").onclick = () => {
  const pane = $("encPane");
  pane.hidden = !pane.hidden;
  $("encToggle").setAttribute("aria-expanded", String(!pane.hidden));
};
async function changeChart(payload) {
  $("encError").textContent = "";
  try {
    if (payload instanceof File) {
      if (payload.size >= 16 * 1024 * 1024) throw Error("16 MB 미만의 해도 파일을 선택하세요.");
      payload = { data: JSON.parse(await payload.text()) };
    }
    await deviceRequest("/chart", payload, new AbortController());
  } catch (e) {
    $("encError").textContent = e.message;
  }
}
$("encFile").onchange = async e => {
  const file = e.target.files[0];
  if (file) await changeChart(file);
  e.target.value = "";
};
$("encClear").onclick = () => changeChart({clear: true});
$("encCross").onclick = () => changeChart({session: state.session, crossing: !state.chart?.crossing});

function plotEnc(c, radius, xy) {
  if (!state.pose || !state.chart?.layers) return;
  c.save();
  c.beginPath();
  c.arc(0, 0, Math.min(radius, 500 * scale), 0, 2 * Math.PI);
  c.clip();
  for (const zone of state.chart.layers) {
    const color = {FAIRWY: "#60dbca", TSSLPT: "#99afff", M_COVR: "#f5d994",
      LNDARE: "#d9a76a", DEPARE: "#dda66a", DRGARE: "#dda66a"}[zone.layer] || "#ff816f";
    c.beginPath();
    for (const ring of zone.rings) {
      ring.forEach((p, i) => {
        const [x, y] = xy(p);
        if (i) c.lineTo(x, y);
        else c.moveTo(x, y);
      });
    }
    if (zone.layer !== "TSELNE" && zone.layer !== "M_COVR") {
      c.fillStyle = color + (zone.layer === "TSEZNE" ? "52" : "24");
      c.fill("evenodd");
    }
    c.strokeStyle = color;
    c.lineWidth = zone.layer === "TSELNE" ? 3 : 1.3;
    c.stroke();
    if (zone.flow_deg != null) {
      c.save();
      c.clip("evenodd");
      c.rotate((zone.flow_deg - state.pose.heading) * rad);
      for (let x = -radius; x < radius; x += 82)
        for (let y = -radius; y < radius; y += 82)
          path(c, [[x-5, y+4], [x, y-4], [x+5, y+4]], color+"b0", 2);
      c.restore();
    }
  }
  c.restore();
}

function chart() {
  const [c, w, h] = surface("map"),
    range = parseInt($("range").value),
    radius = Math.min(w, h) * 0.432;
  scale = radius / range;
  let xy = ([f, r]) => [r * scale, -f * scale];
  c.translate(w / 2, h / 2);
  c.font = "12px Menlo, monospace";
  let step = radius / 8;
  for (let i = 0; i * step < Math.max(w, h) / 2; i++)
    for (let sign of [-1, 1]) {
      let z = i * step * sign;
      path(
        c,
        [
          [z, -h / 2],
          [z, h / 2],
        ],
        "#91ddee10",
      );
      path(
        c,
        [
          [-w / 2, z],
          [w / 2, z],
        ],
        "#91ddee10",
      );
    }
  for (let i = 1; i <= 4; i++) {
    circle(c, 0, 0, (radius * i) / 4, "#416374");
    c.fillStyle = "#a7c1cf";
    c.fillText((range * i) / 4 + " m", 7, (radius * i) / 4 - 6);
  }
  for (let i = 0; i < 72; i++) {
    c.rotate(5 * rad);
    path(
      c,
      [
        [0, -radius],
        [0, -radius + (i % 3 ? 4 : 8)],
      ],
      "#7294a7",
    );
  }
  plotEnc(c, radius, xy);
  plotRadar(c, radius, xy);
  const p = state.pose;
  if (!p) {
    if (state.radar?.layer) {
      circle(c, 0, 0, 4, "#fff", true);
      return;
    }
    c.fillStyle = "#d3ebf8";
    c.textAlign = "center";
    c.fillText("유효한 선박 위치와 자세 대기 중", 0, -10);
    return;
  }
  c.save();
  c.rotate(-p.heading * rad);
  path(
    c,
    [
      [0, -radius - 10],
      [-5, -radius + 3],
      [5, -radius + 3],
    ],
    mint,
    1,
    true,
  );
  c.fillStyle = mint;
  c.textAlign = "center";
  c.fillText("N", 0, -radius - 13);
  c.restore();
  for (let [name, cam] of Object.entries(state.cameras)) {
    if (cam.status !== "ok" || !$("fov").checked) continue;
    c.save();
    c.translate(...xy([cam.forward_m, cam.right_m]));
    c.rotate((cam.heading_deg - p.heading) * rad);
    let half = (cam.hfov_deg / 2) * rad,
      selected = name === $("camera").value;
    c.beginPath();
    c.moveTo(0, 0);
    c.arc(0, 0, radius, -Math.PI / 2 - half, -Math.PI / 2 + half);
    c.closePath();
    c.fillStyle = selected ? "#2fc7b624" : "#679bbe19";
    c.fill();
    c.strokeStyle = selected ? "#50d6bd8c" : "#6aafdb70";
    c.stroke();
    c.fillStyle = selected ? mint : "#abd6f3";
    c.textAlign = "center";
    c.fillText(name, 0, -radius * 0.86);
    c.restore();
  }
  if ($("plan").checked) {
    c.save();
    c.lineJoin = "round";
    c.lineCap = "round";
    const focus = state.cameras?.[$("camera").value]?.plan;
    if (state.osean?.path?.length) {
      c.save();
      c.beginPath();
      c.arc(0, 0, radius, 0, 2 * Math.PI);
      c.clip();
      c.setLineDash([4, 5]);
      path(c, state.osean.path.map(xy), "#85d9ff", 2);
      c.restore();
    }
    const reference = state.route.map(xy);
    if (state.destination) c.setLineDash([7, 6]);
    path(c, reference, "#240e20", 5);
    path(
      c,
      reference,
      state.destination ? "#adbaca" : magenta,
      state.destination ? 1.5 : 2.8,
    );
    c.setLineDash([]);
    const course =
      focus?.candidate ?? (focus?.status === "unverified" || ((state.chart || state.osean) && state.destination) ? [] : state.route);
    if (course.length > 1) {
      const line = course.map(xy);
      path(c, line, "#ff45ae44", state.vessel.beam_m * scale);
      if (focus?.candidate) path(c, line, magenta, 3);
    }
    if (focus?.sail?.candidate) {
      const sail = focus.sail,
        line = sail.candidate.map(xy);
      path(c, line, "#50ffe22b", state.vessel.beam_m * scale);
      c.setLineDash([8, 5]);
      path(c, line, "#002726", 5);
      path(c, line, mint, 3);
      c.setLineDash([]);
      const idx = sail.sailing.switch_index;
      if (idx != null) circle(c, ...line[idx], 5, mint, true);
    }
    if (state.destination && reference.length)
      circle(c, ...reference.at(-1), 5, magenta, true);
    c.restore();
  }
  if ($("area").checked)
    for (let polygon of state.areas)
      path(c, polygon.map(xy), "#ffad3755", 1, true);
  if ($("marks").checked)
    for (let cell of state.cells) {
      const [x, y] = xy([cell.forward_m, cell.right_m]);
      circle(c, x, y, 4, "#482909", true);
      circle(c, x, y, 3, amber, true);
      if (cell.sources.length > 1) circle(c, x, y, 6, "white");
    }
  plotTraffic(c, radius, xy);
  const v = state.vessel,
    b = (v.beam_m * scale) / 2,
    l = (v.length_m * scale) / 2;
  path(
    c,
    [
      [0, -l],
      [-b, -l * 0.4],
      [-b, l * 0.8],
      [-b * 0.65, l],
      [b * 0.65, l],
      [b, l * 0.8],
      [b, -l * 0.4],
    ],
    "#f1fbff",
    1,
    true,
  );
  path(
    c,
    [
      [0, -l * 0.6],
      [0, l * 0.55],
    ],
    "#087e7c",
    2,
  );
}
function motionSource(id, sample) {
  const source = {
    off: "꺼짐",
    direct: "센서",
    gnss: "GNSS 추정",
    horizon: "수평선 추정",
  };
  const reasons = {
    warming: "기준 높이 수집 중",
    gap: "시간 간격 초과",
    jump: "변위 급변",
    range: "범위 초과",
    quality: "고도 품질 부족",
    missing: "입력 없음",
    invalid: "값 오류",
    confirming: "연속 관측 대기",
    weak_horizon: "수평선 불명확",
    ambiguous_horizon: "경계 불일치",
    narrow_view: "시야 협소",
    angle_jump: "각도 급변",
    angle_limit: "보정 한계 초과",
    steep_view: "각도 한계",
  };
  const missing = sample?.source === "unavailable";
  $(id).dataset.missing = String(missing);
  $(id).textContent = !sample
    ? "대기"
    : missing
      ? "미적용 · " + (reasons[sample.reason] || sample.reason)
      : source[sample.source];
}
function advice(cam) {
  trialView();
  const z = cam?.zero,
    ref = cam?.reference,
    w = state.reef;
  $("zero").textContent =
    {
      waiting: "수평선 대기",
      collecting: "연속 관측 중",
      moving: "흔들림 안정 대기",
      aligned: "피치·롤 일치",
      review: "설치각 확인 필요",
    }[z?.status] ?? "영상 대기";
  $("zero").dataset.warn = String(z?.status === "review");
  $("zeroInfo").textContent =
    z?.pitch_deg != null
      ? "편차 " + fmt(z.pitch_deg, 2) + "° / " + fmt(z.roll_deg, 2) + "°"
      : "선수방위는 별도 확인";
  $("reference").textContent = ref
    ? ref.matches +
      "개 일치" +
      (ref.error_m != null ? " · 중앙 오차 " + fmt(ref.error_m, 2) + " m" : "")
    : state.mode === "demo"
      ? "시연 · 학습 제외"
      : info?.landmarks
        ? "영상 대기"
        : "기준점 해도 미지정";
  $("learnInfo").textContent = ref
    ? (ref.live ? "실선" : "읽기 전용") +
      " · 검증 " +
      ref.windows +
      "구간 · " +
      (ref.applied
        ? "×" + fmt(ref.range_scale, 3) + " / " + fmt(ref.bearing_deg, 2) + "°"
        : ref.revision
          ? "영점 확인 후 적용"
          : "기록 " + ref.voyages + "항차")
    : "등대·방파제 기준점 3개 필요";
  const messages = {
    unconfigured: "선박별 기준 입력 필요",
    below: "설정 풍속 미만",
    no_wind: "진풍속 입력 대기",
    warming: "풍속 수집 중",
    missing_stw: "대수속력 대기",
    mixed_sources: "풍속계 출처 확인",
    invalid_wind: "풍속 입력 확인",
    gust: "강풍 감지 · " + w?.peak_level + "단 검토",
    consider: "메인 " + w?.level + "단 리핑 검토",
    learned: "유사 항차 기준 · " + w?.level + "단 조기 검토",
  };
  const actual = $("reefNow").value;
  const suggested = w?.status === "gust" ? w.peak_level : w?.level;
  let message = messages[w?.status] ?? "풍속 대기";
  if (actual !== "" && suggested != null && +actual >= suggested) {
    if (suggested === w.thresholds_kn.length)
      message = "최고 기준 도달 · 세일 플랜 확인";
    else if (+actual === suggested && suggested > 0)
      message = "현재 " + actual + "단 · 풍속 기준과 일치";
    else if (+actual > suggested) message = "설정 기준 이상 리핑 중";
  }
  $("reef").textContent = message;
  $("reef").dataset.warn = String(
    ["consider", "gust", "learned"].includes(w?.status),
  );
  $("windInfo").textContent =
    w?.wind_kn != null
      ? (state.mode === "demo" ? "시연 · " : "") +
        (w.source === "wind/Apparent" ? "추정 진풍 " : "진풍 ") +
        fmt(w.wind_kn) +
        " · 단기 최대 " +
        fmt(w.gust_kn) +
        " kn"
      : "리핑 단계는 선장이 판단합니다";
}
let recording = false;
const lineNames = {
  "main.halyardPosition": "할야드 위치",
  "main.reefLineLength": "리프 라인 길이",
  "main.reef1Length": "1단 전용 라인",
  "main.reef2Length": "2단 전용 라인",
  "main.reef3Length": "3단 전용 라인",
};
function trialView() {
  const s = state.sailing,
    p = s?.point,
    leg = s?.leg,
    a = s?.learned;
  const live = ["live", "sensor"].includes(state.mode);
  const sensor = s?.sensor;
  if (live || sensor) $("reefNow").value = s?.stage ?? "";
  $("reefNow").disabled =
    !!sensor || paused || recording || (live && (!s || !!s.trial));
  const reason = {
    stable: sensor?.stage === 0 ? "풀 메인" : sensor?.stage + "단",
    confirming: "연속 표본 확인 중",
    moving: "전환 중",
    unmatched: "기준 위치 불일치",
    invalid: "원점 또는 값 확인",
    unit: "단위 확인",
    source: "송신원·원점 변경",
    missing: "입력 대기",
    skew: "센서 시간차 초과",
    gap: "수신 간격 초과",
    timeout: "전환 시간 초과",
  };
  $("linePosition").dataset.wait = String(
    sensor?.status !== "stable" || !!state.trim_failure,
  );
  $("linePosition").textContent = state.trim_failure
    ? "라인 센서 연결 오류 · 다시 연결하세요"
    : sensor
      ? [
          "위치 추정 · " + (reason[sensor.status] ?? "확인 중"),
          ...Object.entries(sensor.values).map(
            ([name, value]) =>
              lineNames[name] +
              " " +
              fmt(value, 1) +
              (state.vessel.reef_sensors[name].unit === "pct" ? "%" : " mm"),
          ),
        ].join("　")
      : "";
  const change = s?.last_transition;
  if (sensor && change && !state.trim_failure) {
    const showLevel = (n) => (n === 0 ? "풀 메인" : n + "단");
    const stamp = (t) =>
      t > 1e9
        ? new Date(t * 1000).toLocaleTimeString("ko-KR", { hour12: false })
        : fmt(t, 1) + "초";
    $("linePosition").textContent +=
      "　최근 전환 " +
      showLevel(change.previous) +
      " → " +
      showLevel(change.stage) +
      " · " +
      stamp(change.started) +
      " ~ " +
      stamp(change.finished);
  }
  const start = $("trialStart"),
    cancel = $("trialCancel");
  start.hidden =
    !!sensor || !live || !s || (!!s.trial && s.phase !== "changing");
  cancel.hidden = !live || !s?.trial;
  const active = s?.phase === "changing";
  const canStart =
    s?.phase === "ready" &&
    s.stage != null &&
    s.stage < state.vessel.reef_kn.length;
  start.disabled = paused || recording || (!active && !canStart);
  cancel.disabled = paused || recording;
  start.textContent = active
    ? s.trial.stage + "단 완료 기록"
    : "리핑 시작 기록";
  const load = p?.helm_kind === "rudder_load";
  const waves = { wave: "유의파고", heave: "상하 변동", pitch: "피치 변동" };
  const wave = p?.sea === "wave" ? p.waves : leg?.waves;
  $("trialData").textContent = p
    ? [
        "힐 " + fmt(p.heel) + "°",
        (load ? "러더 부하 " : "러더 각도 ") + fmt(p.helm) + (load ? "%" : "°"),
        "진풍각 " + fmt(p.twa) + "°",
        "진풍향 " + fmt(p.twd) + "°",
        waves[p.sea] + " " + fmt(wave, 2) + (p.sea === "pitch" ? "°" : " m"),
        "대수속력 " + fmt(p.stw, 2) + " kn",
        "VMG " + fmt(p.vmg, 2) + " kn",
      ].join("　")
    : "";
  const phases = {
    pose: "위치·자세 대기",
    wind: "풍속·풍각 확인",
    water_wind: "대수 기준 풍향 대기",
    "missing_wind/Apparent": "겉보기바람 대기",
    missing_stw: "대수속력 대기",
    invalid_stw: "대수속력 확인",
    slow: "저속 구간 제외",
    missing_rudder: "러더 각도 또는 부하 대기",
    invalid_rudder: "러더 입력 확인",
    invalid_rudder_load: "러더 부하 확인",
    invalid_wave: "파고 확인",
    engine: "엔진 사용 구간 제외",
    unstable: "코스·바람 안정 대기",
    tack: "택과 풍각 확인",
    source_change: "센서 변경 · 다시 수집 중",
    changing: "리핑 후 완료를 기록하세요",
    settling: "리핑 후 45초 안정 대기",
    after: "리핑 후 구간 수집 중",
    collecting: "리핑 전 구간 수집 중",
    ready: "비교 준비 완료",
    conditions: "전후 조건 불일치",
    timeout: "비교 시간 초과",
    gap: "입력 중단",
    position_lost: "라인 위치 변경 또는 수신 중단",
    no_baseline: "리핑 전 안정 구간 부족",
    unverified_move: "해제·단계 건너뜀 또는 이동 근거 부족",
    cancelled: "비교 취소",
  };
  let status = phases[s?.phase] ?? "센서 대기";
  if (s && ["collecting", "after"].includes(s.phase))
    status += " · " + s.samples + "개 표본";
  if (sensor && sensor.stage == null && s.phase !== "engine")
    status = "자동 인식 대기";
  if (live && s && !sensor && !s.trial && s.stage == null)
    status = "순수 세일링 중에만 현재 단계를 선택하세요 · " + status;
  $("trialStatus").textContent = live
    ? status
    : state.mode === "demo"
      ? "합성 시연 · 학습 제외"
      : "읽기 전용";
  $("trialHistory").textContent =
    live && a
      ? "이전 " +
        s.history +
        "건 · 이번 연결 " +
        s.saved +
        "건 · 유사 " +
        a.voyages +
        "항차 중 개선 " +
        a.positive +
        "회" +
        (a.trigger_kn != null
          ? " · 검토 기준 " + fmt(a.trigger_kn) + " kn"
          : "")
      : "";
  const changes = s?.last?.changes ?? a?.changes;
  const signed = (x) => (x > 0 ? "+" : "") + fmt(x, 2);
  $("trialChange").textContent = changes
    ? (s.last?.changes
        ? s.last.benefit
          ? "직전 비교 · 개선"
          : "직전 비교 · 개선 불확실"
        : "유사 항차 중앙값") +
      "　힐 " +
      signed(changes.heel) +
      "° · 러더 " +
      signed(changes.helm) +
      ((s.last?.before?.helm_kind ?? p?.helm_kind) === "rudder_load"
        ? "%p"
        : "°") +
      " · 선속 " +
      signed(changes.stw) +
      " kn · VMG " +
      signed(changes.vmg) +
      " kn"
    : s?.last
      ? "비교 제외 · " + (phases[s.last.status] ?? s.last.status)
      : "";
}
async function recordReef(action, level) {
  if (recording || paused || !state.sailing) return;
  recording = true;
  $("trialError").textContent = "";
  try {
    const res = await fetch("/reef", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action,
        level,
        session: state.session,
        revision: state.sailing.revision,
      }),
    });
    if (!res.ok) throw Error((await res.json()).error);
  } catch (err) {
    $("trialError").textContent = err.message;
  } finally {
    recording = false;
  }
}
$("reefNow").onchange = () => {
  if (["live", "sensor"].includes(state.mode))
    recordReef("set", $("reefNow").value === "" ? null : +$("reefNow").value);
  else advice(state.cameras?.[$("camera").value]);
};
$("trialStart").onclick = () =>
  recordReef(state.sailing?.phase === "changing" ? "finish" : "start");
$("trialCancel").onclick = () => recordReef("cancel");
$("setGoal").onclick = () => {
  const form = $("goalForm");
  form.hidden = !form.hidden;
  $("setGoal").setAttribute("aria-expanded", !form.hidden);
  $("goalError").textContent = "";
  if (!form.hidden && state.destination) {
    $("goalLat").value = state.destination.latlon[0];
    $("goalLon").value = state.destination.latlon[1];
  }
};
async function changeGoal(clear) {
  try {
    if (paused || !state.session)
      throw Error("표시를 재개하고 연결을 확인하세요.");
    await deviceRequest(
      "/destination",
      {
        clear,
        session: state.session,
        lat: $("goalLat").value,
        lon: $("goalLon").value,
      },
      new AbortController(),
    );
    $("goalForm").hidden = true;
    $("setGoal").setAttribute("aria-expanded", false);
  } catch (e) {
    $("goalError").textContent = e.message;
  }
}
$("goalForm").onsubmit = (e) => {
  e.preventDefault();
  changeGoal(false);
};
$("clearGoal").onclick = () => changeGoal(true);
let pendingModes = null;
let modeError = null;
const modeButtons = { power: $("powerMode"), sail: $("sailMode") };
function showModes() {
  const modes = pendingModes ?? state.propulsion ?? ["power"];
  for (const [key, button] of Object.entries(modeButtons)) {
    button.disabled = !!pendingModes || !state.session || paused;
    button.setAttribute("aria-pressed", String(modes.includes(key)));
  }
  if (modeError && modeError.session === state.session) {
    $("modeNote").textContent = modeError.message;
    return;
  }
  $("modeNote").textContent =
    state.mode === "stop"
      ? "입력 연결 후 목적지를 지정하세요."
      : modes.includes("sail") && !state.vessel?.polar
        ? "범주 · 3D 선박 설정에서 폴라를 등록하세요."
        : modes.includes("sail") && !state.vessel?.maneuver
          ? "범주 · 선회 성능을 입력하세요."
          : !state.destination
            ? "목적지 경로 · 두 모드 동시 선택 가능"
            : modes.length === 2
              ? "기주와 범주 비교 중"
              : "다른 모드도 눌러 함께 비교하세요.";
}
for (const [key, button] of Object.entries(modeButtons))
  button.onclick = async () => {
    if (pendingModes || paused || !state?.session) return;
    const session = state.session;
    modeError = null;
    const modes = state.propulsion ?? ["power"];
    pendingModes = Object.keys(modeButtons).filter((k) =>
      k === key ? !modes.includes(k) : modes.includes(k),
    );
    if (!pendingModes.length)
      pendingModes = [key === "power" ? "sail" : "power"];
    showModes();
    try {
      await deviceRequest(
        "/propulsion",
        { session, modes: pendingModes },
        new AbortController(),
      );
      if (state.session === session) state.propulsion = pendingModes;
    } catch (e) {
      modeError = { session, message: "경로 선택 실패 · " + e.message };
    } finally {
      pendingModes = null;
      showModes();
    }
  };
function camera() {
  const mode = leveled ? "level" : "raw";
  const recommended = state.route_camera?.[mode];
  const automatic = $("autoView").getAttribute("aria-pressed") === "true";
  if (automatic && recommended) $("camera").value = recommended;
  const name = $("camera").value;
  const cam = state.cameras?.[name];
  const plan = cam?.plan;
  const mount = info?.profile.cameras[name];
  $("mountView").textContent =
    mount && state.mode !== "stop"
      ? `설치 위치 (m) · 전후 ${fmt(mount.position_frd_m[0])} / 좌우 ${fmt(mount.position_frd_m[1])} · 상대 방위 ${fmt(mount.yaw_deg)}°` +
        (cam?.ignored_buoy_hits != null
          ? ` · 부표 신호 중 미채택 ${cam.ignored_buoy_hits}건 · 장애물 추정 ${cam.objects?.filter((o) => o.status === "obstacle").length ?? 0}건`
          : "")
      : "";
  if (cam?.objects) {
    const nearest = cam.objects
      .filter((o) => o.status === "obstacle")
      .sort((a, b) => a.distance_m - b.distance_m)[0];
    if (cam.visibility !== "ok")
      $("mountView").textContent += " · 시야 불량, 경로 보류";
    else if (nearest) {
      const type = { floating: "부유물", unknown: "미확인", buoy: "부표" }[
        nearest.kind
      ];
      const risk = {
        high: "위험 높음",
        caution: "주의",
        watch: "낮음",
        unknown: "위험 미정",
      }[nearest.risk];
      $("mountView").textContent +=
        ` · #${nearest.id} ${type} · ${risk} · 약 ${fmt(nearest.distance_m, 1)} m · 폭 ${fmt(nearest.width_m, 2)} m`;
    }
  }
  const zone = debrisView.largest(cam?.clusters);
  if (zone) $("mountView").textContent += " · " + debrisView.describe(zone);
  const goal = state.destination;
  $("goalReadout").hidden = !goal;
  if (goal)
    $("goalReadout").textContent =
      goal.status === "tracking"
        ? `목적지 ${fmt(goal.distance_m, 1)} m · 진방위 ${fmt(goal.bearing_deg, 1)}° · 선수 기준 ${goal.relative_deg < 0 ? "좌현" : "우현"} ${fmt(Math.abs(goal.relative_deg), 1)}° · 선폭 ${fmt(state.vessel.beam_m, 1)} m`
        : goal.status === "arrived"
          ? "도착 반경 3 m 이내"
          : "목적지 계산 범위 밖";
  $("planView").textContent = !state.pose
    ? "위치·자세 대기"
    : goal && goal.status !== "tracking"
      ? "목적지 표시 중지"
      : !state.route?.length
        ? "계획 항로 없음"
        : plan?.status === "outside_local_chart"
          ? "해도 범위 밖"
          : plan?.[mode] > 0 && plan.status !== "unverified"
            ? goal
              ? plan.status === "water"
                ? `${plan.detour ? (plan.side === "port" ? "좌현" : "우현") + " 우회" : plan.maneuver?.course_bias_deg === 0 ? "목적지 직행" : "수면"} 후보 ${fmt(plan.reach_m)} m · ${plan.maneuver ? "선회 반영" : "선회 미검증"}`
                : "직행 기준선 · 통항 미검증"
              : `분홍 선 · 계획 항로 ${plan.leg}구간` +
                (state.mode === "demo" ? " (합성)" : " · 통항 미검증")
            : recommended && recommended !== name
              ? `현재 시야 밖 · ${recommended} 권장`
              : plan?.status === "unverified"
                ? ({
                    near_goal: "목적지 근접",
                    visibility: "시야 불량",
                    no_clearance: "통과 폭 미확보",
                    missing_scene: "수면 분할 영상 필요",
                    chart_hold: encHold(plan),
                    missing_motion: "해도 검토에 선회 성능·센서 필요",
                    colregs_hold: "피항 조건과 이격을 충족하는 후보 없음 · 즉시 상황 확인",
                    ais_conflict: "AIS 이격 거리 부족 · 후보 보류",
                    ais_missing_motion: "AIS 접근 · 선회 성능 입력 필요",
                    no_maneuver: "선회 가능 구간 미확보",
                    slow: "대수속력 부족",
                    turn_limit: "현재 선회율 한계 초과",
                    missing_stw: "대수속력 대기",
                    missing_rot: "선회율 대기",
                    "missing_wind/Apparent": "풍속·풍향 대기",
                    missing_cogsog: "조류 또는 대지속력·침로 대기",
                    missing_variation: "자기편차 대기",
                    source_change: "센서 출처 변경",
                  }[plan.method] ??
                  (plan.method?.startsWith("invalid_")
                    ? "선회 센서값 확인"
                    : "수면 확인 범위 부족"))
                : "항로를 표시할 화면 없음";
  if (plan?.bow_gap_m != null || plan?.sail?.bow_gap_m != null)
    $("planView").textContent += " · 선수 쪽 옅은 띠는 선폭 참고용";
  if (cam?.motion) {
    const m = cam.motion;
    $("mountView").textContent +=
      ` · 대수 ${fmt((m.speed_mps * 3600) / 1852, 1)} kn · 진풍 ${fmt(m.wind_from_deg, 0)}°에서 ${fmt(m.wind_kn, 1)} kn · ${m.source === "estimated" ? "추정 " : ""}조류 ${fmt(m.current_to_deg, 0)}°로 ${fmt(m.current_kn, 2)} kn`;
    if (plan?.maneuver)
      $("planView").textContent +=
        ` · 최소 반경 ${plan.maneuver.min_radius_m == null ? "직진" : fmt(plan.maneuver.min_radius_m, 1) + " m"}`;
  }
  if (plan?.sail) {
    const sail = plan.sail,
      turn = sail.sailing;
    const message = turn
      ? `${turn.action === "hold" ? "현 택 유지" : fmt(turn.switch_s, 1) + "초 후 " + (turn.action === "tack" ? "태킹" : "자이빙")} · ${fmt(sail.reach_m)} m · 목적지 VMG ${fmt(turn.vmg_kn, 2)} kn`
      : ({
          missing_polar: "폴라 미등록",
          missing_limits: "선회 성능 미등록",
          missing_scene: "수면 분할 영상 필요",
          polar_angle: "폴라 풍각 밖",
          polar_wind: "폴라 풍속 밖",
          ais_conflict: "AIS 이격 거리 부족 · 후보 보류",
          chart_hold: encHold(sail),
          missing_motion: "선회 성능·센서 필요",
          colregs_hold: "피항 조건과 이격을 충족하는 후보 없음 · 즉시 상황 확인",
          no_sail: "범주 공간 미확보",
          no_vmg: "전진 불가",
          slow: "저속 보류",
          turn_limit: "선회율 한계 초과",
          near_goal: "목적지 근접",
          visibility: "시야 불량",
        }[sail.method] ?? "센서·시야 확인");
    const power = state.propulsion.includes("power")
      ? "기주 · " + $("planView").textContent + " / "
      : "";
    $("planView").textContent = power + "범주 · " + message;
  }
  for (const [modeName, route] of [["기주", plan], ["범주", plan?.sail]]) {
    const meet = route?.maneuver?.encounter;
    if (meet)
      $("planView").textContent += ` · ${modeName} ${meet.mmsi} ${meet.motion ? "예상 이격" : "마지막 위치와 거리"} ${fmt(meet.separation_m)} m (${fmt(meet.time_s,0)}초 후${meet.changing ? ", 변침·가감속" : ""}${meet.projected ? ", 연장 추정" : ""})`;
  }
  advice(cam);
  const ok = cam?.status === "ok";
  if (!ok) $("image").removeAttribute("src");
  $("image").hidden = !ok;
  $("empty").hidden = ok;
  if (ok)
    $("image").src =
      "data:image/jpeg;base64," + (leveled ? cam.level : cam.raw);
  else
    $("empty").textContent =
      state.mode === "sensor"
        ? "센서 전용 모드"
        : messages[cam?.status] || cam?.status || "영상 대기 중";
  const wave = cam?.heave ?? state.heave,
    flex = cam?.flex;
  $("heave").textContent = wave?.up_m == null ? "—" : fmt(wave.up_m, 2) + " m";
  $("flex").textContent =
    flex && ["direct", "horizon"].includes(flex.source)
      ? flex.delta_ypr_deg
          .slice(1)
          .map((a) => fmt(a, 2) + "°")
          .join(" / ")
      : "—";
  motionSource("waveSource", wave);
  motionSource("flexSource", flex);
  if (flex?.source === "direct")
    $("flexSource").textContent +=
      " · 방위 " + fmt(flex.delta_ypr_deg[0], 2) + "°";
  $("height").textContent = ok ? fmt(cam.height_m, 2) + " m" : "—";
  $("yaw").textContent = ok ? fmt(cam.heading_deg) + "°" : "—";
  $("lens").textContent = ok
    ? cam.lens === "estimated"
      ? "화각 추정"
      : "보정 파일"
    : "—";
  chart();
}
function packets() {
  const items = state.packets || {},
    box = $("packets");
  const keys = Object.keys(items).sort();
  if (box.dataset.keys !== JSON.stringify(keys)) {
    box.dataset.keys = JSON.stringify(keys);
    box.replaceChildren();
    if (!keys.length) {
      let msg = el("div");
      msg.textContent = "수신한 데이터가 없습니다.";
      box.append(msg);
    }
    for (const k of keys) {
      const row = el("details");
      row.append(el("summary"), el("pre"));
      box.append(row);
    }
  }
  keys.forEach((k, i) => {
    let r = items[k],
      row = box.children[i],
      tag = el("span");
    tag.textContent = fmt(r.age_s, 2) + " s";
    let value =
      r.value ??
      (k === "attitude"
        ? [r.roll_deg, r.pitch_deg]
        : k === "position"
          ? [r.lat, r.lon]
          : (r.heading_deg ??
            r.var_deg ??
            r.fix ??
            r.drift_kn ??
            r.sog_kn ??
            r.speed_kn ??
            r.stw_kn ??
            r.depth_m ??
            r.rot_degmin));
    if (typeof value === "number") value = fmt(value, 2);
    if (Array.isArray(value))
      value = value
        .map((n) =>
          typeof n === "number" ? fmt(n, k === "position" ? 5 : 1) : n,
        )
        .join(" / ");
    if (value != null)
      tag.textContent =
        String(value) +
        ({
          wind: " kn",
          current: " kn",
          cogsog: " kn",
          stw: " kn",
          rot: " °/min",
          depth: " m",
          attitude: "°",
          variation: "°",
          heading: "°",
        }[k] || "") +
        "  ·  " +
        tag.textContent;
    row.firstChild.replaceChildren(k + (r.pgn ? " · " + r.pgn : ""), tag);
    row.lastChild.textContent = JSON.stringify(r, null, 2);
  });
}
let oseanMenu = "";
function oseanStatus(s) {
  const o = s.osean;
  $("oseanBar").hidden = !o;
  $("setGoal").disabled = !!o || !!s.resonance || s.axiom?.src != null;
  if ($("setGoal").disabled) {
    $("goalForm").hidden = true;
    $("setGoal").setAttribute("aria-expanded","false");
    $("encCross").disabled = true;
  }
  if (!o) {
    oseanMenu = "";
    $("oseanError").textContent = "";
    return;
  }
  const menu = $("oseanPlan");
  const key = JSON.stringify([s.session, o.plans]);
  if (key !== oseanMenu) {
    oseanMenu = key;
    menu.replaceChildren(new Option("선박에 저장된 항로 선택", ""));
    for (const p of o.plans || []) menu.add(new Option(p.name + " · " + p.id, p.id));
  }
  menu.hidden = o.status !== "select";
  $("oseanApply").hidden = menu.hidden;
  $("oseanApply").disabled = paused || !menu.value;
  $("oseanEnd").hidden = !o.selected || o.source === "app";
  $("oseanEnd").disabled = paused;
  const status = {
    select: o.plans?.length ? "항로 선택 대기" : "저장된 항로 없음",
    waiting: o.source === "app" ? "항해 중 앱 연결 대기" : "서버 조회 중", auth: "로그인 토큰 또는 승선 권한 확인", unavailable: "서버 연결 오류",
    oversize: "서버 응답 용량 초과", inactive: "장비·항로 비활성 또는 항차 종료",
    wrong_boat: "선박 또는 항로 ID 불일치", invalid: "응답 형식 확인", stale: "항로 갱신 지연",
    stale_gps: "GPS 시각 확인", no_fix: "선박 관리 화면에서 시토크 위치 전송 확인",
    bad_fix: "위치 시각 불일치·역전", gps_mismatch: "선내 GPS와 위치 불일치",
    no_route: "계산된 항로 없음", ready: "선내 위치·자세 대기", off_route: "계획선에서 이탈",
    ambiguous: "현재 구간 불명확", arrived: "마지막 지점 도착",
    missed_waypoint: "경유지 통과 미확인 · 오씨안에서 재탐색",
    active: "구간 " + o.index + "/" + (o.total - 1) + (o.intermediate ? " · 중간점" : ""),
  };
  const active = o.status === "active";
  $("oseanState").className = active ? "ok" : o.selected ? "aisAlert" : "";
  $("oseanState").textContent = [o.name, o.model, status[o.status] || o.status,
    o.selected && !active && o.status !== "arrived" ? "추천 보류" : ""].filter(Boolean).join(" · ");
  $("oseanFix").textContent = [
    o.gps_status ? status[o.gps_status] : o.age_s != null
      ? (o.source === "app" ? "앱 GPS " : "서버 GPS ") + o.latlon.map(v => fmt(v, 5) + "°").join(" / ") + " · " + fmt(o.age_s, 1) + "초 전" : "",
    o.sog_kn != null ? "앱 SOG " + fmt(o.sog_kn, 1) + " kn" : "",
    o.cog_deg != null ? "앱 COG " + fmt(o.cog_deg, 1) + "°" : "",
    o.cloud_xte_m != null ? (o.source === "app" ? "앱 이탈 " : "서버 이탈 ") + fmt(o.cloud_xte_m, 1) + " m" : "",
    o.cloud_remaining_m != null ? (o.source === "app" ? "앱 잔여 " : "서버 잔여 ") + fmt(o.cloud_remaining_m/1852, 2) + " NM" : "",
    o.source === "app" && o.gps_delta_m != null ? "앱·선내 GPS 차이 " + fmt(o.gps_delta_m, 1) + " m" :
      o.aligned_delta_m != null ? "수집 구간 최소 위치 차 " + fmt(o.aligned_delta_m, 1) + " m" : "",
    o.xte_m != null ? "선내 GPS 이탈 " + fmt(o.xte_m, 1) + " m" : "",
    o.remaining_m != null ? "계획 잔여 " + fmt(o.remaining_m/1852, 2) + " NM" : "",
    active ? "하늘색 점선 · 오씨안 계획" : "",
  ].filter(Boolean).join("  /  ");
}
async function chooseOsean(plan) {
  $("oseanError").textContent = "";
  try {
    if (paused || !state.session) throw Error("연결 및 화면 정지 상태 확인");
    await deviceRequest("/osean", {session:state.session,plan}, new AbortController());
  } catch (e) { $("oseanError").textContent = e.message; }
}
$("oseanPlan").onchange = () => { $("oseanApply").disabled = paused || !$("oseanPlan").value; };
$("oseanApply").onclick = () => chooseOsean($("oseanPlan").value);
$("oseanEnd").onclick = () => chooseOsean(null);

function navigationFeed({ axiom, resonance }) {
  const panel = $("navigationFeed");
  const labels = {
    active: "안내 중", inactive: "안내 없음", stale: "수신 만료",
    waiting: "대기", terminated: "안내 종료", unavailable: "연결 오류",
  };
  const lines = [];
  if (resonance) {
    const r = resonance;
    lines.push("Resonance · " + labels[r.status] +
      (r.latlon ? " · 경유지 " + (r.index + 1) + "/" + r.total : ""));
  }
  if (axiom) {
    const a = axiom, g = a.gateway || {}, h = g.health;
    if (g.fw) lines.push("SeaTalk " + g.fw + (g.via ? " · " + g.via : ""));
    if (h) {
      const bus = h.state !== "running" ? h.state :
        h.receiving == null ? "비교 대기" : h.receiving ? "수신 중" : "수신 증가 없음";
      lines.push("CAN " + bus + " · 누락 " + (h.rxMissed ?? "—") +
        " · TCP 드롭 " + (h.netDrops ?? "—"));
    }
    if (g.seen_since_boot)
      lines.push("부팅 후 관측 PGN · " + (g.seen_since_boot.join(", ") || "없음"));
    lines.push("NMEA 항로 · " + (a.src == null ? "관찰만" : "선택 SRC " + a.src)
      + (a.raw ? " · RAW 켜짐" : a.raw === false ? " · RAW 꺼짐" : " · RAW 응답 대기") + (a.errors ? " · 오류 " + a.errors : ""));
    for (const r of a.sources) {
      const leg = r.leg, page = r.last_route_page;
      lines.push("SRC " + r.src + (r.product ? " " + r.product : "") + " · " + labels[r.status] +
        (leg ? " · WP " + (leg.waypoint_id ?? "—") + " · " + fmt(leg.distance_m) + " m" : "") +
        (r.xte ? " · XTE " + fmt(r.xte.xte_m, 2) + " m" : "") +
        (page ? " · 마지막 수신 " + page.name + " (" + page.waypoints.length + "개)" : ""));
    }
  }
  panel.hidden = !lines.length;
  panel.replaceChildren(...lines.map((line) => {
    const row = document.createElement("div");
    row.textContent = line;
    return row;
  }));
}
function render(s) {
  navigationFeed(s);
  state = s;
  radarStatus(s.radar);
  trafficStatus(s.traffic);
  encStatus(s);
  oseanStatus(s);
  showModes();
  const p = s.pose,
    mode = s.mode;
  $("mode").textContent = modes[mode] || "연결 확인";
  $("mode").className = ["sensor", "live"].includes(mode) ? "live" : "";
  $("status").textContent = paused
    ? "화면 정지 · 이전 데이터"
    : messages[s.message] || s.message || messages[s.status] || s.status;
  $("status").className = !paused && p ? "ok" : "";
  $("source").textContent = ["live", "sensor"].includes(mode)
    ? "SeaTalk · 수신 후 경과"
    : mode === "demo"
      ? "시뮬레이션"
      : mode === "replay"
        ? "로그"
        : "수신 대기";
  $("clock").textContent =
    s.timestamp == null
      ? ""
      : s.timestamp > 1e9
        ? new Date(s.timestamp * 1000).toLocaleTimeString("ko-KR", {
            hour12: false,
          })
        : "T + " + fmt(s.timestamp) + " s";
  if (!p) history = [];
  else if (!paused && history.at(-1) !== p) {
    history.push(p);
    history = history.slice(-76);
  }
  for (let [id, k] of [
    ["hdg", "heading"],
    ["roll", "roll"],
    ["pitch", "pitch"],
  ])
    $(id).textContent = p ? fmt(p[k]) + "°" : "—";
  $("position").replaceChildren(
    ...(p
      ? [fmt(s.center[0], 6) + "°", el("br"), fmt(s.center[1], 6) + "°"]
      : ["—"]),
  );
  $("count").textContent = s.cells?.length ?? "";
  metrics(p);
  camera();
  packets();
  if (editing && $("dialog").open && $("heel").checked) drawRig();
}
// A recorded camera-only comparison must never inherit the dashboard pose.
const trialPlayer = $("trialPlayer");
function playTrial(marked, time, resume, clip = "ferry") {
  const choice = clip === "choice",
    live = clip === "realtime",
    goal = clip === "destination";
  realtime.stop();
  $("rtTab").setAttribute("aria-pressed", live);
  $("realtime").hidden = !live;
  trialPlayer.hidden = live;
  $("trialSwitch").setAttribute("aria-pressed", choice);
  $("trialFerry").setAttribute("aria-pressed", clip === "ferry");
  $("destinationTrial").setAttribute("aria-pressed", goal);
  $("choiceNote").hidden = !choice;
  $("destinationNote").hidden = !goal && !live;
  for (const id of ["trialCompare", "trialSummary", "trialNote", "trialCredit"])
    $(id).hidden = choice || goal || live;
  if (live) {
    trialPlayer.pause();
    trialPlayer.removeAttribute("src");
    trialPlayer.load();
    realtime.start();
    return;
  }
  trialPlayer.setAttribute(
    "aria-label",
    goal
      ? "CANOE 목적지 추적 시험"
      : choice
        ? "카메라 자동 선택 합성 시험"
        : "시애틀행 페리에서 촬영한 항해 영상",
  );
  $("trialCompare").setAttribute("aria-pressed", marked);
  $("trialCompare").textContent = marked ? "AI 표시 켬" : "AI 표시 끔";
  trialPlayer.onloadedmetadata = () => {
    if (!$("routeTrial").open) return;
    trialPlayer.currentTime = time;
    if (resume) trialPlayer.play().catch(() => {});
  };
  trialPlayer.src = goal
    ? "/trial/destination.mp4"
    : choice
      ? "/trial/camera-choice.mp4"
      : marked
        ? "/trial/review.mp4"
        : "/trial/source.mp4";
}
$("rtTab").onclick = () => {
  if ($("realtime").hidden) playTrial(true, 0, true, "realtime");
};
$("trialSwitch").onclick = () => playTrial(true, 0, true, "choice");
$("trialFerry").onclick = () => playTrial(true, 0, true);
$("destinationTrial").onclick = () => playTrial(true, 0, true, "destination");
$("trialCompare").onclick = () =>
  playTrial(
    $("trialCompare").getAttribute("aria-pressed") !== "true",
    trialPlayer.currentTime,
    !trialPlayer.paused,
  );
$("openTrial").onclick = () => {
  $("routeTrial").showModal();
  const online =
    info.realtime &&
    (!info.trial ||
      location.hash === "#realtime" ||
      (location.hash !== "#route-test" &&
        ["demo", "stop"].includes(info.mode)));
  playTrial(
    true,
    0,
    true,
    online ? "realtime" : info.trial.destination ? "destination" : "ferry",
  );
};
$("trialClose").onclick = () => $("routeTrial").close();
$("routeTrial").onclose = () => {
  realtime.stop();
  trialPlayer.pause();
  trialPlayer.removeAttribute("src");
  trialPlayer.load();
  if (["#route-test", "#realtime"].includes(location.hash))
    window.history.replaceState(null, "", location.pathname);
};
function config(data) {
  info = data;
  $("openTrial").hidden = !data.trial && !data.realtime;
  $("rtTab").hidden = !data.realtime;
  $("rtSequence").replaceChildren(
    ...(data.sequences ?? []).map(
      (s, i) =>
        new Option(
          s.endsWith("11-31") ? "8월 21일 오전" : "8월 21일 오후",
          String(i),
        ),
    ),
  );

  $("trialFerry").hidden = !data.trial;
  if (data.trial) {
    const { frames, candidates, detours, ignored, foreground } = data.trial;
    $("trialSwitch").hidden = !data.trial.choice;
    $("destinationTrial").hidden = !data.trial.destination;
    $("trialFerry").hidden =
      !data.realtime && !data.trial.choice && !data.trial.destination;
    $("trialSummary").classList.toggle("pink", data.trial.color === "magenta");
    const auto = foreground === "semantic_temporal";
    $("railKey").hidden = !auto;
    $("trialNote").textContent =
      (auto
        ? `난간 등 선체로 추정한 부표 검출 ${ignored.toLocaleString("ko-KR")}건을 제외했습니다. `
        : "난간과 화면 가장자리를 수동으로 제외한 이전 시험입니다. ") +
      "측면 영상에 동기화된 GPS·자세·계획 항로가 없어 수면 후보만 표시합니다. 실제 항해에 사용할 수 없습니다.";
    $("trialCounts").textContent =
      `총 ${frames}프레임 · 후보 ${candidates}${auto ? " (우회 " + detours + ")" : ""} · 보류 ${frames - candidates}`;
  }
  $("trialError").textContent = "";
  $("reefNow").value = "";
  $("vessel").textContent =
    info.profile.vessel.name === "Demo 36"
      ? "선박 설정 필요"
      : info.profile.vessel.name;
  let choice = $("camera").value;
  const names = Object.keys(info.profile.cameras);
  if (info.mode === "live")
    choice = names.find((k) => info.profile.cameras[k].device != null);
  if (info.mode === "replay") choice = info.videoNames?.[0];
  $("camera").replaceChildren(
    ...names.map((k) => new Option(k, k, false, k === choice)),
  );
}
async function pollCollector() {
  const panel = $("collectorStatus");
  try {
    const data = await (await fetch("/collector", { signal: AbortSignal.timeout(3000) })).json();
    panel.hidden = !data;
    if (data) {
      const counts = data.counts || {};
      const labels = {
        recording: "수집 중 · XTE " + (counts[129283] || 0) +
          " · 목적지 " + (counts[129284] || 0) + " · 항로 " + (counts[129285] || 0) + "건",
        connecting: "연결 시도 중",
        waiting: "재접속 대기 · " + data.reason,
        stale: "상태 갱신 중단",
        unavailable: "상태 확인 불가",
      };
      panel.textContent = "Axiom 자동 기록 · " + labels[data.status];
    }
  } catch {
    panel.hidden = true;
  }
  setTimeout(pollCollector, 3000);
}
pollCollector();
async function poll() {
  const mark = revision;
  if (!paused && !($("routeTrial").open && !$("realtime").hidden)) {
    try {
      const s = await (
        await fetch("/state", { signal: AbortSignal.timeout(3000) })
      ).json();
      if (s.mode !== info.mode && revision === mark)
        config(await (await fetch("/info")).json());
      if (!paused && revision === mark) render(s);
    } catch {
      if (!paused && mark === revision) render({ status: "offline" });
    }
  }
  setTimeout(poll, 210);
}
// The voyage service owns recording boundaries. Never send these to /control.
function setupVoyageControls() {
  const controls = $("voyageControls");
  if (!controls) return;
  const local = ["localhost", "127.0.0.1"].includes(location.hostname);
  if (local && !controls.hasAttribute("data-voyage-lan")) return;
  if (!local && location.pathname !== "/bev") return;

  const start = $("voyageStart"), stop = $("voyageStop"), status = $("voyageStatus");
  const dialog = $("voyageConfirm"), accept = $("voyageAccept");
  controls.hidden = false;
  if (local) {
    const monitor = $("voyageMonitor");
    if (monitor?.hasAttribute("data-installed")) {
      monitor.hidden = false;
      monitor.onclick = () => window.open("http://127.0.0.1:8793/", "_blank", "noopener");
    }
    const replay = $("voyageReplay");
    if (replay?.hasAttribute("data-installed")) {
      replay.hidden = false;
      replay.onclick = () => window.open("http://127.0.0.1:8791/", "_blank", "noopener");
    }
    // The loopback-only sensor server has a self-only CSP and no archive API.
    // Open the same BEV page on the ship's HTTPS host for explicit confirmation.
    status.textContent = "관측 기록 · 새 창에서 확인";
    start.disabled = stop.disabled = false;
    for (const [button, action] of [[start, "start"], [stop, "stop"]]) {
      button.onclick = () => window.open(
        "https://occ-net.local/bev#confirm-" + action, "_blank", "noopener",
      );
    }
    return;
  }

  const back = document.querySelector('body > a[href="/"]');
  if (back) back.textContent = "← 항해 기록 · 해도";
  const time = new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul", hourCycle: "h23",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
  let active, busy = false, version = 0, timer;
  let request = location.hash.match(/^#confirm-(start|stop)$/)?.[1];
  if (request) window.history.replaceState(null, "", location.pathname);
  function show(text, style = "") {
    status.textContent = text;
    status.className = style;
  }
  function confirmAction(action) {
    if (busy || active === undefined || dialog.open) return;
    const ending = action === "stop";
    if (ending !== Boolean(active)) return;
    $("voyageQuestion").textContent = ending ? "관측을 중지할까요?" : "관측을 시작할까요?";
    $("voyageDetails").textContent = ending
      ? time.format(active.start * 1000) + "에 시작한 구간을 ZIP으로 저장합니다. 원본 수집은 계속됩니다."
      : "지금부터 새 구간을 기록하고 중지할 때 ZIP 파일로 저장합니다.";
    accept.textContent = ending ? "중지하고 저장" : "관측 시작";
    accept.dataset.action = action;
    const expected = active?.id ?? null;
    accept.onclick = () => {
      dialog.close();
      if (!busy && active !== undefined && (active?.id ?? null) === expected)
        submit(action, expected);
    };
    dialog.showModal();
  }
  function renderSessions(data) {
    const next = data.active ? data.items.find(item => item.id === data.active) : null;
    if (next === undefined) throw Error("Missing observation");
    if (dialog.open && active?.id !== next?.id) dialog.close();
    active = next;
    start.disabled = busy || !!active;
    stop.disabled = busy || !active;
    const recent = data.items[0];
    if (active) show("● 관측 중 · " + time.format(active.start * 1000) + " 시작", "live");
    else if (recent?.state === "pending") show("ZIP 저장 중");
    else if (recent?.state === "retry") show("ZIP 저장 재시도 중", "warn");
    else show(recent?.file ? "관측 대기 · ZIP 저장 완료" : "관측 대기");
    status.title = recent?.file || "";
    if (request) {
      const action = request;
      request = null;
      confirmAction(action);
    }
  }
  function unavailable(message) {
    if (dialog.open) dialog.close();
    active = undefined;
    start.disabled = stop.disabled = true;
    show(message, "warn");
  }
  async function update() {
    if (busy) return;
    const ticket = ++version;
    try {
      const response = await fetch("/recording", {cache: "no-store", signal: AbortSignal.timeout(4000)});
      if (!response.ok) throw Error();
      const data = await response.json();
      if (ticket === version) renderSessions(data.observations);
    } catch {
      if (ticket === version) unavailable("관측 상태 확인 불가 · 재시도 중");
    } finally {
      if (ticket === version) timer = setTimeout(update, 2000);
    }
  }
  async function submit(action, expected) {
    ++version;
    clearTimeout(timer);
    busy = start.disabled = stop.disabled = true;
    show(action === "start" ? "관측 시작 중" : "중지 요청 중");
    try {
      const res = await fetch("/observation/" + action, {
        method: "POST",
        headers: {"X-OCC-Observation": "1", "Content-Type": "application/json"},
        body: JSON.stringify({expected}), signal: AbortSignal.timeout(6000),
      });
      if (!res.ok) throw Error();
      const data = await res.json();
      busy = false;
      renderSessions(data);
    } catch {
      busy = false;
      unavailable("관측 상태를 다시 확인합니다");
    }
    timer = setTimeout(update, 1000);
  }
  $("voyageCancel").onclick = () => dialog.close();
  start.onclick = () => confirmAction("start");
  stop.onclick = () => confirmAction("stop");
  update();
}
setupVoyageControls();

$("pause").onclick = () => {
  paused = !paused;
  $("pause").textContent = paused ? "표시 재개" : "표시 일시정지";
  render(state);
};
$("camera").onchange = () => {
  $("autoView").setAttribute("aria-pressed", "false");
  camera();
};
$("autoView").onclick = () => {
  $("autoView").setAttribute(
    "aria-pressed",
    $("autoView").getAttribute("aria-pressed") !== "true",
  );
  camera();
};
$("level").onclick = () => {
  leveled = !leveled;
  $("level").textContent = "수평 보정 " + (leveled ? "켬" : "끔");
  $("level").setAttribute("aria-pressed", leveled);
  camera();
};
for (let id of ["range", "showAIS", "plan", "fov", "marks", "area", "radarEcho", "radarDoppler", "radarOccupied"])
  $(id).onchange = chart;
$("map").onpointermove = (e) => {
  let f = (e.target.clientHeight / 2 - e.offsetY) / scale,
    r = (e.offsetX - e.target.clientWidth / 2) / scale;
  let closest, limit = 10;
  for (const point of state.radar?.layer?.points ?? []) {
    const [forward, right, , sign, used] = point;
    if (!(sign ? $("radarDoppler").checked : $("radarEcho").checked) &&
        !(used && $("radarOccupied").checked)) continue;
    const distance = Math.hypot(forward / 10 - f, right / 10 - r) * scale;
    if (distance < limit) { closest = point; limit = distance; }
  }
  if (closest) {
    const [forward, right, , sign, used, raw] = closest;
    const angle = (Math.atan2(right, forward) / rad + 360) % 360;
    $("mouse").textContent = [
      sign > 0 ? "접근" : sign < 0 ? "이탈" : "반사",
      fmt(Math.hypot(forward, right) / 10) + " m",
      "선수 기준 " + fmt(angle) + "°",
      "원시값 " + raw,
      used ? "점유" : "관측",
    ].join(" · ");
    return;
  }
  $("mouse").textContent = state.pose || state.radar?.layer
    ? (f >= 0 ? "전방 " : "후방 ") +
      fmt(Math.abs(f)) +
      "m  " +
      (r >= 0 ? "우현 " : "좌현 ") +
      fmt(Math.abs(r)) +
      "m"
    : "";
};
$("map").onpointerleave = () => ($("mouse").textContent = "");
new ResizeObserver(() => {
  chart();
  metrics(state.pose);
}).observe($("map"));
const controls = new WeakMap();
function field(label, obj, key, type = "number", optional = false) {
  let l = el("label"),
    input = el("input");
  input.type = type;
  input.step = "any";
  input.required = !optional;
  input.value = obj[key] ?? "";
  input.oninput = () => {
    obj[key] =
      input.value === "" && optional
        ? null
        : type === "number"
          ? input.valueAsNumber
          : input.value;
  };
  if (!controls.has(obj)) controls.set(obj, {});
  controls.get(obj)[key] = input;
  l.append(label, input);
  $("fields").append(l);
  return input;
}
function line(text, tag = "p") {
  let l = el(tag);
  l.textContent = text;
  $("fields").append(l);
  return l;
}
function coords(obj) {
  ["선수 X (m)", "우현 Y (m)", "아래 Z (m)"].forEach((n, i) =>
    field(n, obj, i),
  );
}
function choice(text, obj, key, options) {
  const label = el("label"),
    select = el("select");
  for (const [value, title] of Object.entries(options))
    select.add(new Option(title, value, false, value === obj[key]));
  select.onchange = () => {
    obj[key] = select.value;
    drawRig();
  };
  label.className = "wide";
  label.append(text, select);
  $("fields").append(label);
}
function reefPositions(v) {
  const settings = (v.reef_sensors ??= {});
  line("리핑 위치 자동 인식", "h3");
  line(
    "센서가 없으면 수동 기록을 사용합니다. 풀 메인부터 각 단계의 실측값을 순서대로 입력하세요. 등록한 모든 센서가 일치해야 합니다.",
  );
  for (const [name, spec] of Object.entries(settings)) {
    line(lineNames[name] + " · " + name, "h3");
    spec.unit ??= "mm";
    choice("단위", spec, "unit", { mm: "mm", pct: "%" });
    field("허용 오차", spec, "tolerance");
    const marks = field(
      "단계별 위치 · 쉼표로 구분",
      { value: spec.marks.join(", ") },
      "value",
      "text",
    );
    marks.parentNode.className = "wide";
    marks.oninput = () => {
      spec.marks = marks.value
        .split(",")
        .map((v) => (v.trim() ? Number(v) : null));
    };
    const zero = field(
      "원점 ID (선택)",
      { id: spec.zero_id ?? "" },
      "id",
      "text",
      true,
    );
    zero.oninput = () => {
      spec.zero_id = zero.value.trim();
    };
    const remove = line("센서 제외", "button");
    remove.type = "button";
    remove.onclick = () => {
      delete settings[name];
      profile();
    };
  }
  const add = el("select");
  add.setAttribute("aria-label", "리핑 위치 센서 추가");
  add.add(new Option("+ 위치 센서 추가", ""));
  for (const [name, label] of Object.entries(lineNames))
    if (!settings[name]) add.add(new Option(label, name));
  if (add.options.length > 1) {
    add.className = "wide";
    $("fields").append(add);
    add.onchange = () => {
      if (!add.value) return;
      settings[add.value] = { unit: "mm", tolerance: null, marks: [] };
      profile();
    };
  }
}
function profile() {
  $("fields").replaceChildren();
  let v = draft.vessel;
  field("선박 이름", v, "name", "text").parentNode.className = "wide";
  field("전장 (m)", v, "length_m");
  field("선폭 (m)", v, "beam_m");
  field("흘수 (m)", v, "draft_m");
  line("AIS 상대선", "h3");
  field("자선 MMSI (선택)", v, "own_mmsi", "text", true).pattern = "[0-9]{9}";
  field("최소 이격 (m)", v, "ais_clearance_m");
  field("예측 시간 (초)", v, "ais_horizon_s");
  line("이격은 자선 중심과 상대선 AIS 안테나 간 거리입니다. 선박 크기와 해역에 맞게 조정하세요.");
  const turn = el("button");
  turn.type = "button";
  turn.textContent = v.maneuver ? "선회 설정 해제" : "선회 성능 입력";
  turn.onclick = () => {
    v.maneuver = v.maneuver ? null : {};
    profile();
  };
  $("fields").append(turn);
  if (v.maneuver) {
    line("선박별 선회 성능", "h3");
    line(
      "일정한 대수속력을 유지하는 기주 조건입니다. 선회 시험값을 입력하세요. 응답 지연에는 영상 처리와 조타 지연을 포함하세요.",
    );
    for (const [key, label] of Object.entries({
      radius_m: "최소 선회 반경 (m)",
      yaw_dps: "최대 선회율 (°/s)",
      yaw_accel_dps2: "최대 각가속도 (°/s²)",
      lateral_mps2: "최대 횡가속도 (m/s²)",
      delay_s: "응답 지연 (s)",
      windage: "측풍 대비 횡이동 속도 비율 (0~0.25)",
    }))
      field(label, v.maneuver, key);
  } else line("선회 성능을 입력하기 전에는 영상 기반 경로만 표시합니다.");
  const togglePolar = el("button");
  togglePolar.type = "button";
  togglePolar.textContent = v.polar ? "폴라 등록 해제" : "범주 폴라 등록";
  togglePolar.onclick = () => {
    v.polar = v.polar ? null : {};
    profile();
  };
  $("fields").append(togglePolar);
  if (v.polar) {
    const polar = v.polar;
    line("범주용 선속표 · 단위 kn", "h3");
    line(
      "첫 행에 TWS와 진풍각(°)을 쓰고 다음 행부터 진풍속과 각 풍각의 대수속력을 입력하세요. 첫 풍각은 풍상 한계입니다. 쉼표 또는 탭으로 구분합니다.",
    );
    const table = el("textarea");
    table.className = "wide";
    table.required = true;
    table.rows = 5;
    table.setAttribute("aria-label", "선박별 폴라 표");
    table.placeholder = "TWS,40,60,90,120,150,180";
    const rows = polar.tws_kn ?? [];
    if (polar.twa_deg)
      table.value = [
        ["TWS", ...polar.twa_deg],
        ...rows.map((tw, i) => [tw, ...polar.boat_kn[i]]),
      ]
        .map((row) => row.join(","))
        .join("\n");
    table.oninput = () => {
      const [header, ...rows] = table.value
        .trim()
        .split(/\r?\n/)
        .map((line) => line.split(/[,\t]/).map((x) => x.trim()));
      const angles = header.slice(1).map(Number);
      polar.twa_deg = angles;
      polar.tws_kn = rows.map((row) => Number(row[0]));
      polar.boat_kn = rows.map((row) => row.slice(1).map(Number));
      const ordered = (xs) =>
        xs.length >= 2 &&
        xs.every(
          (x, i) => x > 0 && Number.isFinite(x) && (!i || x > xs[i - 1]),
        );
      table.setCustomValidity(
        ordered(angles) &&
          ordered(polar.tws_kn) &&
          polar.boat_kn.every(
            (row) =>
              row.length === angles.length &&
              row.every((x) => x > 0 && Number.isFinite(x)),
          )
          ? ""
          : "풍각·풍속은 오름차순, 선속은 양수로 모든 칸을 입력하세요.",
      );
    };
    $("fields").append(table);
    for (const [key, label] of Object.entries({
      tack_s: "태킹 후 재가속 대기 (s)",
      gybe_s: "자이빙 후 재가속 대기 (s)",
      response_s: "선속 응답 시정수 (s)",
      coast_s: "관성 감속 시정수 (s)",
    }))
      field(label, polar, key);
    line("범주 추천에는 선회 성능과 현재 세일 조합의 폴라가 모두 필요합니다.");
  }
  const reefs = field(
    "메인 리핑 기준 진풍속 (kn)",
    { value: v.reef_kn.join(", ") },
    "value",
    "text",
    true,
  );
  reefs.parentNode.className = "wide";
  reefs.placeholder = "선박 기준에 따라 1~3단을 쉼표로 구분";
  reefs.oninput = () => {
    v.reef_kn = reefs.value.trim() ? reefs.value.split(",").map(Number) : [];
  };
  line("선박 매뉴얼의 진풍속 기준만 입력하세요. 비우면 실선 추천을 끕니다.");
  field(
    "리핑 학습용 세일 조합 이름",
    v,
    "reef_plan",
    "text",
  ).parentNode.className = "wide";
  line("메인이나 앞돛 조합이 바뀌면 새 이름을 사용하세요.");
  reefPositions(v);
  choice("선체 상하 변위", v, "heave_mode", {
    auto: "자동 · 변위 센서 또는 고정 RTK",
    direct: "변위 센서만",
    gnss: "실험용 · 일반 GNSS 고도 포함",
    off: "끄기",
  });
  line("GPS 안테나 위치", "h3");
  line("선체 중앙의 평수면이 원점입니다. 수면 위 3 m라면 Z에 −3을 입력합니다.");
  coords(v.gnss_frd_m);
  field("자편각 (° · 동편 +)", draft.sensors, "variation_deg", "number", true);
  draft.sensors.attitude_gap_s ??= 0.4;
  field("자세 최대 간격 (초)", draft.sensors, "attitude_gap_s");
  draft.sensors.max_gap_s ??= 1.5;
  field("전체 최대 간격 (초)", draft.sensors, "max_gap_s");
  line(
    "자편각이 비어 있으면 게이트웨이 값을 사용합니다. 자북 기준일 때만 적용합니다.",
  );
  for (let [name, cam] of Object.entries(draft.cameras)) {
    line("카메라　/　" + name, "h3");
    coords(cam.position_frd_m);
    field("방위 (° · 우현 +)", cam, "yaw_deg");
    field("피치 (° · 위 +)", cam, "pitch_deg");
    field("롤 (° · 우현 아래 +)", cam, "roll_deg");
    if (!cam.intrinsics) field("수평 화각 (°)", cam, "hfov_deg");
    field("시간 보정 (초)", cam, "offset_s");
    const index = field("장치 번호", cam, "device", "number", true);
    index.min = "0";
    index.step = "1";
    const assigned = line(
      cam.device_name ? "배정 기기 · " + cam.device_name : "",
    );
    assigned.hidden = !cam.device_name;
    index.addEventListener("input", () => {
      cam.device_name = null;
      assigned.hidden = true;
    });
    choice("설치각 보정", cam, "flex_mode", {
      auto: "자동 · 카메라별 센서 또는 수평선",
      horizon: "영상 수평선만",
      direct: "카메라별 센서만",
      off: "끄기",
    });
    const pivotLink = el("label"),
      toggle = el("input");
    pivotLink.className = "wide";
    toggle.type = "checkbox";
    toggle.checked = !!cam.pivot_frd_m;
    toggle.onchange = () => {
      cam.pivot_frd_m = toggle.checked ? [0, 0, 0] : null;
      profile();
    };
    pivotLink.append(toggle, " 굽힘 기준점에서 렌즈 이동량 추정");
    $("fields").append(pivotLink);
    if (cam.pivot_frd_m) {
      line("실측한 유효 회전 중심을 선체 좌표로 입력하세요. 모르면 꺼 두세요.");
      coords(cam.pivot_frd_m);
    }
    if (Object.keys(draft.cameras).length > 1) {
      let remove = line(name + " 제외", "button");
      remove.type = "button";
      remove.onclick = () => {
        delete draft.cameras[name];
        profile();
      };
    }
  }
  line(
    "기기 검색과 미리보기는 상단 카메라 설정에서 가능합니다. 번호를 직접 바꾸면 이름 연결이 해제됩니다. 빈 번호는 실시간 촬영에서 제외됩니다.",
  );
  let add = line("+ 카메라 추가", "button");
  add.type = "button";
  add.onclick = () => {
    let i = 1;
    while (draft.cameras["cam" + i]) i++;
    draft.cameras["cam" + i] = {
      position_frd_m: [0, 0, -2],
      yaw_deg: 0,
      pitch_deg: 0,
      roll_deg: 0,
      hfov_deg: 90,
      offset_s: 0,
      device: null,
    };
    profile();
    $("mount").value = "cam" + i;
    mountControls();
    $("fields").lastChild.scrollIntoView();
  };
  chooseMount();
}
// Camera setup uses the same macOS capture devices as live BEV. Discovery
// never opens a video stream. Only a deliberate preview requests frames.
let noticeTimeout,
  inventory = [],
  scanning,
  previewRequest,
  savingDevices = false;
const devicesOpen = () => $("dialog").open && !$("devicePane").hidden;

function previewMessage(message, kind = "") {
  const status = $("previewInfo");
  status.textContent = message;
  status.dataset.on = kind === "on";
  status.dataset.error = kind === "error";
}
function endPreview(
  message = "미리보기는 최대 60초 동안 표시되며 저장되지 않습니다.",
  kind,
) {
  previewRequest?.abort();
  previewRequest = null;
  $("endPreview").hidden = true;
  $("sample").hidden = true;
  $("sample").removeAttribute("src");
  $("placeholder").hidden = false;
  for (const btn of $("found").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", "false");
    btn.lastChild.textContent = "미리보기";
  }
  previewMessage(message, kind);
}
async function deviceRequest(url, body, request) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: request.signal,
  });
  if (!response.ok) throw Error((await response.json()).error);
  return response;
}
async function previewDevice(device, button) {
  const active = button.getAttribute("aria-pressed") === "true";
  endPreview();
  if (active) return;
  const request = (previewRequest = new AbortController());
  button.setAttribute("aria-pressed", "true");
  button.lastChild.textContent = "중지";
  $("endPreview").hidden = false;
  previewMessage(device.name + " 연결 중…");
  try {
    const response = await deviceRequest("/preview", device, request);
    const reader = response.body
      .pipeThrough(new TextDecoderStream())
      .getReader();
    let pending = "";
    while (true) {
      const { value, done } = await reader.read();
      if (request !== previewRequest) return;
      if (done) break;
      const rows = (pending + value).split("\n");
      pending = rows.pop();
      for (const row of rows) {
        const data = JSON.parse(row);
        if (data.error) throw Error(data.error);
        $("sample").src = "data:image/jpeg;base64," + data.frame;
        $("sample").hidden = false;
        $("placeholder").hidden = true;
        previewMessage(device.name + " · 실시간 미리보기 · 저장 안 함", "on");
      }
    }
    endPreview("미리보기가 종료됐습니다. 기기를 선택하면 다시 시작합니다.");
  } catch (err) {
    if (request === previewRequest) endPreview(err.message, "error");
  }
}
function deviceBindings() {
  const box = $("bindings");
  box.replaceChildren();
  const used = new Set(),
    warnings = [];
  let blocked = false;
  for (const [mount, cam] of Object.entries(draft.cameras)) {
    const label = el("label"),
      meta = el("span"),
      name = el("strong"),
      detail = el("small"),
      select = el("select");
    const location = {
      bow: "선수",
      starboard: "우현",
      port: "좌현",
      stern: "선미",
    }[mount];
    name.textContent =
      typeof location === "string" ? location + " · " + mount : mount;
    detail.textContent =
      "방위 " + cam.yaw_deg + "° · 높이 " + fmt(-cam.position_frd_m[2]) + " m";
    meta.append(name, detail);
    select.setAttribute("aria-label", mount + " 카메라 기기");
    select.add(new Option("사용 안 함", ""));
    for (const d of inventory)
      select.add(new Option("[" + d.index + "] " + d.name, d.index));
    if (cam.device != null) {
      const matches = inventory.filter((d) => d.name === cam.device_name);
      const match =
        matches.length === 1
          ? matches[0]
          : inventory.find(
              (d) =>
                d.index === cam.device &&
                (!cam.device_name || cam.device_name === d.name),
            );
      if (!match) {
        select.add(
          new Option(
            "미연결 · " + (cam.device_name || "장치 " + cam.device),
            "missing",
            false,
            true,
          ),
        );
        select.selectedOptions[0].disabled = true;
        warnings.push(
          mount + " 기기를 다시 연결하거나 ‘사용 안 함’을 선택하세요.",
        );
        blocked = true;
      } else {
        select.value = String(match.index);
        if (used.has(match.index)) {
          warnings.push("한 기기는 한 위치에만 배정할 수 있습니다.");
          blocked = true;
        }
        used.add(match.index);
        cam.device = match.index;
        cam.device_name = match.name;
      }
    }
    select.onchange = () => {
      const selected = inventory.find((d) => String(d.index) === select.value);
      cam.device = selected?.index ?? null;
      cam.device_name = selected?.name ?? null;
      deviceBindings();
      box
        .querySelectorAll("select")
        [Object.keys(draft.cameras).indexOf(mount)].focus();
    };
    label.append(meta, select);
    box.append(label);
  }
  if (new Set(inventory.map((d) => d.name)).size < inventory.length)
    warnings.push(
      "이름이 같은 기기는 번호로 구분합니다. 연결 순서가 바뀌면 영상을 다시 확인하세요.",
    );
  if (info.mode === "live" && !used.size) {
    warnings.push("모두 해제하려면 먼저 입력 연결에서 수신을 중지하세요.");
    blocked = true;
  }
  if (["live", "sensor", "replay"].includes(info.mode))
    warnings.push("저장하면 현재 입력이 다시 시작됩니다.");
  $("bindingInfo").textContent = warnings.join(" ");
  $("submit").disabled = blocked || savingDevices || !!scanning;
}
async function rescanDevices() {
  endPreview();
  const request = (scanning = new AbortController());
  const found = $("found");
  $("error").textContent =
    $("deviceCount").textContent =
    $("bindingInfo").textContent =
      "";
  $("rescan").disabled = $("submit").disabled = true;
  $("bindings").replaceChildren();
  found.textContent = "연결된 카메라 검색 중…";
  if (info.mode === "live")
    previewMessage(
      "별도 미리보기는 입력 연결에서 실선 수신을 중지한 후 사용할 수 있습니다.",
    );
  try {
    const devices = await (await deviceRequest("/devices", {}, request)).json();
    if (request !== scanning) return;
    inventory = devices;
    found.replaceChildren();
    $("deviceCount").textContent = inventory.length + "대";
    if (!inventory.length) {
      found.textContent =
        "카메라가 없습니다. USB 연결, 웹캠 모드, macOS 카메라 권한을 확인한 뒤 다시 검색하세요.";
    }
    const roles = {
      builtin: "내장 카메라",
      iphone: "연속성 카메라",
      insta360: "Insta360",
    };
    for (const device of inventory) {
      const button = el("button"),
        badge = el("span"),
        meta = el("span"),
        name = el("strong"),
        role = el("small"),
        view = el("span");
      badge.textContent = String(device.index).padStart(2, "0");
      name.textContent = device.name;
      role.textContent = roles[device.role] || "영상 입력";
      view.textContent = "미리보기";
      meta.append(name, role);
      button.type = "button";
      button.disabled = info.mode === "live";
      button.setAttribute("aria-pressed", "false");
      button.append(badge, meta, view);
      button.onclick = () => previewDevice(device, button);
      found.append(button);
    }
    scanning = null;
    deviceBindings();
  } catch (err) {
    if (request !== scanning) return;
    scanning = null;
    found.textContent = "검색 실패 · " + err.message;
  } finally {
    if (!scanning) $("rescan").disabled = false;
  }
}
function openDevices() {
  editing = false;
  draft = structuredClone(info.profile);
  $("dialog").className = "deviceDialog";
  $("model").hidden = $("stop").hidden = true;
  $("fields").replaceChildren();
  $("devicePane").hidden = false;
  $("title").textContent = "카메라 설정";
  $("submit").textContent = "배정 저장";
  $("dialog").showModal();
  $("dialog").scrollTop = 0;
  rescanDevices();
}
$("devices").onclick = openDevices;
$("rescan").onclick = rescanDevices;
$("endPreview").onclick = () => endPreview();
$("dialog").addEventListener("close", () => {
  scanning?.abort();
  scanning = null;
  endPreview();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && previewRequest) endPreview();
});

let editing = false,
  connection;
function dialog(edit) {
  $("devicePane").hidden = true;
  $("dialog").className = edit ? "wideDialog" : "";
  $("submit").disabled = false;
  $("model").hidden = !edit;
  editing = edit;
  $("fields").replaceChildren();
  $("error").textContent = "";
  $("title").textContent = edit ? "선박 및 카메라 설정" : "입력 연결";
  $("submit").textContent = edit ? "저장 후 적용" : "연결 시작";
  $("stop").hidden = edit;
  if (edit) {
    draft = structuredClone(info.profile);
    profile();
  } else {
    connection = {
      mode: info.mode === "stop" ? "sensor" : info.mode,
      host: info.host,
      port: info.port,
    };
    const select = el("select");
    select.className = "wide";
    select.setAttribute("aria-label", "입력 종류");
    for (const k of ["sensor", "live", ...(info.replay ? ["replay"] : [])])
      select.add(new Option(modes[k], k, false, k === connection.mode));
    $("fields").append(select);
    const host = field("게이트웨이 IPv4 또는 seatalk.local", connection, "host", "text"),
      port = field("TCP 포트", connection, "port");
    const note = line("");
    select.onchange = () => {
      connection.mode = select.value;
      const use = ["sensor", "live"].includes(connection.mode);
      host.disabled = port.disabled = !use;
      host.parentNode.hidden = port.parentNode.hidden = !use;
      note.textContent = use
        ? "선박에서 측정한 설치값과 장치 번호를 먼저 확인하세요. 수신 로그는 이 컴퓨터에 저장됩니다."
        : "지정한 녹화 파일을 처음부터 재생합니다.";
    };
    select.onchange();
  }
  $("dialog").showModal();
  $("dialog").scrollTop = 0;
  if (edit) drawRig();
}
async function control(body) {
  const binding = devicesOpen();
  if (binding) {
    endPreview();
    savingDevices = true;
    $("devicePane").inert = true;
  }
  $("notice").hidden = true;
  $("submit").disabled = $("stop").disabled = $("close").disabled = true;
  try {
    let resp = await fetch("/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let result = await resp.json();
    if (!resp.ok) throw Error(result.error);
    revision++;
    config(result);
    paused = false;
    $("pause").textContent = "표시 일시정지";
    render({ status: "connecting", mode: result.mode });
    $("dialog").close();
    if (binding) {
      const count = Object.values(result.profile.cameras).filter(
        (c) => c.device != null,
      ).length;
      $("notice").textContent =
        "카메라 배정 저장 완료 · " +
        count +
        "대" +
        (count && result.mode !== "live"
          ? "　실선 영상을 보려면 입력 연결에서 ‘실선 · 카메라’를 선택하세요."
          : "");
      $("notice").hidden = false;
      clearTimeout(noticeTimeout);
      noticeTimeout = setTimeout(() => ($("notice").hidden = true), 6000);
    }
  } catch (e) {
    $("error").textContent = e.message;
  } finally {
    savingDevices = false;
    $("devicePane").inert = false;
    $("submit").disabled = $("stop").disabled = $("close").disabled = false;
  }
}
$("dialog").oncancel = (e) => {
  if ($("close").disabled) e.preventDefault();
};
$("form").onsubmit = (e) => {
  e.preventDefault();
  control(
    editing || devicesOpen()
      ? {
          profile: draft,
          mode: info.mode,
          host: info.host,
          port: info.port,
          check_devices: devicesOpen(),
        }
      : connection,
  );
};
$("stop").onclick = () => control({ mode: "stop" });
$("close").onclick = () => $("dialog").close();
$("settings").onclick = () => dialog(true);
$("connect").onclick = () => dialog(false);
fetch("/info")
  .then((r) => r.json())
  .then((data) => {
    config(data);
    function openLinkedTrial() {
      if (
        (data.trial && location.hash === "#route-test") ||
        (data.realtime && location.hash === "#realtime")
      )
        $("openTrial").click();
    }
    window.addEventListener("hashchange", openLinkedTrial);
    openLinkedTrial();
    poll();
  })
  .catch(() => render({ status: "offline" }));

// The same forward/right/down ZYX transform used in route.projection.View.
function rotate([x, y, z], a, b, c) {
  const sin = (v) => Math.sin(rad * v),
    cos = (v) => Math.cos(rad * v);
  [y, z] = [y * cos(c) - z * sin(c), y * sin(c) + z * cos(c)];
  [x, z] = [x * cos(b) + z * sin(b), z * cos(b) - x * sin(b)];
  return [x * cos(a) - y * sin(a), x * sin(a) + y * cos(a), z];
}
let az = 51,
  elevation = 29,
  rigScale,
  drag,
  handles = {},
  angleControls = [];
function chooseMount() {
  const old = $("mount").value;
  $("mount").replaceChildren(
    ...Object.keys(draft.cameras).map(
      (k) => new Option(k, k, false, k === old),
    ),
  );
  mountControls();
}
function mountControls() {
  const cam = draft.cameras[$("mount").value];
  $("sliders").replaceChildren();
  angleControls = [];
  for (let [name, key, max] of [
    ["방위", "yaw_deg", 360],
    ["피치", "pitch_deg", 90],
    ["롤", "roll_deg", 180],
  ]) {
    const label = el("label"),
      bar = el("input"),
      value = el("span");
    bar.type = "range";
    bar.min = -max;
    bar.max = max;
    bar.step = 0.1;
    bar.oninput = () => {
      cam[key] = bar.valueAsNumber;
      controls.get(cam)[key].value = cam[key];
      drawRig();
    };
    label.append(name, bar, value);
    $("sliders").append(label);
    angleControls.push(() => {
      bar.value = cam[key];
      value.textContent = fmt(cam[key]) + "°";
    });
  }
  drawRig();
}
function drawRig() {
  if (!$("dialog").open || !editing) return;
  const name = $("mount").value,
    cam = draft.cameras[name],
    v = draft.vessel;
  if (!cam) return;
  const [c, w, h] = surface("scene"),
    a = az * rad,
    e = elevation * rad;
  const L = v.length_m / 2,
    B = v.beam_m / 2,
    D = v.draft_m;
  const pose = $("heel").checked ? state.pose : null;
  const heel = (q) => rotate(q, 0, pose?.pitch ?? 0, pose?.roll ?? 0);
  const sample = pose ? state.cameras?.[name] : null;
  const wave =
    pose && v.heave_mode !== "off"
      ? ((sample?.heave ?? state.heave)?.up_m ?? 0)
      : 0;
  const correction = cam.flex_mode !== "off" ? sample?.flex : null;
  const correctedPoint = (id, lens) => {
    const shift =
      pose && lens.pivot_frd_m && lens.flex_mode !== "off"
        ? state.cameras?.[id]?.flex?.shift_frd_m
        : null;
    return lens.position_frd_m.map((v, i) => v + (shift?.[i] ?? 0));
  };
  const point = correctedPoint(name, cam);
  const translate = (q) => {
    const [x, y, z] = heel(q);
    return [x, y, z - wave];
  };
  const span = Math.max(
    2,
    L,
    B,
    D,
    ...Object.values(draft.cameras).flatMap((lens) =>
      lens.position_frd_m.map(Math.abs),
    ),
  );
  const s = (rigScale = (Math.min(w, h) * 0.34) / span);
  if (!Number.isFinite(s) || !s || w < 1 || h < 1) return;
  const project = ([x, y, z]) => [
    w * 0.47 + s * (Math.sin(a) * x + Math.cos(a) * y),
    h * 0.57 +
      s *
        ((-Math.cos(a) * x + Math.sin(a) * y) * Math.sin(e) + Math.cos(e) * z),
  ];
  const screen = (q) => project(translate(q));
  const label = (xy, text, col) => {
    c.fillStyle = col;
    c.font = "bold 12px Menlo,monospace";
    c.fillText(text, ...xy);
  };
  const line = (points, col, size = 1) =>
    path(c, points.map(screen), col, size);
  const g = Math.max(1, Math.round(span / 5));
  for (let i = -12; i <= 12; i++) {
    for (let axis of [0, 1]) {
      const pts = [-12, 12].map((j) =>
        project(axis ? [i * g, j * g, 0] : [j * g, i * g, 0]),
      );
      path(c, pts, i ? "#214151" : "#3b687b");
    }
  }
  label([12, 20], "GRID " + g + " m", "#93b8cb");
  const ring = [
    [1, 0],
    [0.64, 0.72],
    [0.07, 1],
    [-0.65, 0.94],
    [-1, 0.68],
    [-1, -0.68],
    [-0.65, -0.94],
    [0.07, -1],
    [0.64, -0.72],
  ];
  const rim = ring.map(([x, y]) => [x * L, y * B, -Math.min(0.65, B * 0.35)]);
  const keel = ring.map(([x, y]) => [x * L * 0.77, y * B * 0.34, D * 0.45]);
  for (let i = 0; i < ring.length; i++) {
    const j = (i + 1) % ring.length;
    const side = [rim[i], rim[j], keel[j], keel[i], rim[i]];
    path(c, side.map(screen), "#39718b", 1, true);
    line(side, "#75b1c7");
  }
  const fin = [
    [-0.28 * L, 0, 0],
    [0.08 * L, 0, 0],
    [0, 0, D],
    [-0.23 * L, 0, D],
  ];
  path(c, fin.map(screen), "#508198", 1, true);
  path(c, rim.map(screen), "#b1d2dd", 1, true);
  line([...rim, rim[0]], "#e0f7ff", 2);
  line(
    [
      [-L, 0, rim[0][2]],
      [L, 0, rim[0][2]],
    ],
    "#264754",
    1.5,
  );
  label(screen([L * 1.05, 0, 0]), "선수 +X", "#d4ebef");
  label(screen([0, B * 1.23, 0]), "우현 +Y", "#d4ebef");
  const mount = translate(point);
  const ray = (q) =>
    rotate(
      heel(
        rotate(
          rotate(q, ...(correction?.delta_ypr_deg ?? [0, 0, 0])),
          cam.yaw_deg,
          cam.pitch_deg,
          cam.roll_deg,
        ),
      ),
      sample?.reference?.bearing_deg ?? 0,
      0,
      0,
    );
  const dir = ray([1, 0, 0]),
    end = (r, k) => project(r.map((x, i) => x * k + mount[i]));
  const tan = Math.tan(((cam.hfov_deg ?? 90) * rad) / 2);
  const corners =
    info.rays?.[name] && cam.intrinsics
      ? info.rays[name]
      : [
          [1, -tan, (-tan * 9) / 16],
          [1, tan, (-tan * 9) / 16],
          [1, tan, (tan * 9) / 16],
          [1, -tan, (tan * 9) / 16],
        ];
  const size =
    (span * 0.71) /
    Math.max(1, ...corners.map((pt) => Math.hypot(...pt) / 1.5));
  const cone = corners.map((q) => end(ray(q), size));
  for (let i = 0; i < cone.length; i++) {
    path(
      c,
      [project(mount), cone[i], cone[(i + 1) % cone.length]],
      "#42edd82c",
      1,
      true,
    );
    path(c, [project(mount), cone[i]], "#5cddcd85");
  }
  path(c, [...cone, cone[0]], mint, 1.4);
  path(c, [project(mount), end(dir, size * 1.22)], "#fff3ac", 2);
  path(c, [cone[0], cone[1]], "#ffcb76", 3);
  handles = {};
  for (let [key, xyz, col] of [
    ["GPS", v.gnss_frd_m, amber],
    ...Object.entries(draft.cameras).map(([n, l]) => [
      n,
      correctedPoint(n, l),
      n === name ? mint : blue,
    ]),
  ]) {
    let p = screen(xyz);
    c.setLineDash([4, 4]);
    line([xyz, draft.cameras[key]?.pivot_frd_m ?? [xyz[0], xyz[1], 0]], col);
    c.setLineDash([]);
    circle(c, ...p, key === name ? 9 : 6, col, true);
    circle(c, ...p, 3, "#092135", true);
    label([p[0] + 11, p[1] - 8], key, col);
    handles[key] = p;
  }
  const below = dir[2] > 1e-6 && mount[2] < 0;
  const distance = (-mount[2] * Math.hypot(...dir.slice(0, 2))) / dir[2];
  $("degrees").textContent = pose
    ? "ROLL " + fmt(pose.roll) + "°  PITCH " + fmt(pose.pitch) + "°"
    : $("heel").checked
      ? "자세 미수신 · 수평 가정"
      : "수평 상태";
  $("measure").textContent =
    "높이 " +
    fmt(-mount[2], 2) +
    " m · 광축의 수면 교점 " +
    (below ? fmt(distance) + " m" : "없음") +
    " · " +
    (cam.intrinsics ? "렌즈 보정" : "16:9 근사");
  angleControls.forEach((update) => update());
}
$("scene").onpointerdown = (e) => {
  const coords = Object.entries(handles).find(
    ([, p]) => Math.hypot(e.offsetX - p[0], e.offsetY - p[1]) < 16,
  );
  const key = coords?.[0];
  if (key && key !== "GPS") {
    $("mount").value = key;
    mountControls();
  }
  const vector =
    key === "GPS"
      ? draft.vessel.gnss_frd_m
      : draft.cameras[key]?.position_frd_m;
  drag = {
    az,
    elevation,
    x: e.clientX,
    y: e.clientY,
    vector,
    initial: vector?.slice(),
    scale: rigScale,
  };
  $("scene").setPointerCapture(e.pointerId);
};
$("scene").onpointermove = (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x,
    dy = e.clientY - drag.y;
  if (!drag.vector) {
    az = drag.az + dx * 0.45;
    elevation = Math.min(90, Math.max(0, drag.elevation - dy * 0.4));
  } else if (!$("heel").checked) {
    const [x, y, z] = drag.initial,
      s = drag.scale;
    const pos =
      az === 0 && elevation === 90
        ? [x - dy / s, y + dx / s, z]
        : az === 90 && elevation === 0
          ? [x + dx / s, y, Math.min(-0.01, z + dy / s)]
          : null;
    if (pos)
      pos.forEach((val, i) => {
        drag.vector[i] = Number(val.toFixed(2));
        controls.get(drag.vector)[i].value = drag.vector[i];
      });
  }
  drawRig();
};
$("scene").onlostpointercapture = () => {
  drag = null;
};
for (let [key, x, y] of [
  ["top", 0, 90],
  ["side", 90, 0],
  ["orbit", 51, 29],
])
  $(key).onclick = () => {
    az = x;
    elevation = y;
    drawRig();
  };
$("fields").addEventListener("input", drawRig);
$("mount").onchange = mountControls;
$("heel").onchange = drawRig;
new ResizeObserver(drawRig).observe($("scene"));
