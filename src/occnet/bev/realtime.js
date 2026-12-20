"use strict";
// Repaint only from an exposure's own decoded image, class map and projected path.
const debrisView = (() => {
  const names = {
    vegetation: "수초·해초",
    leaves: "잎",
    wood: "나무",
    line_net: "로프·그물",
    film: "비닐",
    litter: "소형 쓰레기",
    reflection: "반사·파도",
    unknown: "미확인",
  };
  const levels = {
    watch: "관찰",
    caution: "주의",
    high: "높음",
    unknown: "미정",
  };
  const largest = (groups = []) =>
    [...groups].sort(
      (a, b) =>
        Number(a.held) - Number(b.held) ||
        b.power.margin_m - a.power.margin_m ||
        b.area_m2 - a.area_m2,
    )[0];
  function describe(z) {
    const detail = (mode) =>
      levels[mode.risk] +
      (mode.margin_m ? " +" + mode.margin_m.toFixed(2) + " m" : "");
    return (
      (z.held ? "일시 가림 · " : "") +
      (names[z.material] ?? "미확인") +
      " 후보 · " +
      z.ids.length +
      "개 · " +
      (z.area_m2 < 0.01 ? "0.01 미만" : z.area_m2.toFixed(2)) +
      " m² · 밀도 " +
      Math.round(z.density * 100) +
      "% · 감김 위험  기주 " +
      detail(z.power) +
      " / 범주 " +
      detail(z.sail)
    );
  }
  return { names, largest, describe };
})();
const realtime = (() => {
  const by = (id) => document.getElementById("rt" + id);
  const view = by("View"),
    ctx = view.getContext("2d");
  const layer = document.createElement("canvas");
  layer.width = 640;
  layer.height = 360;
  const mask = layer.getContext("2d", { willReadFrequently: true });
  const labels = [
    "수면 후보",
    "수면 불확실·육지",
    "하늘",
    "선박 후보",
    "선체·자막 가림",
    "부표 추정",
    "부유물",
    "미확인",
  ];
  const colors = [
    [57, 223, 202, 42],
    [255, 180, 82, 80],
    [0, 0, 0, 0],
    [181, 139, 255, 150],
    [125, 186, 255, 54],
    [255, 243, 90, 150],
    [168, 238, 104, 78],
    [241, 246, 255, 94],
  ];
  const conflict = [255, 56, 72, 224];
  const hint =
    "영상을 누르면 해당 프레임의 분류와 점수가 표시됩니다. 화면을 멈춰도 입력과 계산은 계속됩니다.";
  let request,
    frames = [],
    active,
    version = 0,
    frozen = false,
    point,
    meta,
    report,
    display = [];
  const fixed = (v, n = 1) => v.toFixed(n);
  const now = () => performance.timeOrigin + performance.now();
  function image(type, data) {
    const img = new Image();
    img.src = "data:image/" + type + ";base64," + data;
    return img.decode().then(() => img);
  }
  function line(points, color, width, fill) {
    ctx.beginPath();
    for (const [x, y] of points) ctx.lineTo(x, y);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    if (fill) {
      ctx.fillStyle = color;
      ctx.fill();
    } else ctx.stroke();
  }
  const visibility = {
    ok: "관측 중",
    dark: "저조도",
    glare: "과노출",
    blur: "흐림",
    little_water: "수면 부족",
    low_contrast: "낮은 대비",
  };
  const kindName = { buoy: "부표 신호", floating: "부유물", unknown: "미확인" };
  const decisions = {
    pending: "검토 중",
    watch: "관찰",
    obstacle: "장애물 추정",
    uncertain: "판단 보류",
    lost: "일시 가림",
  };
  const riskName = {
    high: "위험 높음",
    caution: "주의",
    watch: "낮음",
    unknown: "위험 미정",
  };
  const rank = { high: 4, unknown: 3, caution: 2, watch: 1 };
  const holds = {
    no_sail: "범주 공간 미확보",
    polar_angle: "폴라 풍각 밖",
    polar_wind: "폴라 풍속 밖",
    no_vmg: "전진 불가",
    near_goal: "목적지 근접",
    limited_view: "시야 범위 부족",
    visibility: "시야 불량",
    no_clearance: "통과 폭 미확보",
    no_maneuver: "선회 가능 구간 미확보",
    slow: "대수속력 부족",
    turn_limit: "선회율 한계 초과",
    no_water: "수면 미확인",
  };
  const swatch = (o) =>
    o.kind === "floating"
      ? "#a8ee68"
      : o.kind === "buoy" && o.status === "obstacle"
        ? "#fff35a"
        : "#f1f6ff";
  const visibleObjects = (r) =>
    r.objects
      .filter((o) => o.hits >= 2 || o.blocked)
      .sort(
        (a, b) =>
          Number(b.in_corridor && b.blocked) -
            Number(a.in_corridor && a.blocked) ||
          rank[b.risk] - rank[a.risk] ||
          Number(b.status === "obstacle") - Number(a.status === "obstacle") ||
          Number(b.blocked) - Number(a.blocked) ||
          b.hits - a.hits,
      );
  function selectedObject(r) {
    if (!point) return;
    return visibleObjects(r).find((o) => {
      const [x, y, w, h] = o.box;
      return (
        point[0] >= x - 3 &&
        point[0] <= x + w + 3 &&
        point[1] >= y - 3 &&
        point[1] <= y + h + 3
      );
    });
  }
  function describe(o) {
    const range =
      o.distance_m == null ? "거리 미정" : fixed(o.distance_m, 2) + " m";
    const width =
      o.width_m == null ? "폭 미정" : "폭 " + fixed(o.width_m, 2) + " m";
    const type =
      o.material && o.material !== "unknown"
        ? debrisView.names[o.material] + " 후보"
        : kindName[o.kind];
    return `#${o.id} ${type} · ${riskName[o.risk]} · ${decisions[o.status]} · ${range} · ${width}`;
  }
  function drawZones(r) {
    const groups = r.clusters ?? [];
    const selected = selectedObject(r);
    const z = debrisView.largest(
      selected ? groups.filter((g) => g.ids.includes(selected.id)) : groups,
    );
    by("ZoneInfo").textContent =
      by("Tracks").checked && z ? debrisView.describe(z) : "";
    if (!by("Tracks").checked) return;
    ctx.save();
    ctx.scale(view.width / 640, view.height / 360);
    for (const g of groups) {
      for (const [mode, id, color, dash] of [
        ["power", "Path", "#ff9e55", []],
        ["sail", "Sail", "#59f1df", [4, 3]],
      ]) {
        const poly = g[mode].polygon;
        if (!enabled(id) || !poly.length) continue;
        ctx.setLineDash(dash);
        ctx.globalAlpha = g.held ? 0.55 : 1;
        line([...poly, poly[0]], color, 1.25);
        if (g === z) line(poly, color + "25", 1, true);
      }
    }
    ctx.restore();
  }
  function drawTracks(r) {
    const objects = visibleObjects(r),
      selected = selectedObject(r);
    const list = by("Objects");
    list.replaceChildren();
    if (!by("Tracks").checked) return;
    ctx.save();
    ctx.font = "bold 15px system-ui";
    for (const o of objects) {
      const [x, y, w, h] = o.box.map((n) => n * 1.7);
      const colour = swatch(o);
      ctx.setLineDash(o.status === "obstacle" ? [] : [5, 4]);
      ctx.beginPath();
      ctx.ellipse(
        x + w / 2,
        y + h / 2,
        Math.max(10, w * 0.55),
        Math.max(8, h * 0.68),
        0,
        0,
        Math.PI * 2,
      );
      ctx.lineWidth = 4;
      ctx.strokeStyle = "#07151eb0";
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = colour;
      ctx.stroke();
      const label = "#" + o.id,
        tx = Math.min(1020, Math.max(3, x)),
        ty = Math.max(19, y - 9);
      ctx.fillStyle = "#06131ee6";
      ctx.fillRect(tx, ty - 17, ctx.measureText(label).width + 10, 21);
      ctx.fillStyle = o.risk === "high" ? "#ff977e" : colour;
      ctx.fillText(label, tx + 5, ty);
    }
    ctx.restore();
    const focus = selected
      ? [selected, ...objects.filter((o) => o !== selected)]
      : objects;
    for (const o of focus.slice(0, 3)) {
      const button = document.createElement("button");
      button.style.setProperty("--swatch", swatch(o));
      button.setAttribute("aria-pressed", o === selected);
      button.textContent = describe(o);
      button.onclick = () => {
        freeze(true);
        point = o.contact;
        repaint();
      };
      list.append(button);
    }
    if (objects.length > 3)
      list.append("외 " + (objects.length - 3) + "건 · 영상 선택");
  }
  const enabled = (id) => by(id).getAttribute("aria-pressed") === "true";
  function occupancy(o) {
    const canvas = by("Field"), el = by("Occupancy");
    canvas.hidden = o?.status !== "ok";
    if (canvas.hidden) {
      el.textContent = o?.status === "unknown"
        ? "유효한 깊이 부족 · 영상만 사용"
        : "동기화된 좌우 영상 없음 · 영상만 사용";
      return;
    }
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, 560, 320);
    g.save();
    g.translate(280, 292);
    const palette = ["", "#ffbb50", "#ff606e", "#e0eaf0", "#e0eaf0"];
    for (const [f, r, z, type] of o.cells) {
      g.fillStyle = palette[type] || (z >= 5 ? "#5edcd6" : z < 0 ? "#1f617e" : "#278fa6");
      g.fillRect(r / 5 - 3, -f / 5 - 3, 6, 6);
    }
    g.font = "18px sans-serif";
    g.fillStyle = "#d2e7f3";
    g.strokeStyle = "#cae7ff66";
    for (const m of [5, 10, 14]) {
      g.beginPath();
      g.arc(0, 0, m * 20, -Math.PI, 0);
      g.stroke();
      g.fillText(m + " m", -269, 19 - m * 20);
    }
    for (const [key, path, tone] of [
      ["Path", o.power, "#ff67b6"], ["Sail", o.sail, "#65ffe5"],
    ]) {
      if (!enabled(key) || !path?.length) continue;
      g.setLineDash(key === "Sail" ? [11, 7] : []);
      g.beginPath();
      for (const [f, r] of path) g.lineTo(r / 5, -f / 5);
      g.strokeStyle = "#06131b";
      g.lineWidth = 7;
      g.stroke();
      g.strokeStyle = tone;
      g.lineWidth = 4;
      g.stroke();
    }
    g.fillText("▲", -9, 6);
    g.restore();
    const describe = (label, obj) => obj
      ? label + " " + fixed(obj.distance_m) + " m · 높이 " + fixed(obj.height_m, 2) + " m"
      : label + " 미검출";
    el.textContent = [
      "선수 위 · 수면 " + o.water_cells + "칸 · " + fixed(o.ms) + " ms",
      describe("물체", o.nearest_solid) + "  /  " + describe("파봉", o.nearest_crest),
      o.relative ? "주변 수면 기준" : "설정 수면 기준 · 관측 부족",
    ].join("\n");
  }
  function routeText(r) {
    occupancy(r.occupancy);
    const route =
      r.status === "arrived"
        ? "도착 반경 안"
        : !r.pixels.length
          ? (holds[r.method] ?? "표시 보류")
          : r.detour
            ? (r.side === "port" ? "좌현" : "우현") + " 우회"
            : r.maneuver?.course_bias_deg === 0 && r.offset_m > 0.1
              ? "목적지 직행 · 선수 정렬"
              : "직진 후보";
    const reasons = r.conflicts.flatMap((n, k) => (n ? [labels[k]] : []));
    by("Route").textContent = enabled("Path")
      ? `기주 · ${route} · 남은 ${fixed(r.distance_m)} m`
      : "";
    if (enabled("Path") && r.maneuver) {
      const turn = r.maneuver;
      by("Route").textContent += `
전방 ${fixed(r.reach_m)} m · 편차 ${fixed(r.offset_m, 2)} m
${turn.min_radius_m == null ? "직진" : "최소 반경 " + fixed(turn.min_radius_m, 1) + " m"} · ${fixed(turn.end_s)}초 예측`;
    }
    const s = r.sail,
      t = s?.sailing;
    let text = "";
    if (enabled("Sail")) {
      if (t) {
        const action =
          t.action === "hold"
            ? "현 택 유지"
            : fixed(t.switch_s) +
              "초 후 " +
              (t.action === "tack" ? "태킹" : "자이빙");
        text = `범주 · ${action}
전방 ${fixed(s.reach_m)} m · 목적지 VMG ${fixed(t.vmg_kn, 2)} kn
끝 풍각 ${fixed(t.twa_deg)}° · 폴라 ${fixed(t.target_kn, 2)} kn`;
      } else
        text =
          "범주 · " +
          (holds[s?.method] ??
            (r.status === "arrived" ? "도착 반경 안" : "표시 보류"));
    }
    by("SailRoute").textContent = text;
    by("Scenario").textContent = r.motion
      ? `시험용 폴라 · 최소 반경 ${r.motion.limits.radius_m} m · 진풍 ${r.motion.wind_from_deg}°에서 ${r.motion.wind_kn} kn · 조류 ${r.motion.current_to_deg}°로 ${r.motion.current_kn} kn · 직진 폭 겹침 ${reasons.join(", ") || "미검출"}`
      : "";
  }
  function bowGuide(guide, sail) {
    if (!guide) return;
    const tone = sail ? "#47ffe2" : "#ff65b7";
    ctx.save();
    line(
      guide.edges[0].concat(guide.edges[1].slice().reverse()),
      tone + "21",
      1,
      true,
    );
    ctx.globalAlpha = 0.86;
    for (const side of guide.edges) line(side, tone, 3);
    ctx.setLineDash([11, 9]);
    for (const side of guide.outer)
      line(side, sail ? "#adfff0" : "#ffc4e6", 2);
    ctx.setLineDash(sail ? [17, 17] : [8, 9]);
    line(guide.pixels, sail ? "#032526" : "#310e28", 10);
    line(guide.pixels, tone, 6);
    ctx.restore();
  }
  function repaint() {
    if (!active) return;
    const { photo, raw, r } = active;
    ctx.drawImage(photo, 0, 0);
    if (by("Mask").checked) {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(layer, 0, 0, view.width, view.height);
    }
    routeText(r);
    drawZones(r);
    {
      ctx.save();
      ctx.scale(view.width / 2048, view.height / 1152);
      ctx.lineCap = ctx.lineJoin = "round";
      if (enabled("Path") && r.pixels.length) bowGuide(r.guide, false);
      if (enabled("Sail") && r.sail?.pixels.length) bowGuide(r.sail.guide, true);
      if (enabled("Path") && r.pixels.length) {
        line(
          r.edges[0].concat(r.edges[1].slice().reverse()),
          "#ff45ae50",
          1,
          true,
        );
        for (const side of r.outer) line(side, "#ffc4e6", 2);
        for (const side of r.edges) line(side, "#ff78c3", 2.5);
        line(r.pixels, "#310e28", 13);
        line(r.pixels, "#ff45ae", 8);
      }
      const sail = r.sail;
      if (enabled("Sail") && sail?.pixels.length) {
        const both = enabled("Path") && r.pixels.length;
        line(
          sail.edges[0].concat(sail.edges[1].slice().reverse()),
          "#38efce35",
          1,
          true,
        );
        for (const edge of sail.outer) line(edge, "#adfff0", 2);
        for (const edge of sail.edges) line(edge, "#40ecd0", 2.5);
        ctx.setLineDash([26, 18]);
        line(sail.pixels, "#032526", both ? 11 : 14);
        line(sail.pixels, "#47ffe2", 8);
        ctx.setLineDash([]);
        const idx = sail.sailing.switch_index;
        if (idx != null) {
          const [x, y] = sail.pixels[idx];
          ctx.beginPath();
          ctx.arc(x, y, 13, 0, 2 * Math.PI);
          ctx.fillStyle = "#052c30";
          ctx.fill();
          ctx.strokeStyle = "#47ffe2";
          ctx.lineWidth = 5;
          ctx.stroke();
          const tx = Math.max(4, Math.min(1760, x - 120)),
            ty = Math.max(4, y - 126);
          ctx.fillStyle = "#061c29ee";
          ctx.fillRect(tx, ty, 240, 58);
          ctx.fillStyle = "#68ffe5";
          ctx.textAlign = "center";
          ctx.font = "bold 30px system-ui";
          ctx.fillText(
            (sail.sailing.action === "tack" ? "태킹" : "자이빙") +
              " · " +
              fixed(sail.sailing.switch_s) +
              "초",
            tx + 120,
            ty + 39,
          );
        }
      }
      if (r.aim) {
        ctx.beginPath();
        ctx.arc(...r.aim, 16, 0, 2 * Math.PI);
        ctx.strokeStyle = "#ff62bb";
        ctx.lineWidth = 6;
        ctx.stroke();
      }
      ctx.restore();
    }
    drawTracks(r);
    if (point) {
      const [x, y] = point;
      const j = (y * 640 + x) * 4,
        bits = raw[j],
        kind = bits & 7;
      const text =
        kind === 0
          ? "수면 후보 · 감김 제외 영역 별도"
          : bits & 8
            ? "직진 폭 안 · 제외"
            : "직진 폭 겹침 미표시 · 제외";
      by("Point").textContent =
        `#${r.frame} · 판정 격자 (${x}, ${y}) · ${labels[kind]} · ${text} · 수면 ${raw[j + 1]}/255 (기준 220) · 선박 ${raw[j + 2]}/255 (기준 48)`;
      const obj = selectedObject(r);
      if (obj)
        by("Point").textContent =
          describe(obj) +
          " · " +
          obj.hits +
          "회 관측 · " +
          (obj.blocked ? "경로 제외" : "관찰 중") +
          (obj.sensitivity_m == null
            ? ""
            : " · 접점 2픽셀 변화 시 거리 차이 " +
              fixed(obj.sensitivity_m, 2) +
              " m");
      ctx.beginPath();
      ctx.arc((x + 0.5) * 1.7, (y + 0.5) * 1.7, 9, 0, 2 * Math.PI);
      ctx.strokeStyle = "#041520";
      ctx.lineWidth = 5;
      ctx.stroke();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.stroke();
    } else by("Point").textContent = hint;
  }
  function stats(r) {
    const m = report || frames.at(-1);
    if (frozen && active) r = active.r;
    const d = frozen
      ? display.find((v) => v.frame === r.frame)
      : display.at(-1);
    by("Stats").textContent =
      `입력 ${fixed(meta.input_hz)} Hz · 처리 ${fixed(m.fps, 2)} fps
${m.processed}장 처리 · ${m.skipped}장 건너뜀
AI ${fixed(r.ai_ms)} · 경로 ${fixed(r.route_ms)} ms
서버 ${fixed(r.server_ms)} ms
${frozen ? "표시 추정" : "최근 표시 추정"} ${d ? fixed(d.delay) + " ms" : frozen ? "미측정" : "측정 중"}`;
  }
  function finishReport() {
    if (!report) return;
    const t = report.timing;
    const times = display.map((v) => v.delay).sort((a, b) => a - b);
    const pct = (q) => fixed(times[Math.ceil(q * times.length) - 1]);
    by("Report").textContent =
      `${fixed(report.elapsed_s)}초 · 기주 ${report.routes}장 · 범주 ${report.sail_routes}장 · 동시 ${report.both}장 · 태킹 ${report.sailing_actions.tack}장 / 자이빙 ${report.sailing_actions.gybe}장 · 군집 ${report.surface.cluster_frames}장 · 서버 중앙값 / P95 ${t.server_ms.p50} / ${t.server_ms.p95} ms · ${times.length ? "표시 추정 " + pct(0.5) + " / " + pct(0.95) + " ms (" + times.length + "장)" : "표시 측정 없음"} · 준비 ${fixed(meta.warmup_ms / 1000)}초 별도`;
  }
  async function show(index, measure = false) {
    const token = ++version,
      r = frames[index];
    const [photo, overlay] = await Promise.all([
      image("jpeg", r.image),
      image("png", r.mask),
    ]);
    if (token !== version) return;
    mask.drawImage(overlay, 0, 0);
    const raw = mask.getImageData(0, 0, 640, 360).data;
    const tint = mask.createImageData(640, 360),
      pixels = tint.data;
    for (let j = 0; j < raw.length; j += 4) {
      const c = raw[j] & 8 ? conflict : colors[raw[j]];
      pixels[j] = c[0];
      pixels[j + 1] = c[1];
      pixels[j + 2] = c[2];
      pixels[j + 3] = c[3];
    }
    mask.putImageData(tint, 0, 0);
    active = { photo, raw, r };
    repaint();
    by("Counts").textContent =
      (r.visibility === "ok"
        ? ""
        : visibility[r.visibility] + " · 경로 보류 · ") +
      `부표 신호 ${r.raw_buoys} → 추정 ${r.confirmed_buoys} · 장애물 추정 ${r.objects.filter((o) => o.status === "obstacle").length}건`;
    by("Time").textContent = `${fixed(r.t_s)} s · #${r.frame}`;
    by("Seek").value = index;
    by("Pose").textContent = `${r.position.map((v) => fixed(v, 6)).join(", ")}
선수 ${fixed(r.heading_deg)}°
피치 ${fixed(r.pitch_deg)}° · 롤 ${fixed(r.roll_deg)}°`;
    const m = r.motion;
    if (m) {
      by("Pose").textContent += `
대지 ${fixed(m.sog_kn, 2)} kn · 선회 ${fixed(m.yaw_dps, 1)}°/s`;
    }
    stats(r);
    // A second animation callback bounds a paint opportunity on this local host.
    if (measure && !document.hidden) {
      const session = frames;
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (
            session !== frames ||
            document.hidden ||
            active?.r !== r ||
            frozen
          )
            return;
          display.push({ frame: r.frame, delay: now() - r.due_ms });
          stats(r);
          if (report) finishReport();
        }),
      );
    }
  }
  function freeze(value) {
    if (value) version++;
    frozen = value;
    by("Freeze").textContent = value ? "최신 화면" : "화면 정지";
    if (!value) point = null;
    if (active) stats(active.r);
  }
  by("Tracks").onchange = by("Mask").onchange = repaint;
  for (const [id, other] of [
    ["Path", "Sail"],
    ["Sail", "Path"],
  ])
    by(id).onclick = () => {
      if (enabled(id) && !enabled(other))
        by(other).setAttribute("aria-pressed", "true");
      by(id).setAttribute("aria-pressed", String(!enabled(id)));
      repaint();
    };
  by("Freeze").onclick = () => {
    freeze(!frozen);
    if (!frozen) show(frames.length - 1);
  };
  by("Zone").onclick = () => {
    const index = frames.reduce(
      (best, f, i) => {
        const z = debrisView.largest(f.clusters);
        if (!z || z.held || !z.power.margin_m) return best;
        const score =
          (f.pixels.length && f.sail?.pixels.length ? 4 : 0) +
          (z.ids.length > 1 ? 2 : 0) +
          Math.min(1, z.area_m2);
        return score > best.score ? { score, i } : best;
      },
      { score: -1 },
    ).i;
    if (index == null) return;
    by("Tracks").checked = true;
    freeze(true);
    point = null;
    show(index);
  };
  const bookmarks = { Leaf: 146, Tree: 245, Raft: 395, Bypass: 470 };
  for (const [id, idx] of Object.entries(bookmarks))
    by(id).onclick = () => {
      const target = frames.findIndex((r) => r.frame >= idx);
      if (target < 0) return;
      freeze(true);
      point = id === "Leaf" && frames[target].frame === 146 ? [114, 237] : null;
      show(target);
    };
  by("Seek").oninput = () => {
    freeze(true);
    point = null;
    show(Number(by("Seek").value));
  };
  view.onclick = (event) => {
    if (!active) return;
    freeze(true);
    const rect = view.getBoundingClientRect();
    point = [
      Math.min(
        639,
        Math.floor((640 * (event.clientX - rect.left)) / rect.width),
      ),
      Math.min(
        359,
        Math.floor((360 * (event.clientY - rect.top)) / rect.height),
      ),
    ];
    repaint();
  };
  function stop() {
    request?.abort();
    request = null;
    version++;
    frames = [];
    active = null;
    by("Run").textContent = "다시 실행";
  }
  async function start() {
    stop();
    const current = (request = new AbortController());
    ctx.clearRect(0, 0, view.width, view.height);
    by("Field").hidden = true;
    by("Occupancy").textContent = "좌우 영상 대기";
    report = meta = null;
    display = [];
    freeze(false);
    for (const key of Object.keys(bookmarks)) by(key).disabled = true;
    by("Zone").disabled = true;
    by("ZoneInfo").textContent =
      by("Counts").textContent =
      by("Objects").textContent =
        "";
    by("Seek").disabled = by("Freeze").disabled = true;
    by("Seek").max = by("Seek").value = 0;
    for (const key of [
      "Time",
      "Pose",
      "Route",
      "SailRoute",
      "Stats",
      "Report",
      "Scenario",
    ])
      by(key).textContent = "";
    by("Status").textContent = "모델 준비 중…";
    by("Mode").textContent = "CANOE · 기록 입력 ×1";
    by("Point").textContent = hint;
    by("Run").textContent = "계산 중지";
    try {
      const response = await fetch("/realtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          alternate: by("Sequence").value === "1",
          wind_from_deg: Number(by("Wind").value),
        }),
        signal: current.signal,
      });
      if (!response.ok) throw new Error("시험을 시작할 수 없습니다.");
      const reader = response.body
        .pipeThrough(new TextDecoderStream())
        .getReader();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += value;
        const lines = buf.split("\n");
        buf = lines.pop();
        for (const text of lines) {
          if (request !== current) return;
          const msg = JSON.parse(text);
          if (msg.error) throw new Error(msg.error);
          if (msg.type === "ready") {
            meta = msg;
            const morning = msg.sequence.endsWith("11-31");
            for (const id of Object.keys(bookmarks)) by(id).hidden = morning;
            by("Status").textContent = "실시간 계산 중";
            by("Mode").textContent =
              "CANOE · " +
              (morning ? "오전" : "오후") +
              " ×1 · " +
              msg.device.toUpperCase() +
              (msg.material_model ? " · SigLIP" : " · 형태만");
            by("Report").textContent =
              "입력 예정 시각부터 서버의 영상 준비 및 브라우저 표시까지 측정 중 · 시험용, 조타 금지";
          } else if (msg.type === "frame") {
            frames.push(msg);
            if (msg.clusters?.some((z) => !z.held && z.power.margin_m))
              by("Zone").disabled = false;
            for (const [id, idx] of Object.entries(bookmarks))
              if (msg.frame >= idx) by(id).disabled = false;
            by("Seek").max = frames.length - 1;
            by("Seek").disabled = by("Freeze").disabled = false;
            if (!frozen) await show(frames.length - 1, true);
            else stats(msg);
          } else if (msg.type === "summary") {
            report = msg;
            by("Status").textContent = "계산 완료 · 기록 탐색";
            stats(frames.at(-1));
            finishReport();
          }
        }
      }
      if (!report) throw new Error("입력 연결이 종료되었습니다.");
    } catch (err) {
      if (current === request) by("Status").textContent = err.message;
    } finally {
      if (request === current) {
        current.abort();
        request = null;
        by("Run").textContent = "다시 실행";
      }
    }
  }
  by("Run").onclick = () => {
    if (!request) return start();
    request.abort();
    request = null;
    by("Status").textContent = "계산 중지됨";
    by("Run").textContent = "다시 실행";
  };
  return { start, stop };
})();
