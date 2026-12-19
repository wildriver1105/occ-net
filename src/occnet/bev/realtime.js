"use strict";
// Repaint only from an exposure's own decoded image, class map and projected path.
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
    "난간 가림",
    "부표 후보",
  ];
  const colors = [
    [57, 223, 202, 42],
    [255, 180, 82, 80],
    [0, 0, 0, 0],
    [181, 139, 255, 150],
    [125, 186, 255, 160],
    [255, 243, 90, 150],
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
  function repaint() {
    if (!active) return;
    const { photo, raw, r } = active;
    ctx.drawImage(photo, 0, 0);
    if (by("Mask").checked) {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(layer, 0, 0, view.width, view.height);
    }
    if (by("Path").checked) {
      ctx.save();
      ctx.scale(view.width / 2048, view.height / 1152);
      ctx.lineCap = ctx.lineJoin = "round";
      if (r.pixels.length) {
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
      if (r.aim) {
        ctx.beginPath();
        ctx.arc(...r.aim, 16, 0, 2 * Math.PI);
        ctx.strokeStyle = "#ff62bb";
        ctx.lineWidth = 6;
        ctx.stroke();
      }
      ctx.restore();
    }
    if (point) {
      const [x, y] = point;
      const j = (y * 640 + x) * 4,
        bits = raw[j],
        kind = bits & 7;
      const text =
        kind === 0
          ? "수면 탐색 허용"
          : bits & 8
            ? "직진 폭 안 · 제외"
            : "직진 폭 겹침 미표시 · 제외";
      by("Point").textContent =
        `#${r.frame} · 판정 격자 (${x}, ${y}) · ${labels[kind]} · ${text} · 수면 ${raw[j + 1]}/255 (기준 220) · 선박 ${raw[j + 2]}/255 (기준 48)`;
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
      `${fixed(report.elapsed_s)}초 · 후보 ${report.routes}장 (우회 ${report.detours}장) · 서버 중앙값 / P95 ${t.server_ms.p50} / ${t.server_ms.p95} ms · ${times.length ? "표시 추정 " + pct(0.5) + " / " + pct(0.95) + " ms (" + times.length + "장)" : "표시 측정 없음"} · 준비 ${fixed(meta.warmup_ms / 1000)}초 별도`;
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
    by("Time").textContent = `${fixed(r.t_s)} s · #${r.frame}`;
    by("Seek").value = index;
    by("Pose").textContent = `${r.position.map((v) => fixed(v, 6)).join(", ")}
선수 ${fixed(r.heading_deg)}°
피치 ${fixed(r.pitch_deg)}° · 롤 ${fixed(r.roll_deg)}°`;
    const route =
      r.status === "arrived"
        ? "도착 반경 안"
        : !r.pixels.length
          ? "표시 보류"
          : r.detour
            ? "우회 후보"
            : "직진 후보";
    const reasons = r.conflicts.flatMap((n, k) => (n ? [labels[k]] : []));
    by("Route").textContent = `${route} · 남은 ${fixed(r.distance_m)} m
${r.reach_m ? "표시 끝 " + fixed(r.reach_m) + " m · 편차 " + fixed(r.offset_m, 2) + " m" : "표시 구간 없음"}
직진 폭 겹침 · ${reasons.join(", ") || "미검출"}`;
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
  by("Path").onchange = by("Mask").onchange = repaint;
  by("Freeze").onclick = () => {
    freeze(!frozen);
    if (!frozen) show(frames.length - 1);
  };
  by("Leaf").onclick = () => {
    const idx = frames.findIndex((r) => r.frame >= 146);
    if (idx < 0) return;
    freeze(true);
    // Exact cell on the orange fleck, only for this exposure. Never reuse
    // a pixel selection on a different frame if the server skipped it.
    point = frames[idx].frame === 146 ? [114, 237] : null;
    show(idx);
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
    report = meta = null;
    display = [];
    freeze(false);
    by("Leaf").disabled = by("Seek").disabled = by("Freeze").disabled = true;
    by("Seek").max = by("Seek").value = 0;
    for (const key of ["Time", "Pose", "Route", "Stats", "Report"])
      by(key).textContent = "";
    by("Status").textContent = "모델 준비 중…";
    by("Mode").textContent = "CANOE · 기록 입력 ×1";
    by("Point").textContent = hint;
    by("Run").textContent = "계산 중지";
    try {
      const response = await fetch("/realtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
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
            by("Status").textContent = "실시간 계산 중";
            by("Mode").textContent =
              "CANOE · 기록 입력 ×1 · " + msg.device.toUpperCase();
            by("Report").textContent =
              "입력 예정 시각부터 서버의 영상 준비 및 브라우저 표시까지 측정 중 · 시험용, 조타 금지";
          } else if (msg.type === "frame") {
            frames.push(msg);
            if (msg.frame >= 146) by("Leaf").disabled = false;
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
