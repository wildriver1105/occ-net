'use strict';
// Runs trimmer's sail flow solver (lib/cfd/sailFlow) on measured flying shapes.
//
//   node --require <trimmer>/node_modules/sucrase/register trimmer_flow.cjs <trimmer> < input.json
//
// Input (built by occnet.sail.flow): wind and a list of runs, each a set of
// sails, each sail a stack of horizontal sections from foot to head, in
// trimmer's measured-shape frame (x aft, y to leeward, metres; heights above
// the deck). Output: forces and per-section flow for every run, as JSON.
//
// The sail lattice and the wind follow trimmer's own full-scale validation
// (tests/reference/fujin.cjs), which these shapes have the same form as.

const path = require('node:path');

const trimmer = process.argv[2];
if (!trimmer) {
  process.stderr.write('usage: trimmer_flow.cjs <trimmer repo> < input.json\n');
  process.exit(2);
}
const { createSailFlowSimulation } = require(path.join(path.resolve(trimmer), 'lib/cfd/sailFlow'));

const KNOT = 0.514444;
const RAD = Math.PI / 180;
// Height of the simulator's mirror plane (deck) above its own origin.
const DECK = 0.45;

function buildSail({ key, heights, sections }) {
  const N = sections.length;
  const M = sections[0].length;
  const positions = new Float32Array(N * M * 3);
  const stations = [];
  const states = [];
  for (let i = 0; i < N; i += 1) {
    const points = sections[i];
    for (let j = 0; j < M; j += 1) {
      const o = (i * M + j) * 3;
      // simulator frame: x forward, y up, z to windward
      positions[o] = -points[j][0];
      positions[o + 1] = heights[i] + DECK;
      positions[o + 2] = -points[j][1];
    }
    const [lx, ly] = points[0];
    const [tx, ty] = points[M - 1];
    const chord = Math.hypot(tx - lx, ty - ly);
    const below = i > 0 ? heights[i] - heights[i - 1] : 0;
    const above = i < N - 1 ? heights[i + 1] - heights[i] : 0;
    const spanWidth = 0.5 * (below + above);
    stations.push({ h: i / (N - 1), chord, camberDir: [(ty - ly) / chord, 0, -(tx - lx) / chord] });
    states.push({ fill: 1, luff: 0, collapse: 0, alphaDeg: 0, aeDeg: 0, attachment: 1, area: chord * spanWidth, spanWidth });
  }
  return { key, N, M, flat: positions, positions, camberAmt: new Float32Array(N * M), indices: new Uint32Array(0), stations, states };
}

/**
 * Apparent wind in the plane normal to the mast; true wind scaled to 10 m with
 * the solver's power law. A masthead unit already reads in that plane (frame
 * 'mast'); a wind given horizontally (frame 'horizontal') loses its
 * athwartships part by cos(heel), as in trimmer's full-scale validation.
 */
function windInput(w, leeward) {
  // The sail lattice already uses +z to windward. Reflect the signed
  // starboard-positive wind and boat vectors into that same frame.
  const mirror = leeward === 'starboard' ? -1 : 1;
  const awa = mirror * w.awa_deg * RAD;
  const leeway = mirror * (w.leeway_deg ?? 0) * RAD;
  const heel = w.heel_deg * RAD;
  const ax = -w.aws * Math.cos(awa);
  const az = -w.aws * Math.sin(awa) * (w.frame === 'mast' ? 1 : Math.cos(heel));
  const boatX = w.boat_speed_kt * KNOT * Math.cos(leeway);
  const boatZ = w.boat_speed_kt * KNOT * Math.sin(leeway) * Math.cos(heel);
  const shear = Math.pow(Math.max(w.reference_height_m + DECK, 0.5) / 10, 0.12);
  const TW = [(ax + boatX) / shear, 0, (az + boatZ) / shear];
  const AW = [TW[0] - boatX, 0, TW[2] - boatZ];
  return { AW, TW, AWS: Math.hypot(AW[0], AW[2]), AWA: Math.atan2(-AW[2], -AW[0]) };
}

// CE: centre of effort, simulator frame (y up); its height above the deck is y - DECK.
const pick = (t) => ({ lift: t.lift, drag: t.drag, drive: t.drive, heel: t.heel,
  ce_height_m: Array.isArray(t.CE) ? t.CE[1] - DECK : null });

function solve(run, wind, options) {
  const input = { wind, sails: run.sails.map(buildSail) };
  const flow = createSailFlowSimulation(input, { sliceCount: options.slice_count, gridX: options.grid_x, cloth: options.cloth });
  let steps = 0;
  while (steps < options.max_steps && (!flow.settled || flow.time < options.min_time)) {
    flow.step(1);
    steps += 1;
  }
  const snap = flow.snapshot({ includeFlow: false });
  // Same signed, span-integrated loads as snapshot(). CE is weighted by
  // aerodynamic load magnitude, which need not follow the transverse force.
  const sideLoads = [];
  for (const slice of flow.slices ?? []) {
    slice.sections.forEach((section, i) => {
      const mean = slice.averages?.[i];
      if (mean) sideLoads.push({ height_m: section.y - DECK, side_n: -mean.fz * section.loadSpan });
    });
  }
  return {
    name: run.name,
    steps,
    settled: Boolean(flow.settled),
    total: pick(snap.total),
    side_loads: sideLoads,
    sails: snap.sails.map((s) => ({
      key: s.key,
      area: s.area,
      total: { ...pick(s.forces.total), ce_height_m: Array.isArray(s.forces.CE) ? s.forces.CE[1] - DECK : null },
      sections: s.forces.sections.map((c) => ({
        height_m: c.y - DECK,
        chord: c.chord,
        aoa_deg: c.aoaDeg,
        induced_deg: c.inducedDeg,
        cl: c.cl,
        separated: c.separated,
        active: c.active,
        flag: c.flag,
        attached: c.attachedShare,
        lesp: c.lesp,
        luff: c.luff,
        depth: c.shape?.depth,
        draft: c.shape?.draft,
      })),
    })),
  };
}

let raw = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => { raw += chunk; });
process.stdin.on('end', () => {
  const payload = JSON.parse(raw);
  const options = { slice_count: 8, grid_x: 72, cloth: false, max_steps: 1500, min_time: 2.5, ...payload.options };
  const wind = windInput(payload.wind, payload.leeward);
  const runs = payload.runs.map((run) => solve(run, wind, options));
  process.stdout.write(JSON.stringify({ wind: { AWS: wind.AWS, AWA_deg: wind.AWA / RAD }, runs }));
});
