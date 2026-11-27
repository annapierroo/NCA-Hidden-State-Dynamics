/* In-browser re-implementation of the 16-channel Growing NCA update rule (Mordvintsev et al., 2020)
 * and of the intervention protocols of Experiments 1-3. Runs on the trained checkpoints.
 * Works both in the browser (window.NCA) and in Node (module.exports) for testing.        */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.NCA = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const W = 72, H = 72, HW = W * H, C = 16, HID = 128, NIN = 48, HIDDEN0 = 4;
  const ALPHA = 0.1; // alpha threshold of the thesis
  const FIRE = 0.5; // stochastic update probability
  const DEV_STEPS = 80; // development steps before the experiment starts (calibrated window 64-96)

  /* ---------------------------------------------------------------- random numbers */
  class Rng {
    constructor(seed) { this.s = seed >>> 0; this.spare = null; }
    next() {
      this.s = (this.s + 0x6d2b79f5) >>> 0;
      let t = this.s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    normal() {
      if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
      let u = 0; while (u === 0) u = this.next();
      const v = this.next(), r = Math.sqrt(-2 * Math.log(u));
      this.spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    }
    clone() { const r = new Rng(0); r.s = this.s; r.spare = this.spare; return r; }
  }

  /* ---------------------------------------------------------------- model */
  function parseWeights(buffer) {
    const f = new Float32Array(buffer);
    const w2 = f.subarray(6272, 8320), w2T = new Float32Array(HID * C);
    for (let c = 0; c < C; c++) for (let j = 0; j < HID; j++) w2T[j * C + c] = w2[c * HID + j];
    return { w1: f.subarray(0, 6144), b1: f.subarray(6144, 6272), w2T, b2: f.subarray(8320, 8336) };
  }

  const scratch = {
    live: new Uint8Array(HW), nextState: new Float32Array(C * HW), rand: new Float32Array(HW),
    f: new Float32Array(NIN), hid: new Float32Array(HID), act: new Int32Array(HID), delta: new Float32Array(C),
  };

  /* One NCA update, in place on `state` (Float32Array, channel-major [C][H][W]).
   * Order of operations follows GrowingNCA.forward: pre-life mask, perception, MLP, stochastic
   * masked residual update, post-life mask. Returns false if the state became non-finite. */
  function step(model, state, rng) {
    const { live, nextState, rand, f, hid, act, delta } = scratch;
    const { w1, b1, w2T, b2 } = model;
    const a = 3 * HW;
    // pre-life mask: 3x3 max-pool of alpha > 0.1
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let on = 0;
        for (let dy = -1; dy <= 1 && !on; dy++) {
          const yy = y + dy; if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx >= 0 && xx < W && state[a + yy * W + xx] > ALPHA) { on = 1; break; }
          }
        }
        live[y * W + x] = on;
      }
    }
    for (let i = 0; i < HW; i++) rand[i] = rng.next();
    nextState.set(state);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (!live[idx] || rand[idx] > FIRE) continue;
        // perception: state, Sobel-x, Sobel-y (zero padding)
        const inner = y > 0 && y < H - 1 && x > 0 && x < W - 1;
        for (let c = 0; c < C; c++) {
          const o = c * HW;
          f[c] = state[o + idx];
          let nw, nn, ne, ww, ee, sw, ss, se;
          if (inner) {
            const p = o + idx;
            nw = state[p - W - 1]; nn = state[p - W]; ne = state[p - W + 1];
            ww = state[p - 1]; ee = state[p + 1];
            sw = state[p + W - 1]; ss = state[p + W]; se = state[p + W + 1];
          } else {
            const g = (yy, xx) => (yy >= 0 && yy < H && xx >= 0 && xx < W ? state[o + yy * W + xx] : 0);
            nw = g(y - 1, x - 1); nn = g(y - 1, x); ne = g(y - 1, x + 1);
            ww = g(y, x - 1); ee = g(y, x + 1);
            sw = g(y + 1, x - 1); ss = g(y + 1, x); se = g(y + 1, x + 1);
          }
          f[C + c] = (-nw + ne - 2 * ww + 2 * ee - sw + se) * 0.125;
          f[2 * C + c] = (-nw - 2 * nn - ne + sw + 2 * ss + se) * 0.125;
        }
        // MLP: 48 -> 128 (ReLU) -> 16
        let na = 0;
        for (let j = 0; j < HID; j++) {
          let s = b1[j]; const base = j * NIN;
          for (let i = 0; i < NIN; i++) s += w1[base + i] * f[i];
          if (s > 0) { hid[j] = s; act[na++] = j; }
        }
        for (let c = 0; c < C; c++) delta[c] = b2[c];
        for (let k = 0; k < na; k++) {
          const j = act[k], h = hid[j], base = j * C;
          for (let c = 0; c < C; c++) delta[c] += w2T[base + c] * h;
        }
        for (let c = 0; c < C; c++) nextState[c * HW + idx] += delta[c];
      }
    }
    // post-life mask and combination with the pre-life mask
    let finite = true;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        let keep = live[idx];
        if (keep) {
          keep = 0;
          for (let dy = -1; dy <= 1 && !keep; dy++) {
            const yy = y + dy; if (yy < 0 || yy >= H) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx >= 0 && xx < W && nextState[a + yy * W + xx] > ALPHA) { keep = 1; break; }
            }
          }
        }
        if (keep) {
          for (let c = 0; c < C; c++) {
            const v = nextState[c * HW + idx];
            if (v !== v || v === Infinity || v === -Infinity) finite = false;
            state[c * HW + idx] = v;
          }
        } else {
          for (let c = 0; c < C; c++) state[c * HW + idx] = 0;
        }
      }
    }
    return finite;
  }

  function seedState() {
    const s = new Float32Array(C * HW), c0 = (H >> 1) * W + (W >> 1);
    for (let c = 3; c < C; c++) s[c * HW + c0] = 1;
    return s;
  }

  /* ---------------------------------------------------------------- helpers */
  const maskFromBits = (rows) => {
    const m = new Uint8Array(HW);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) m[y * W + x] = rows[y].charCodeAt(x) === 49 ? 1 : 0;
    return m;
  };
  const maskFromPixels = (pixels) => { const m = new Uint8Array(HW); for (const [y, x] of pixels) m[y * W + x] = 1; return m; };
  const lerpHidden = (state, ref, beta) => {
    for (let c = HIDDEN0 * HW; c < C * HW; c++) state[c] += beta * (ref[c] - state[c]);
  };
  const copyHidden = (state, ref) => { state.set(ref.subarray(HIDDEN0 * HW), HIDDEN0 * HW); };

  function develop(model, seed, steps = DEV_STEPS, keepAt = []) {
    const rng = new Rng(seed * 7919 + 17), state = seedState(), kept = {};
    for (let t = 0; t <= steps; t++) {
      if (keepAt.includes(t)) kept[t] = Float32Array.from(state);
      if (t < steps) step(model, state, rng);
    }
    return { mature: state, kept };
  }

  /* Morphological measurements against a target mask (alpha > 0.1). */
  function measure(state, targetMask) {
    let inter = 0, uni = 0, alive = 0, tgt = 0, ectopic = 0;
    for (let i = 0; i < HW; i++) {
      const on = state[3 * HW + i] > ALPHA, t = targetMask[i] === 1;
      if (on) alive++;
      if (t) tgt++;
      if (on && t) inter++;
      if (on || t) uni++;
      if (on && !t) ectopic++;
    }
    tgt = Math.max(tgt, 1);
    return { iou: inter / Math.max(uni, 1), area: alive / tgt, retention: inter / tgt, ectopic: ectopic / tgt };
  }

  /* ---------------------------------------------------------------- runs */
  /* A Run advances one branch: NCA update, then `post(state, t)` (the intervention), with its own
   * random stream. Runs created with the same seed see identical update masks (paired design). */
  class Run {
    constructor({ model, state, rng, post, targetMask, ref }) {
      this.model = model; this.state = state; this.rng = rng; this.post = post || null;
      this.targetMask = targetMask; this.ref = ref || null; this.t = 0; this.failed = false;
    }
    advance() {
      if (this.failed) return false;
      const ok = step(this.model, this.state, this.rng);
      this.t++;
      if (!ok) { this.failed = true; return false; }
      if (this.post) this.post(this.state, this.t);
      return true;
    }
    metrics() { return this.failed ? null : measure(this.state, this.targetMask); }
  }

  /* ---- Experiment 1: freezing and restoration of the hidden channels of a Growing NCA */
  const EXP1_CONDITIONS = [
    { id: "baseline", label: "Control", family: "baseline" },
    { id: "hidden_freeze", label: "Freeze, full grid", family: "freeze" },
    { id: "hidden_freeze_morphology", label: "Freeze, target region only", family: "mfreeze" },
    { id: "hidden_freeze_first_6", label: "Freeze first 6 hidden channels", family: "pfreeze" },
    { id: "restore_beta_0p1", label: "Continuous restoration (β = 0.1)", family: "restore", beta: 0.1 },
    { id: "periodic_reset_150", label: "Periodic reset (every 150 steps)", family: "reset", period: 150 },
    { id: "restore_development_step_16_beta_0p1", label: "Restoration to H⁽¹⁶⁾ (β = 0.1)", family: "restore", beta: 0.1, devRef: true },
    { id: "restore_development_step_16_period_150", label: "Reset to H⁽¹⁶⁾ (every 150 steps)", family: "reset", period: 150, devRef: true },
  ];

  function prepareExp1(model, seed) {
    const { mature, kept } = develop(model, seed, DEV_STEPS, [16]);
    return { mature, dev16: kept[16], seed };
  }

  function exp1Run(model, prep, cond, targetMask) {
    const ref = cond.devRef ? prep.dev16 : prep.mature;
    let post = null;
    if (cond.family === "freeze") post = (s) => copyHidden(s, ref);
    else if (cond.family === "mfreeze") post = (s) => {
      for (let c = HIDDEN0; c < C; c++) for (let i = 0; i < HW; i++) if (targetMask[i]) s[c * HW + i] = ref[c * HW + i];
    };
    else if (cond.family === "pfreeze") post = (s) => { s.set(ref.subarray(HIDDEN0 * HW, 10 * HW), HIDDEN0 * HW); };
    else if (cond.family === "restore") post = (s) => lerpHidden(s, ref, cond.beta);
    else if (cond.family === "reset") post = (s, t) => { if (t % cond.period === 0) copyHidden(s, ref); };
    return new Run({ model, state: Float32Array.from(prep.mature), rng: new Rng(prep.seed + 1000003),
      post, targetMask, ref });
  }

  /* ---- Experiment 2: pulse perturbations of Persistent and restored Growing NCAs */
  const EXP2_STEPS = { perturb: 500, refStart: 250, beta: 0.1 };

  function updateE2(model, state, rng, system, mature) {
    const ok = step(model, state, rng);
    if (ok && system === "growing_restore") lerpHidden(state, mature, EXP2_STEPS.beta);
    return ok;
  }

  function prepareExp2(model, system, seed, targetMask) {
    const { mature } = develop(model, seed);
    const rng = new Rng(seed + 50000 + 1000000), state = Float32Array.from(mature);
    const sumSq = new Float64Array(C - HIDDEN0); let count = 0, ok = true;
    for (let t = 0; t < EXP2_STEPS.perturb; t++) {
      if (t >= EXP2_STEPS.refStart) {
        count++;
        for (let c = HIDDEN0; c < C; c++) {
          let acc = 0; const o = c * HW;
          for (let i = 0; i < HW; i++) if (targetMask[i]) acc += state[o + i] * state[o + i];
          sumSq[c - HIDDEN0] += acc;
        }
      }
      if (!updateE2(model, state, rng, system, mature)) { ok = false; break; }
    }
    const n = Math.max(count * targetMask.reduce((a, b) => a + b, 0), 1);
    const scale = Array.from(sumSq, (v) => Math.sqrt(v / n));
    return { mature, anchor: state, rng, scale, system, ok, seed };
  }

  function exp2Run(model, prep, kind, targetMask, erasures) {
    const state = Float32Array.from(prep.anchor);
    if (kind.startsWith("noise_")) {
      const amp = kind === "noise_0p1" ? 0.1 : 0.25, dir = new Rng(prep.seed + 50000 + 3000000);
      for (let c = HIDDEN0; c < C; c++) {
        for (let i = 0; i < HW; i++) {
          const z = dir.normal(); // one draw per cell and channel, whether inside the target or not
          if (targetMask[i]) state[c * HW + i] += amp * prep.scale[c - HIDDEN0] * z;
        }
      }
    } else if (kind.startsWith("erase_")) {
      const m = erasures[kind.slice(6)];
      for (let c = 0; c < C; c++) for (let i = 0; i < HW; i++) if (m[i]) state[c * HW + i] = 0;
    }
    const run = new Run({ model, state, rng: prep.rng.clone(), targetMask, ref: prep.mature,
      post: null });
    run.advance = function () {
      if (this.failed) return false;
      const ok = updateE2(this.model, this.state, this.rng, prep.system, prep.mature);
      this.t++;
      if (!ok) this.failed = true;
      return ok;
    };
    return run;
  }

  /* ---- Experiment 3: transplantation and insertion of hidden-state segments */
  const FREEZE_STEPS = 300, LOCAL_BETA = 0.1;

  function prepareExp3(model, seed) {
    const { mature } = develop(model, seed);
    return { mature, seed };
  }

  /* variant: "free" | "local" (Persistent) | "donor" (Growing + restoration) */
  function exp3Run(model, prep, plan, variant, system, targetMask) {
    const mature = prep.mature, state = Float32Array.from(mature);
    let dest = null, values = null, comp = targetMask, ref = mature;
    if (plan) {
      const wound = maskFromPixels(plan.wound);
      for (let c = 0; c < C; c++) for (let i = 0; i < HW; i++) if (wound[i]) state[c * HW + i] = 0;
      const n = plan.source.length;
      dest = new Int32Array(n); values = new Float32Array(n * (C - HIDDEN0));
      for (let k = 0; k < n; k++) {
        const s = plan.source[k][0] * W + plan.source[k][1], d = plan.destination[k][0] * W + plan.destination[k][1];
        dest[k] = d;
        for (let c = HIDDEN0; c < C; c++) values[k * (C - HIDDEN0) + (c - HIDDEN0)] = mature[c * HW + s];
      }
      for (let k = 0; k < n; k++) for (let c = HIDDEN0; c < C; c++) state[c * HW + dest[k]] = values[k * (C - HIDDEN0) + (c - HIDDEN0)];
      comp = Uint8Array.from(targetMask);
      for (let i = 0; i < HW; i++) if (wound[i]) comp[i] = 0;
      for (let k = 0; k < n; k++) comp[dest[k]] = 1;
      ref = Float32Array.from(mature);
      for (let k = 0; k < n; k++) for (let c = HIDDEN0; c < C; c++) ref[c * HW + dest[k]] = values[k * (C - HIDDEN0) + (c - HIDDEN0)];
    }
    const run = new Run({ model, state, rng: new Rng(prep.seed + 50000 + 1000000), targetMask, ref });
    run.compMask = comp; run.graft = dest;
    run.advance = function () {
      if (this.failed) return false;
      const s = this.state;
      let ok = step(this.model, s, this.rng);
      this.t++;
      if (!ok) { this.failed = true; return false; }
      const t = this.t;
      if (system === "growing_restore") lerpHidden(s, variant === "donor" && t > FREEZE_STEPS ? ref : mature, EXP2_STEPS.beta);
      else if (dest && t > FREEZE_STEPS && variant === "local") {
        for (let k = 0; k < dest.length; k++) for (let c = HIDDEN0; c < C; c++) {
          const o = c * HW + dest[k], v = values[k * (C - HIDDEN0) + (c - HIDDEN0)];
          s[o] += LOCAL_BETA * (v - s[o]);
        }
      }
      if (dest && t <= FREEZE_STEPS) {
        for (let k = 0; k < dest.length; k++) for (let c = HIDDEN0; c < C; c++) s[c * HW + dest[k]] = values[k * (C - HIDDEN0) + (c - HIDDEN0)];
      }
      return true;
    };
    run.metrics = function () {
      if (this.failed) return null;
      const m = measure(this.state, this.compMask), o = measure(this.state, this.targetMask);
      return { iou: m.iou, area: m.area, retention: m.retention, ectopic: m.ectopic, originalIou: o.iou };
    };
    return run;
  }

  /* ---------------------------------------------------------------- panel core (worker or main thread) */
  const KEY_STRIDE = 250;
  const MAGMA = [[252, 253, 191], [254, 159, 109], [222, 73, 104], [140, 41, 129], [44, 17, 95], [0, 0, 4]];
  function ramp(v) { // v in [0,1]
    v = v < 0 ? 0 : v > 1 ? 1 : v; const x = v * (MAGMA.length - 1), i = Math.min(Math.floor(x), MAGMA.length - 2), f = x - i;
    const a = MAGMA[i], b = MAGMA[i + 1];
    return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
  }
  function diverging(v) { // v in [-1,1]: blue - white - red
    v = v < -1 ? -1 : v > 1 ? 1 : v;
    return v >= 0 ? [255, 255 - 190 * v, 255 - 215 * v] : [255 + 210 * v, 255 + 130 * v, 255 + 20 * v];
  }

  class PanelCore {
    constructor(spec, weights) { this.spec = spec; this.model = parseWeights(weights); this.horizon = spec.horizon; }
    init() {
      const s = this.spec, target = maskFromBits(s.targetBits); this.target = target;
      if (s.exp === 1) {
        const cond = EXP1_CONDITIONS.find((c) => c.id === s.cond);
        this.prep = prepareExp1(this.model, s.seed);
        this.makeRun = () => exp1Run(this.model, this.prep, cond, target);
      } else if (s.exp === 2) {
        const er = {}; for (const k in (s.erasure || {})) er[k] = maskFromPixels(s.erasure[k]);
        this.prep = prepareExp2(this.model, s.system, s.seed, target);
        this.makeRun = () => exp2Run(this.model, this.prep, s.kind, target, er);
      } else {
        this.prep = prepareExp3(this.model, s.seed);
        this.makeRun = () => exp3Run(this.model, this.prep, s.plan, s.variant, s.system, target);
      }
      this.reset();
      return { mask: this.run.compMask || target, prepOk: this.prep.ok !== false };
    }
    reset() {
      this.run = this.makeRun(); this.keys = new Map(); this.maxT = 0; this.sent = 0; this.failedAt = null;
      const n = this.horizon + 1;
      this.hist = { iou: new Float32Array(n).fill(NaN), area: new Float32Array(n).fill(NaN), retention: new Float32Array(n).fill(NaN), ectopic: new Float32Array(n).fill(NaN) };
      this.record(); this.store();
      const ref = this.run.ref, m = this.target; this.devScale = 1; this.chScale = new Float32Array(12).fill(1);
      if (ref) {
        let sum = 0, n2 = 0;
        for (let i = 0; i < HW; i++) if (m[i]) { let q = 0; for (let c = HIDDEN0; c < C; c++) q += ref[c * HW + i] ** 2; sum += Math.sqrt(q); n2++; }
        this.devScale = Math.max(sum / Math.max(n2, 1), 1e-6);
        for (let c = 0; c < 12; c++) { const v = []; for (let i = 0; i < HW; i++) if (m[i]) v.push(Math.abs(ref[(HIDDEN0 + c) * HW + i])); v.sort((a, b) => a - b); this.chScale[c] = Math.max(v[Math.floor(v.length * 0.98)] || 1, 1e-6); }
      }
    }
    record() {
      const m = this.run.metrics(), t = this.run.t; if (!m) return;
      this.hist.iou[t] = m.iou; this.hist.area[t] = m.area; this.hist.retention[t] = m.retention; this.hist.ectopic[t] = m.ectopic;
    }
    store() {
      const t = this.run.t;
      if (t % KEY_STRIDE === 0 && !this.keys.has(t)) this.keys.set(t, { state: Float32Array.from(this.run.state), s: this.run.rng.s, spare: this.run.rng.spare });
    }
    /* Advance (or rewind and replay) towards `target`, for at most `budget` ms. */
    gotoChunk(target, budget) {
      const run = this.run; target = Math.max(0, Math.min(target, this.horizon));
      const t0 = performance.now();
      if (target < run.t) {
        let k = Math.floor(target / KEY_STRIDE) * KEY_STRIDE; while (k > 0 && !this.keys.has(k)) k -= KEY_STRIDE;
        const kf = this.keys.get(k); run.state.set(kf.state); run.rng.s = kf.s; run.rng.spare = kf.spare; run.t = k; run.failed = false;
      }
      while (run.t < target && !run.failed) {
        const ok = run.advance();
        if (run.t > this.maxT) { if (ok) this.record(); this.maxT = run.t; this.store(); }
        if (!ok) { this.failedAt = run.t; break; }
        if ((run.t & 7) === 0 && performance.now() - t0 > budget) break;
      }
      return { t: run.t, done: run.t >= target || run.failed };
    }
    /* RGBA frame (72x72) for a display mode: "rgba", "dev" or "hN" (hidden channel N, 0-11). */
    render(mode) {
      const s = this.run.state, out = new Uint8ClampedArray(HW * 4), ref = this.run.ref;
      for (let i = 0; i < HW; i++) {
        let r, g, b;
        if (mode === "rgba" || !ref) {
          const a = Math.min(Math.max(s[3 * HW + i], 0), 1);
          r = (s[i] + 1 - a) * 255; g = (s[HW + i] + 1 - a) * 255; b = (s[2 * HW + i] + 1 - a) * 255;
        } else if (mode === "dev") {
          let q = 0; for (let c = HIDDEN0; c < C; c++) { const d = s[c * HW + i] - ref[c * HW + i]; q += d * d; }
          [r, g, b] = ramp(Math.sqrt(q) / this.devScale);
        } else {
          const c = +mode.slice(1); [r, g, b] = diverging(s[(HIDDEN0 + c) * HW + i] / this.chScale[c]);
        }
        out[4 * i] = r; out[4 * i + 1] = g; out[4 * i + 2] = b; out[4 * i + 3] = 255;
      }
      return out;
    }
    histSince() {
      const from = this.sent, to = this.maxT + 1, slice = (a) => a.slice(from, to);
      this.sent = to;
      return { from, iou: slice(this.hist.iou), area: slice(this.hist.area), retention: slice(this.hist.retention), ectopic: slice(this.hist.ectopic) };
    }
    snapshot(mode) {
      return { t: this.run.t, frame: this.render(mode), metrics: this.run.metrics(), failedAt: this.failedAt, hist: this.histSince() };
    }
  }

  return {
    PanelCore, W, H, HW, C, HIDDEN0, ALPHA, DEV_STEPS, FREEZE_STEPS, Rng, parseWeights, step, seedState, develop,
    measure, maskFromBits, maskFromPixels, Run, EXP1_CONDITIONS, prepareExp1, exp1Run, prepareExp2, exp2Run,
    prepareExp3, exp3Run,
  };
});
