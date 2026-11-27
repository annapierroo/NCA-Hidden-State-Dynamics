"use strict";
/* Interactive NCA player: several branches of an experiment advance in lockstep, each in its own
 * Web Worker (with a main-thread fallback). Frames are generated live from the trained checkpoints. */
(function () {
  const PX = 72;
  const SPEEDS = [["0.25×", 5], ["1×", 20], ["4×", 80], ["16×", 320], ["64×", 1280], ["Max", 0]];
  const VIEWS = [["rgba", "Visible channels (RGBA)"], ["dev", "Hidden-state deviation from the reference"]]
    .concat(Array.from({ length: 12 }, (_, i) => ["h" + i, "Hidden channel " + (i + 1)]));
  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const el = (tag, cls, html) => { const n = document.createElement(tag); if (cls) n.className = cls; if (html != null) n.innerHTML = html; return n; };

  /* One worker (or local core) per panel. */
  function makeHandle(spec, weights, on) {
    let worker = null, core = null, timer = null, job = null, dead = false;
    const startLocal = () => {
      worker = null;
      core = new NCA.PanelCore(spec, weights.slice(0));
      setTimeout(() => { try { on.ready(core.init()); } catch (e) { on.error(String(e)); } }, 20);
    };
    const workLocal = () => {
      timer = null; if (!job || dead) return;
      const j = job;
      try {
        const r = core.gotoChunk(j.t, 20);
        if (r.done && job === j) { job = null; on.frame({ id: j.id, ...core.snapshot(j.mode) }); }
        else timer = setTimeout(workLocal, 0);
      } catch (e) { on.error(String(e)); }
    };
    let useWorker = typeof Worker !== "undefined" && !window.__NCA_NO_WORKER;
    if (useWorker) {
      try {
        worker = new Worker("sim-worker.js");
        worker.onmessage = (e) => {
          const m = e.data;
          if (m.type === "alive") alive = true;
          else if (m.type === "ready") on.ready(m.info);
          else if (m.type === "frame") on.frame(m);
          else if (m.type === "error") on.error(m.message);
        };
        let alive = false;
        const toLocal = () => { if (!dead && !core) { worker.terminate(); startLocal(); } };
        worker.onerror = toLocal;
        setTimeout(() => { if (!alive) toLocal(); }, 4000); // blocked or unavailable worker: run in the page instead
        worker.postMessage({ cmd: "init", spec, weights: weights.slice(0) });
      } catch (e) { useWorker = false; }
    }
    if (!useWorker) startLocal();
    return {
      goto(id, t, mode) {
        if (worker) worker.postMessage({ cmd: "goto", id, t, mode });
        else { job = { id, t, mode }; if (!timer) timer = setTimeout(workLocal, 0); }
      },
      reset() { if (worker) worker.postMessage({ cmd: "reset" }); else { job = null; core.reset(); } },
      destroy() { dead = true; if (worker) worker.terminate(); if (timer) clearTimeout(timer); },
    };
  }

  function create(root, cfg) {
    const H = cfg.horizon, logH = Math.log(H + 1);
    const tFromU = (u) => Math.round(Math.exp((u / 1000) * logH) - 1);
    const uFromT = (t) => Math.round((1000 * Math.log(t + 1)) / logH);
    root.innerHTML = "";
    root.classList.add("np");
    const panelsBox = el("div", "np-panels"); panelsBox.setAttribute("role", "group"); panelsBox.setAttribute("aria-label", "Simulated rollouts");
    const bar = el("div", "np-bar");
    const bRestart = el("button", "np-btn", "Restart"), bBack = el("button", "np-btn", "&minus;1 step"), bPlay = el("button", "np-btn np-play", "Play"), bFwd = el("button", "np-btn", "+1 step");
    [bRestart, bBack, bPlay, bFwd].forEach((b) => (b.type = "button"));
    const speedSel = el("select", "np-sel"); SPEEDS.forEach(([l], i) => speedSel.append(new Option(l, i)));
    speedSel.value = String(cfg.speedIndex != null ? cfg.speedIndex : 2);
    const speedLab = el("label", "np-lab", "Speed "); speedLab.append(speedSel);
    const timeOut = el("output", "np-time", "t = 0"); timeOut.setAttribute("aria-live", "off");
    bar.append(bRestart, bBack, bPlay, bFwd, speedLab, timeOut);
    const sliderBox = el("div", "np-slider");
    const slider = el("input"); slider.type = "range"; slider.min = 0; slider.max = 1000; slider.value = 0; slider.setAttribute("aria-label", "Time step (logarithmic scale)");
    const ticks = el("div", "np-ticks");
    [0, 10, 100, 1000, 10000].filter((t) => t < H).concat([H]).forEach((t) => { const s = el("span", null, fmt(t)); s.style.left = (uFromT(t) / 10) + "%"; ticks.append(s); });
    (cfg.markers || []).forEach((m) => { const s = el("span", "np-mark", m.label); s.style.left = (uFromT(m.t) / 10) + "%"; ticks.append(s); });
    sliderBox.append(slider, ticks);
    const snaps = el("div", "np-snaps", '<span class="np-lab">Jump to step</span>');
    (cfg.snaps || []).forEach((t) => { const b = el("button", "np-chip", fmt(t)); b.type = "button"; b.addEventListener("click", () => { setPlaying(false); seekTo(t); }); snaps.append(b); });
    const viewBar = el("div", "np-view");
    const viewSel = el("select", "np-sel"); VIEWS.forEach(([k, l]) => viewSel.append(new Option(l, k)));
    const viewLab = el("label", "np-lab", "Display "); viewLab.append(viewSel);
    const olLab = el("label", "np-lab"); const olBox = el("input"); olBox.type = "checkbox"; olBox.checked = true; olLab.append(olBox, " Target outline");
    const seedLab = el("label", "np-lab", "Random seed "); const seedIn = el("input", "np-seed"); seedIn.type = "number"; seedIn.min = 1; seedIn.max = 9999; seedIn.value = cfg.seed || 1; seedLab.append(seedIn);
    const bSeed = el("button", "np-btn", "New seed"); bSeed.type = "button";
    viewBar.append(viewLab, olLab, seedLab, bSeed);
    const note = el("p", "np-note");
    if (cfg.note) note.innerHTML = cfg.note;
    root.append(panelsBox, bar, sliderBox, snaps, viewBar, note);

    let panels = [], ready = false, playing = false, alive = true, inFlight = false, waiting = 0, pending = null, id = 0, curT = 0, reqT = 0,
      sentAt = 0, acc = 0, last = performance.now(), maxN = 6, mode = "rgba", dragging = false, seekT = null;

    /* ---- drawing ---- */
    function drawOutline(p) {
      const c = p.overlay, g = c.getContext("2d"), s = c.width / PX; g.clearRect(0, 0, c.width, c.height);
      const edges = (mask, color, width) => {
        g.strokeStyle = color; g.lineWidth = width; g.beginPath();
        const on = (y, x) => y >= 0 && y < PX && x >= 0 && x < PX && mask[y * PX + x] === 1;
        for (let y = 0; y < PX; y++) for (let x = 0; x < PX; x++) {
          if (mask[y * PX + x] !== 1) continue;
          if (!on(y - 1, x)) { g.moveTo(x * s, y * s); g.lineTo((x + 1) * s, y * s); }
          if (!on(y + 1, x)) { g.moveTo(x * s, (y + 1) * s); g.lineTo((x + 1) * s, (y + 1) * s); }
          if (!on(y, x - 1)) { g.moveTo(x * s, y * s); g.lineTo(x * s, (y + 1) * s); }
          if (!on(y, x + 1)) { g.moveTo((x + 1) * s, y * s); g.lineTo((x + 1) * s, (y + 1) * s); }
        }
        g.stroke();
      };
      if (p.mask) edges(p.mask, "rgba(25,35,45,.62)", 1.4);
      if (p.markMask) edges(p.markMask, p.markColor, 1.6);
    }
    function drawSpark(p) {
      const c = p.spark, g = c.getContext("2d"), w = c.width, h = c.height, padL = 34, padR = 16, padT = 8, padB = 22;
      g.clearRect(0, 0, w, h);
      const X = (t) => padL + (Math.log(1 + t) / logH) * (w - padL - padR), Y = (v) => h - padB - clamp(v, 0, 1) * (h - padT - padB);
      g.font = "20px -apple-system, Segoe UI, Roboto, sans-serif"; g.fillStyle = "#6b7480"; g.strokeStyle = "#ece8df"; g.lineWidth = 1;
      [0, 0.5, 1].forEach((v) => { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(w - padR, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(v.toFixed(1), padL - 6, Y(v) + 7); });
      g.textAlign = "center";
      [1, 10, 100, 1000, 10000].filter((t) => t < H).concat([H]).forEach((t) => { g.textAlign = t === H ? "right" : "center"; g.fillText(t >= 1000 ? t / 1000 + "k" : String(t), X(t) + (t === H ? 8 : 0), h - 4); });
      g.strokeStyle = p.color; g.lineWidth = 3; g.lineJoin = "round"; g.beginPath();
      let started = false, lastX = -1;
      const hist = p.hist.iou;
      for (let t = 0; t <= H; t++) {
        const v = hist[t]; if (v !== v) { if (t > p.maxT) break; continue; }
        const x = X(t); if (started && x - lastX < 0.8 && t !== p.maxT) continue;
        if (!started) { g.moveTo(x, Y(v)); started = true; } else g.lineTo(x, Y(v));
        lastX = x;
      }
      g.stroke();
      g.strokeStyle = "#1c2128"; g.lineWidth = 2; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(X(curT), padT - 2); g.lineTo(X(curT), h - padB); g.stroke(); g.setLineDash([]);
    }
    function paintPanel(p) {
      if (!p.frame) return;
      p.ctx.putImageData(new ImageData(p.frame, PX, PX), 0, 0);
      const m = p.metrics;
      p.metricsBox.innerHTML = m ? cfg.metrics.map(([k, l, d]) => `<span>${l} <b>${m[k].toFixed(d == null ? 2 : d)}</b></span>`).join("") : '<span class="np-bad">no valid state</span>';
      const bad = p.failedAt != null && curT >= p.failedAt;
      p.badge.hidden = !bad; if (bad) p.badge.textContent = "Numerical divergence at step " + fmt(p.failedAt);
      p.canvas.setAttribute("aria-label", `${p.title}, step ${fmt(curT)}` + (m ? `, ${cfg.metrics.map(([k, l, d]) => l + " " + m[k].toFixed(d == null ? 2 : d)).join(", ")}` : ""));
      drawSpark(p);
    }
    function updateReadout() {
      timeOut.textContent = `t = ${fmt(curT)}` + (seekT != null && seekT !== curT ? ` \u2192 ${fmt(seekT)}` : "") + ` / ${fmt(H)}`;
      bPlay.textContent = seekT != null ? "Stop" : playing ? "Pause" : "Play";
      if (!dragging) slider.value = uFromT(curT);
    }

    /* ---- lockstep scheduling ---- */
    function dispatch(t) {
      t = clamp(Math.round(t), 0, H);
      if (!ready) return;
      if (inFlight) { pending = t; return; }
      inFlight = true; waiting = panels.length; reqT = t; sentAt = performance.now(); id++;
      panels.forEach((p) => p.handle.goto(id, t, mode));
    }
    /* Large forward jumps are executed in visible rounds, so the user sees the system evolve. */
    function seekTo(t) {
      t = clamp(Math.round(t), 0, H);
      if (t <= curT || t - curT <= maxN) { seekT = null; dispatch(t); } else { seekT = t; }
      updateReadout();
    }
    function finish() {
      inFlight = false; curT = reqT;
      const ms = performance.now() - sentAt;
      maxN = clamp(Math.round((maxN * 80) / Math.max(ms, 4)), 1, 4000);
      panels.forEach(paintPanel); updateReadout();
      if (pending != null) { const t = pending; pending = null; dispatch(t); }
      else if (playing && curT >= H) setPlaying(false);
    }
    function onFrame(p, m) {
      if (m.id !== id) return;
      p.frame = m.frame; p.metrics = m.metrics; p.failedAt = m.failedAt; p.maxT = Math.max(p.maxT, m.hist.from + m.hist.iou.length - 1);
      ["iou", "area", "retention", "ectopic"].forEach((k) => p.hist[k].set(m.hist[k], m.hist.from));
      if (--waiting === 0) finish();
    }
    function setPlaying(v) {
      playing = v; bPlay.setAttribute("aria-pressed", String(v)); acc = 0; last = performance.now(); updateReadout();
    }
    function tick(now) {
      if (!alive) return;
      requestAnimationFrame(tick);
      const dt = Math.min((now - last) / 1000, 0.25); last = now;
      if (seekT != null && ready && !inFlight && !document.hidden) {
        const next = Math.min(seekT, curT + maxN); if (next >= seekT) seekT = null; dispatch(next); return;
      }
      if (!playing || !ready || inFlight || document.hidden) return;
      const speed = SPEEDS[+speedSel.value][1];
      let n;
      if (speed === 0) n = maxN;
      else { acc += dt * speed; n = Math.min(Math.floor(acc), Math.max(1, Math.ceil(speed / 6))); if (n < 1) return; acc = Math.min(acc - n, speed / 6); }
      dispatch(Math.min(H, curT + n));
    }
    requestAnimationFrame(tick);
    if (typeof IntersectionObserver !== "undefined") new IntersectionObserver((es) => { if (!es[0].isIntersecting) setPlaying(false); }).observe(root);

    /* ---- controls ---- */
    const restart = () => {
      seekT = null; setPlaying(false); pending = null; inFlight = false; waiting = 0; id++; curT = 0;
      panels.forEach((p) => { p.handle.reset(); ["iou", "area", "retention", "ectopic"].forEach((k) => p.hist[k].fill(NaN)); p.maxT = 0; });
      dispatch(0);
    };
    bRestart.addEventListener("click", restart);
    bPlay.addEventListener("click", () => { if (seekT != null) { seekT = null; updateReadout(); return; } if (!playing && curT >= H) { restart(); } setPlaying(!playing); });
    bBack.addEventListener("click", () => { setPlaying(false); seekT = null; dispatch(curT - 1); });
    bFwd.addEventListener("click", () => { setPlaying(false); seekT = null; dispatch(curT + 1); });
    slider.addEventListener("pointerdown", () => { dragging = true; });
    window.addEventListener("pointerup", () => { dragging = false; });
    slider.addEventListener("input", () => { setPlaying(false); seekTo(tFromU(+slider.value)); });
    slider.addEventListener("change", () => { dragging = false; });
    viewSel.addEventListener("change", () => { mode = viewSel.value; dispatch(curT); });
    olBox.addEventListener("change", () => root.classList.toggle("np-no-outline", !olBox.checked));
    seedIn.addEventListener("change", () => { const v = clamp(Math.round(+seedIn.value) || 1, 1, 9999); seedIn.value = v; cfg.onSeed && cfg.onSeed(v); });
    bSeed.addEventListener("click", () => { const v = 1 + Math.floor(Math.random() * 9999); seedIn.value = v; cfg.onSeed && cfg.onSeed(v); });

    /* ---- panels ---- */
    function setPanels(items, opts) {
      opts = opts || {};
      panels.forEach((p) => p.handle.destroy());
      panelsBox.innerHTML = ""; panels = []; ready = false; pending = null; seekT = null; inFlight = false; waiting = 0; id++; curT = 0; setPlaying(false); updateReadout();
      panelsBox.style.setProperty("--cols", opts.columns || Math.min(items.length, 3));
      let loaded = 0;
      items.forEach((item) => {
        const fig = el("figure", "np-panel");
        const cap = el("figcaption", "np-cap"); cap.innerHTML = `<span class="np-sw" style="background:${item.color || "#4b5563"}"></span><span class="np-title"></span><span class="np-sub"></span>`;
        cap.querySelector(".np-title").textContent = item.title; cap.querySelector(".np-sub").textContent = item.subtitle || "";
        const stage = el("div", "np-stage");
        const canvas = el("canvas", "np-px"); canvas.width = PX; canvas.height = PX; canvas.setAttribute("role", "img");
        const overlay = el("canvas", "np-ol"); overlay.width = PX * 4; overlay.height = PX * 4; overlay.setAttribute("aria-hidden", "true");
        const loading = el("div", "np-loading", item.prepLabel || "Preparing…");
        const badge = el("div", "np-badge"); badge.hidden = true;
        stage.append(canvas, overlay, loading, badge);
        const metricsBox = el("div", "np-metrics", "&nbsp;");
        const spark = el("canvas", "np-spark"); spark.width = 640; spark.height = 150; spark.setAttribute("aria-hidden", "true");
        fig.append(cap, stage, metricsBox, spark); panelsBox.append(fig);
        const p = { title: item.title, color: item.color || "#4b5563", canvas, overlay, spark, ctx: canvas.getContext("2d"), metricsBox, badge, loading, frame: null, metrics: null,
          failedAt: null, maxT: 0, mask: null, markMask: null, markColor: item.mark ? item.mark.color : "#d55e00",
          hist: { iou: new Float32Array(H + 1).fill(NaN), area: new Float32Array(H + 1).fill(NaN), retention: new Float32Array(H + 1).fill(NaN), ectopic: new Float32Array(H + 1).fill(NaN) } };
        if (item.mark) { p.markMask = new Uint8Array(PX * PX); item.mark.pixels.forEach(([y, x]) => { p.markMask[y * PX + x] = 1; }); }
        p.handle = makeHandle(item.spec, item.weights, {
          ready: (info) => {
            p.mask = info.mask; p.loading.hidden = true; drawOutline(p); loaded++;
            if (loaded === panels.length) { ready = true; dispatch(0); }
          },
          frame: (m) => onFrame(p, m),
          error: (msg) => { p.loading.hidden = false; p.loading.textContent = "Simulation error"; console.error(msg); },
        });
        panels.push(p);
      });
    }

    return {
      setPanels, pause: () => setPlaying(false), setNote: (h) => { note.innerHTML = h; },
      destroy() { alive = false; panels.forEach((p) => p.handle.destroy()); },
    };
  }

  window.NCAPlayer = { create };
})();
