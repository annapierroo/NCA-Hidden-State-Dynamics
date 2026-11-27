"use strict";
(async function () {
  const NS = "http://www.w3.org/2000/svg";
  const get = (n) => fetch("data/" + n + ".json").then((r) => r.json());
  let E1, E2, E3, IMG, SIM;
  try { [E1, E2, E3, IMG, SIM] = await Promise.all(["exp1", "exp2", "exp3", "images", "sim"].map(get)); }
  catch (e) {
    document.querySelector("main").insertAdjacentHTML("afterbegin",
      '<p class="notice">The data files could not be loaded. If you opened this page from disk, serve it with a local web server (for example <code>python3 -m http.server</code> in this folder).</p>');
    return;
  }

  /* ---------- helpers ---------- */
  const $ = (s) => document.querySelector(s);
  const S = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  };
  const f2 = (x) => (x == null ? "–" : x.toFixed(2));
  const sci = (x) => (x == null ? "–" : x === 0 ? "0" : Math.abs(x) >= 0.01 && Math.abs(x) < 1000 ? String(+x.toPrecision(3)) : x.toExponential(1).replace("e+", "e"));
  const thousands = (n) => Math.round(n).toLocaleString("en-US");
  const steps = (n) => (Number.isInteger(n) ? thousands(n) : n.toLocaleString("en-US", { maximumFractionDigits: 1 }));
  const median = (a) => { const v = a.filter((x) => x != null).sort((p, q) => p - q); if (!v.length) return null; const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
  function buttons(box, items, current, onPick, cls) {
    box.innerHTML = "";
    items.forEach(([key, label]) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = label; b.setAttribute("aria-pressed", String(key === current));
      b.addEventListener("click", () => { onPick(key); buttons(box, items, key, onPick, cls); });
      box.appendChild(b);
    });
  }
  function seg(box, onPick) {
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      onPick(b.dataset.v);
    }));
  }
  const logTicks = (lo, hi) => { const t = []; for (let e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) t.push(Math.pow(10, e)); return t; };
  const tickLabel = (v) => (v >= 1 && v < 1e4 ? thousands(v) : v.toExponential(0).replace("e+", "e"));

  /* ---------- live simulation helpers ---------- */
  const wcache = {};
  const weights = (key) => (wcache[key] = wcache[key] || fetch(SIM.models[key]).then((r) => r.json()).then((j) => {
    const bin = atob(j.b64), u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i); return u8.buffer;
  }));
  const colsFor = (n) => (n <= 1 ? 1 : n === 2 || n === 4 ? 2 : 3);
  const timers = {}, tokens = { e1: 0, e2: 0, e3: 0 };
  /* Simulations start only when their section approaches the viewport. */
  const seen = {}, waiting = {};
  const io = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return; const id = e.target.id; seen[id] = true; io.unobserve(e.target); if (waiting[id]) { const f = waiting[id]; waiting[id] = null; f(); }
  }), { rootMargin: "400px" });
  const whenSeen = (id, fn) => { if (!io || seen[id]) return fn(); waiting[id] = fn; };
  const later = (key, fn, ms) => { clearTimeout(timers[key]); timers[key] = setTimeout(fn, ms || 80); };
  function toggleChips(box, items, set, opt) {
    box.innerHTML = "";
    items.forEach(([id, label, color]) => {
      const b = document.createElement("button"); b.type = "button";
      b.style.setProperty("--c", color || "#4b5563"); b.setAttribute("aria-pressed", String(set.has(id)));
      b.innerHTML = '<span class="sw"></span>' + label;
      b.addEventListener("click", () => {
        if (set.has(id)) { if (set.size <= 1) return; set.delete(id); }
        else {
          if (opt.count && opt.count(id) > 6) { const h = $(opt.hint); h.hidden = false; clearTimeout(h._t); h._t = setTimeout(() => { h.hidden = true; }, 3500); return; }
          set.add(id);
        }
        toggleChips(box, items, set, opt); opt.onChange();
      });
      box.appendChild(b);
    });
  }
  const BLUE = "#2b5c8a", ORANGE = "#c0501a", LIGHTBLUE = "#6a9bc3";

  /* ---------- Experiment 1 ---------- */
  const E1C = [
    ["baseline", "Unperturbed control", "#4b5563"],
    ["hidden_freeze", "Global hidden freezing", "#d55e00"],
    ["hidden_freeze_morphology", "Target-mask hidden freezing", "#e69f00"],
    ["hidden_freeze_first_6", "Partial freezing (6 of 12 channels)", "#cc79a7"],
    ["restore_beta_0p1", "Continuous mature restoration", "#009e73"],
    ["periodic_reset_150", "Periodic mature restoration", "#56b4e9"],
    ["restore_development_step_16_beta_0p1", "Continuous early restoration", "#0072b2"],
    ["restore_development_step_16_period_150", "Periodic early restoration", "#7b5ea7"],
  ];
  const MORPH = [["gecko", "Gecko"], ["butterfly", "Butterfly"], ["planaria", "Planaria"], ["spider", "Spider"]];
  const e1 = { m: "gecko", on: new Set(["baseline", "hidden_freeze", "restore_beta_0p1"]), scale: "log", figKind: "metrics", figCond: "baseline", seed: 1 };

  function e1Chips() {
    toggleChips($("#e1-conds"), E1C.map(([id, label, color]) => [id, label, color]), e1.on,
      { max: 6, hint: "#e1-hint", count: () => e1.on.size + 1, onChange: () => { e1Table(); e1Panels(); } });
  }
  const e1Visible = () => E1C.filter((c) => e1.on.has(c[0]));

  function e1Table() {
    const t = $("#e1-table");
    const rows = E1C.map(([id, label, color]) => {
      const d = E1.morphologies[e1.m][id];
      const exit = d.left === d.n ? steps(d.median_exit) : d.median_exit != null ? steps(d.median_exit) : `&gt; 10,000 (${d.n - d.left}/${d.n} never left)`;
      return `<tr><td><span class="dot" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${color};margin-right:8px"></span>${label}</td><td>${d.left}/${d.n}</td><td>${exit}</td><td>${d.n_valid_final}/${d.n}</td><td>${f2(d.median.iou)}</td><td>${f2(d.median.area)}</td><td>${sci(d.median.mse)}</td></tr>`;
    }).join("");
    t.innerHTML = "<thead><tr><th>Intervention</th><th>Left regime</th><th>Median exit (steps)</th><th>Valid at 10,000</th><th>Median IoU</th><th>Median area ratio</th><th>Median MSE</th></tr></thead><tbody>" + rows + "</tbody>";
  }

  const E1FIG = [["metrics", "Population metrics"], ["hidden", "Hidden-channel dynamics"], ["visible", "RGBA dynamics"], ["snapshots", "Representative snapshots"], ["final", "Final states (all replicates)"]];
  function e1Fig() {
    const m = IMG.exp1[e1.m]; buttons($("#e1-fig-kind"), E1FIG, e1.figKind, (k) => { e1.figKind = k; e1Fig(); });
    const cb = $("#e1-fig-cond"); cb.hidden = e1.figKind !== "final";
    if (!cb.hidden) buttons(cb, E1C.map((c) => [c[0], c[1]]), e1.figCond, (k) => { e1.figCond = k; e1Fig(); });
    const src = e1.figKind === "final" ? m.final[e1.figCond] : m[e1.figKind];
    const cap = { metrics: "Median and interquartile band of RGBA MSE, alpha IoU and area ratio over 10,000 steps for the 30 replicates, for each intervention.", hidden: "Distance of the hidden state from the mature reference over time.", visible: "Dynamics of the visible RGBA channels.", snapshots: "One representative replicate: states at selected steps for every intervention.", final: "States at step 10,000 for all replicates of the selected intervention." }[e1.figKind];
    $("#e1-fig").src = "img/" + src; $("#e1-fig").alt = `${MORPH.find((x) => x[0] === e1.m)[1]}: ${E1FIG.find((x) => x[0] === e1.figKind)[1]}`;
    $("#e1-fig-link").href = "img/" + src; $("#e1-fig-cap").textContent = `${MORPH.find((x) => x[0] === e1.m)[1]}. ${cap}`;
  }
  function e1Draw() { e1Table(); e1Fig(); e1Panels(); }
  buttons($("#e1-morph"), MORPH, e1.m, (k) => { e1.m = k; e1Draw(); });
  const e1Player = NCAPlayer.create($("#e1-player"), {
    horizon: 10000, snaps: [0, 100, 500, 1000, 2000, 5000, 10000], seed: e1.seed,
    metrics: [["iou", "IoU"], ["area", "Area ratio"]],
    note: "Each panel is one live rollout of the Growing NCA from the same mature state; the lower plot shows the alpha IoU with the target over time (logarithmic time axis). The outline marks the target silhouette. The interventions act on the hidden channels only; in the deviation view, colour encodes the distance of the hidden state from its reference H*.",
    onSeed: (v) => { e1.seed = v; e1Panels(); },
  });
  function e1Panels() {
    whenSeen("e1-player", () => later("e1", async () => {
      const tok = ++tokens.e1, w = await weights("growing/" + e1.m), mask = SIM.targets[e1.m].alpha;
      if (tok !== tokens.e1) return;
      const items = E1C.filter((c) => e1.on.has(c[0])).map(([id, label, color]) => ({
        title: label, color, weights: w, spec: { exp: 1, morph: e1.m, seed: e1.seed, cond: id, targetBits: mask, horizon: 10000 },
      }));
      e1Player.setPanels(items, { columns: colsFor(items.length) });
    }));
  }
  e1Chips(); e1Draw();

  /* ---------- Experiment 2 ---------- */
  const E2B = {
    gecko: [["control", "Unperturbed control"], ["noise_0p1", "Hidden noise 10%"], ["noise_0p25", "Hidden noise 25%"], ["erase_leg", "Erase leg"], ["erase_head", "Erase head"], ["erase_tail", "Erase tail"], ["erase_torso", "Erase torso"]],
    butterfly: [["control", "Unperturbed control"], ["noise_0p1", "Hidden noise 10%"], ["noise_0p25", "Hidden noise 25%"], ["erase_upper_left_wing", "Erase upper-left wing"], ["erase_upper_right_wing", "Erase upper-right wing"], ["erase_lower_left_wing", "Erase lower-left wing"], ["erase_central_body", "Erase central body"]],
  };
  const E2EP = [
    ["morphology_retained_or_recovered", "Shape retained or recovered", "Fraction of replicates whose morphology ends within the recovery criteria, whether or not it left them in between."],
    ["paired_hidden_return", "Hidden state returns to control", "Fraction of replicates whose hidden state returns to the paired unperturbed control (a hidden-state return implies shape recovery only if that control keeps the target)."],
    ["morphology_never_left_target", "Never left the target", "Fraction of replicates whose shape never left the recovery criteria after the perturbation."],
    ["morphology_recovered_after_exit", "Recovered after leaving", "Among the replicates that left the criteria, the fraction that recovered. The number eligible is shown as the denominator."],
  ];
  const SYS = { persistent: ["Persistent NCA", "#2b5c8a"], growing_restore: ["Growing NCA + restoration", "#c0501a"] };
  const e2DefaultPert = (m) => new Set(["control", m === "gecko" ? "erase_torso" : "erase_central_body"]);
  const e2 = { m: "gecko", ep: "morphology_retained_or_recovered", fig: "recovery", sys: new Set(["persistent", "growing_restore"]), pert: e2DefaultPert("gecko"), seed: 1 };
  const fmtD = (p) => { if (!p) return "–"; const d = p.growing_minus_persistent_fraction, lo = p.paired_bootstrap_ci95_low, hi = p.paired_bootstrap_ci95_high; const s = (d > 0 ? "+" : d < 0 ? "−" : "") + Math.abs(d).toFixed(2); return Math.abs(hi - lo) < 1e-9 ? s : `${s} [${lo.toFixed(2)}, ${hi.toFixed(2)}]`; };
  function e2Draw() {
    const rec = E2[e2.m].recovery, pair = E2[e2.m].paired, order = E2B[e2.m];
    const row = (sys, b) => rec.find((r) => r.system === sys && r.branch === b && r.endpoint === e2.ep);
    const box = $("#e2-chart"); box.innerHTML = "";
    const W = 900, rowH = 52, ml = 200, mr = 30, mt = 10, mb = 78, H = mt + order.length * rowH + mb, pw = W - ml - mr, X = (v) => ml + v * pw;
    const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Success fraction with Wilson intervals for each perturbation and model" });
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => svg.append(S("line", { x1: X(v), x2: X(v), y1: mt, y2: H - mb, class: "grid" }), S("text", { x: X(v), y: H - mb + 17, "text-anchor": "middle" }, v.toFixed(2))));
    svg.append(S("text", { x: ml + pw / 2, y: H - mb + 38, "text-anchor": "middle" }, "Fraction of replicates (95% Wilson interval)"));
    order.forEach(([b, label], i) => {
      const cy = mt + i * rowH + rowH / 2; svg.append(S("text", { x: ml - 12, y: cy + 4, "text-anchor": "end", class: "lab" }, label));
      ["persistent", "growing_restore"].forEach((s, j) => {
        const r = row(s, b), y = cy + (j ? 9 : -9), col = SYS[s][1]; if (!r) return;
        if (r.fraction == null || !r.n_eligible) { svg.append(S("text", { x: ml + 6, y: y + 4, fill: "#6b7480", "font-size": 11.5 }, `${SYS[s][0]}: none eligible`)); return; }
        svg.append(S("line", { x1: X(r.ci95_low), x2: X(r.ci95_high), y1: y, y2: y, stroke: col, "stroke-width": 2.4, "stroke-linecap": "round" }));
        const c = S("circle", { cx: X(r.fraction), cy: y, r: 5, fill: col, stroke: "#fff", "stroke-width": 1 }); c.append(S("title", {}, `${SYS[s][0]}: ${r.successes}/${r.n_eligible} (${f2(r.fraction)}), 95% interval ${f2(r.ci95_low)}–${f2(r.ci95_high)}`)); svg.append(c);
      });
    });
    let lx = ml; Object.values(SYS).forEach(([n, c]) => { svg.append(S("circle", { cx: lx, cy: H - mb + 62, r: 5, fill: c }), S("text", { x: lx + 10, y: H - mb + 66 }, n)); lx += 210; });
    box.appendChild(svg);
    const tr = order.map(([b, label]) => {
      const a = row("persistent", b), g = row("growing_restore", b), p = pair.find((x) => x.branch === b && x.endpoint === e2.ep);
      const cell = (r) => (r && r.n_eligible ? `${r.successes}/${r.n_eligible}` : "–");
      return `<tr><td>${label}</td><td>${cell(a)}</td><td>${cell(g)}</td><td>${fmtD(p)}</td></tr>`;
    }).join("");
    $("#e2-table").innerHTML = "<thead><tr><th>Perturbation</th><th>Persistent</th><th>Growing + restoration</th><th>&Delta; (G+R − P) [95% bootstrap]</th></tr></thead><tbody>" + tr + "</tbody>";
    $("#e2-endpoint-desc").textContent = E2EP.find((x) => x[0] === e2.ep)[2];
    e2Fig();
  }
  function e2Fig() {
    const m = IMG.exp2[e2.m], name = MORPH.find((x) => x[0] === e2.m)[1];
    const kinds = [["recovery", "Stability and recovery"], ["hidden", "Hidden-state distance to control"], ["deviation", "Morphological deviation"], ["masks", "Erased regions"],
      ["snap_persistent", "Persistent: snapshots"], ["snap_growing_restore", "Growing + restoration: snapshots"], ["pca_persistent", "Persistent: hidden PCA"], ["pca_growing_restore", "Growing + restoration: hidden PCA"]];
    buttons($("#e2-fig-kind"), kinds, e2.fig, (k) => { e2.fig = k; e2Fig(); });
    let src, cap;
    if (e2.fig.startsWith("snap_")) { const s = e2.fig.slice(5); src = m.pca[s].snapshots; cap = `${SYS[s][0]}, replicate ${m.pca[s].replicate}: states after each perturbation.`; }
    else if (e2.fig.startsWith("pca_")) { const s = e2.fig.slice(4); src = m.pca[s].pca3d; cap = `${SYS[s][0]}, replicate ${m.pca[s].replicate}: hidden state projected on the first three principal components (basis fitted on the pre-pulse control). Light blue: pre-pulse reference states; colour: steps after attainment.`; }
    else { src = m[e2.fig]; cap = { recovery: "RGBA MSE and alpha IoU of both models after each perturbation (median and interquartile band over 30 replicates).", hidden: "RMS distance of the hidden state from the paired unperturbed control.", deviation: "Deviation of the morphology from the paired control.", masks: "Anatomical regions erased in the experiment." }[e2.fig]; }
    $("#e2-fig").src = "img/" + src; $("#e2-fig").alt = `${name}: ${kinds.find((x) => x[0] === e2.fig)[1]}`; $("#e2-fig-link").href = "img/" + src; $("#e2-fig-cap").textContent = `${name}. ${cap}`;
  }
  const e2Player = NCAPlayer.create($("#e2-player"), {
    horizon: 10000, snaps: [0, 100, 500, 1000, 2000, 5000, 10000], seed: e2.seed,
    metrics: [["iou", "IoU"], ["area", "Area ratio"]],
    note: "t = 0 is the step of the perturbation, applied after 500 steps of unperturbed dynamics. The gray outline marks the target silhouette and the orange outline the erased region. Within a column, panels share the model and the random stream, so they differ only by the perturbation.",
    onSeed: (v) => { e2.seed = v; e2Panels(); },
  });
  const e2Count = (pert, sys) => pert.size * sys.size;
  function e2Chips() {
    toggleChips($("#e2-sys"), Object.entries(SYS).map(([k, v]) => [k, v[0], v[1]]), e2.sys,
      { hint: "#e2-hint", count: (id) => e2Count(e2.pert, new Set([...e2.sys, id])), onChange: e2Panels });
    const pc = (b) => (b === "control" ? "#4b5563" : b.startsWith("noise") ? "#7b5ea7" : "#d55e00");
    toggleChips($("#e2-pert"), E2B[e2.m].map(([b, label]) => [b, label, pc(b)]), e2.pert,
      { hint: "#e2-hint", count: (id) => e2Count(new Set([...e2.pert, id]), e2.sys), onChange: e2Panels });
  }
  function e2Panels() {
    whenSeen("e2-player", () => later("e2", async () => {
      const tok = ++tokens.e2, m = e2.m, mask = SIM.targets[m].alpha, parts = SIM.exp2[m];
      const erasure = Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, v.pixels]));
      const items = [];
      for (const [b, label] of E2B[m]) {
        if (!e2.pert.has(b)) continue;
        for (const sy of ["persistent", "growing_restore"]) {
          if (!e2.sys.has(sy)) continue;
          const w = await weights((sy === "persistent" ? "persistent/" : "growing/") + m);
          items.push({
            title: label, subtitle: SYS[sy][0], color: SYS[sy][1], weights: w, prepLabel: "Preparing (580 steps)…",
            mark: b.startsWith("erase_") ? { pixels: parts[b.slice(6)].pixels, color: "#d55e00" } : null,
            spec: { exp: 2, morph: m, system: sy, seed: e2.seed, kind: b, targetBits: mask, erasure, horizon: 10000 },
          });
        }
      }
      if (tok !== tokens.e2) return;
      e2Player.setPanels(items, { columns: e2.sys.size });
    }));
  }
  buttons($("#e2-morph"), [["gecko", "Gecko"], ["butterfly", "Butterfly"]], e2.m, (k) => { e2.m = k; e2.pert = e2DefaultPert(k); e2Chips(); e2Draw(); e2Panels(); });
  buttons($("#e2-endpoint"), E2EP.map((x) => [x[0], x[1]]), e2.ep, (k) => { e2.ep = k; e2Draw(); });
  e2Chips(); e2Draw(); e2Panels();

  /* ---------- Experiment 3 ---------- */
  const SHORT = { persistent: "Persistent", growing_restore: "Growing + restore" };
  const BASE = { transplant_leg_from_tail: "Leg ← tail", transplant_head_from_leg: "Head ← leg", transplant_tail_from_head: "Tail ← head", transplant_head_from_tail: "Head ← tail", insert_tail: "Insert second tail", insert_head: "Insert second head" };
  const e3 = { man: "transplant", m: "gecko", fig: "preview", seed: 1, vars: new Set(["pfree", "gdonor"]), segs: new Set() };
  const E3VAR = [["pfree", "Persistent · free after clamp", BLUE], ["plocal", "Persistent · local restoration (β = 0.1)", LIGHTBLUE], ["gdonor", "Growing + restoration · donor reference", ORANGE]];
  const e3Plans = () => SIM.exp3[e3.man][e3.m].plans;
  const e3SegLabel = (k) => (k === "control" ? "Control" : k.startsWith("insertion_") ? "Insert second " + k.slice(10) : `${k[0].toUpperCase() + k.slice(1)} ← ${e3Plans()[k].donor}`);
  const e3Reset = () => { e3.segs = new Set(["control", Object.keys(e3Plans())[0]]); };
  const e3Count = (segs, vars) => [...segs].reduce((n, k) => n + (k === "control" ? (vars.has("pfree") || vars.has("plocal") ? 1 : 0) + (vars.has("gdonor") ? 1 : 0) : vars.size), 0);
  function e3Rows() {
    const data = E3[`${e3.man}/${e3.m}`], out = [];
    ["persistent", "growing_restore"].forEach((s) => {
      const conds = [...new Set(data.filter((r) => r.system === s).map((r) => r.condition))];
      conds.sort((a, b) => (a === "control" ? -1 : b === "control" ? 1 : 0));
      conds.forEach((c) => {
        const x = data.filter((r) => r.system === s && r.condition === c), base = c.replace("_local_restore", "");
        const mode = s === "growing_restore" ? "donor reference" : c.endsWith("_local_restore") ? "local restore" : "free";
        const label = c === "control" ? `${SHORT[s]} · control` : `${SHORT[s]} · ${BASE[base]} · ${mode}`;
        out.push({ s, c, label, x });
      });
    });
    return out;
  }
  function e3Table() {
    const rows = e3Rows();
    const body = rows.map((r) => {
      const md = (k) => median(r.x.map((d) => d[k])), fail = r.x.filter((d) => d.numerical_failure_step != null).length;
      return `<tr><td>${r.label}</td><td>${f2(md("final_composite_alpha_iou"))}</td><td>${f2(md("final_alpha_iou"))}</td><td>${f2(md("final_composite_area_ratio"))}</td><td>${f2(md("final_composite_target_retention"))}</td><td>${f2(md("final_composite_ectopic_growth"))}</td><td>${fail}/${r.x.length}</td></tr>`;
    }).join("");
    $("#e3-table").innerHTML = "<thead><tr><th>Condition</th><th>Composite IoU</th><th>IoU vs original</th><th>Area ratio</th><th>Retention</th><th>Ectopic</th><th>Diverged</th></tr></thead><tbody>" + body + "</tbody>";
  }
  function e3Fig() {
    const m = IMG.exp3[`${e3.man}/${e3.m}`], name = MORPH.find((x) => x[0] === e3.m)[1];
    const kinds = [["preview", "Graft layout"], ["metrics", "Population metrics"], ["persistent", "Persistent: snapshots"], ["growing_restore", "Growing + restoration: snapshots"]];
    buttons($("#e3-fig-kind"), kinds, e3.fig, (k) => { e3.fig = k; e3Fig(); });
    let src, cap;
    if (e3.fig === "preview") { src = m.preview; cap = "Donor and target regions of the manipulation."; }
    else if (e3.fig === "metrics") { src = m.metrics; cap = "Population metrics over the horizon for both systems."; }
    else { src = m[e3.fig].img; cap = `${SYS[e3.fig][0]}, replicate ${m[e3.fig].replicate}: snapshots of the manipulation and its outcome.`; }
    $("#e3-fig").src = "img/" + src; $("#e3-fig").alt = `${name} ${e3.man}: ${kinds.find((x) => x[0] === e3.fig)[1]}`; $("#e3-fig-link").href = "img/" + src; $("#e3-fig-cap").textContent = `${name}, ${e3.man}. ${cap}`;
  }
  const e3Player = NCAPlayer.create($("#e3-player"), {
    horizon: 6000, snaps: [0, 100, 300, 500, 1000, 3000, 6000], seed: e3.seed, markers: [{ t: 300, label: "graft released" }],
    metrics: [["iou", "Composite IoU"], ["retention", "Retention"], ["ectopic", "Ectopic growth"]],
    note: "All panels show the same step t. The donor hidden vectors are clamped at the graft for the first 300 steps, until the marker \u201cgraft released\u201d (orange outline: graft footprint); the wound, if any, is erased in all channels. The gray outline is the composite target against which IoU, retention and ectopic growth are computed. The orange outline of the insertion lies outside the original silhouette.",
    onSeed: (v) => { e3.seed = v; e3Panels(); },
  });
  function e3Chips() {
    const keys = ["control", ...Object.keys(e3Plans())], pc = (k) => (k === "control" ? "#4b5563" : "#d55e00");
    toggleChips($("#e3-seg"), keys.map((k) => [k, e3SegLabel(k), pc(k)]), e3.segs,
      { hint: "#e3-hint", count: (id) => e3Count(new Set([...e3.segs, id]), e3.vars), onChange: e3Panels });
    toggleChips($("#e3-var"), E3VAR, e3.vars,
      { hint: "#e3-hint", count: (id) => e3Count(e3.segs, new Set([...e3.vars, id])), onChange: e3Panels });
  }
  function e3Panels() {
    whenSeen("e3-player", () => later("e3", async () => {
      const tok = ++tokens.e3, m = e3.m, mask = SIM.targets[m].alpha, plans = e3Plans(), items = [];
      for (const k of ["control", ...Object.keys(plans)]) {
        if (!e3.segs.has(k)) continue;
        for (const [v, vlabel, color] of E3VAR) {
          if (!e3.vars.has(v)) continue;
          if (k === "control" && v === "plocal") continue; // identical to the free persistent control
          const system = v === "gdonor" ? "growing_restore" : "persistent", variant = { pfree: "free", plocal: "local", gdonor: "donor" }[v];
          const w = await weights((system === "persistent" ? "persistent/" : "growing/") + m);
          items.push({
            title: e3SegLabel(k), subtitle: k === "control" ? (system === "persistent" ? "Persistent NCA" : "Growing NCA + restoration") : vlabel, color, weights: w,
            mark: k === "control" ? null : { pixels: plans[k].destination, color: "#d55e00" },
            spec: { exp: 3, morph: m, system, variant, seed: e3.seed, plan: k === "control" ? null : plans[k], targetBits: mask, horizon: 6000 },
          });
        }
      }
      if (tok !== tokens.e3) return;
      e3Player.setPanels(items, { columns: colsFor(items.length) });
    }));
  }
  function e3Draw() { e3Table(); e3Fig(); e3Reset(); e3Chips(); e3Panels(); }
  buttons($("#e3-man"), [["transplant", "Transplantation"], ["insertion", "Insertion"]], e3.man, (k) => { e3.man = k; e3Draw(); });
  buttons($("#e3-morph"), [["gecko", "Gecko"], ["planaria", "Planaria"]], e3.m, (k) => { e3.m = k; e3Draw(); });
  e3Draw();
  ["e1-player", "e2-player", "e3-player"].forEach((id) => io && io.observe($("#" + id)));
})();
