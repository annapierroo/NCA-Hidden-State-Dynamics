/* Web Worker: runs one NCA panel (one branch of an experiment) off the main thread. */
importScripts("nca.js");
self.postMessage({ type: "alive" });

let core = null, job = null, timer = null;

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.cmd === "init") {
      core = new NCA.PanelCore(m.spec, m.weights);
      const info = core.init();
      const mask = Uint8Array.from(info.mask);
      self.postMessage({ type: "ready", info: { mask, prepOk: info.prepOk } }, [mask.buffer]);
    } else if (m.cmd === "reset") {
      core.reset();
    } else if (m.cmd === "goto") {
      job = m;
      if (!timer) timer = setTimeout(work, 0);
    }
  } catch (err) {
    self.postMessage({ type: "error", message: String(err && err.stack || err) });
  }
};

function work() {
  timer = null;
  if (!job) return;
  const j = job;
  try {
    const r = core.gotoChunk(j.t, 25);
    if (r.done && job === j) {
      job = null;
      const s = core.snapshot(j.mode), h = s.hist;
      self.postMessage({ type: "frame", id: j.id, ...s },
        [s.frame.buffer, h.iou.buffer, h.area.buffer, h.retention.buffer, h.ectopic.buffer]);
    } else {
      timer = setTimeout(work, 0);
    }
  } catch (err) {
    job = null;
    self.postMessage({ type: "error", message: String(err && err.stack || err) });
  }
}
