import { parseOnnx } from "/engine/onnx.js";
import { liftHtd, flopsOf } from "/engine/htdmodel.js";
import { HtdGpu, setHalfConv, setHalfGemm } from "/engine/htdgpu.js";

const toFrames = (a, C, F, T) => {
  const o = new Float32Array(a.length);
  for (let c = 0; c < C; c++)
    for (let f = 0; f < F; f++)
      for (let t = 0; t < T; t++)
        o[(t * C + c) * F + f] = a[(c * F + f) * T + t];
  return o;
};

function snr(a, b) {
  let s = 0, e = 0, bad = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(b[i])) { bad++; continue; }
    s += a[i] * a[i];
    const d = a[i] - b[i];
    e += d * d;
  }
  return { snr: +(10 * Math.log10(s / (e + 1e-30))).toFixed(2), bad };
}

let _dev = null;
async function getDevice() {
  if (_dev) return _dev;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter");
  const want = ["shader-f16", "timestamp-query"].filter((x) => adapter.features.has(x));
  _dev = await adapter.requestDevice({
    requiredFeatures: want,
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10),
    },
  });
  _dev.addEventListener("uncapturederror", (ev) => console.error("GPU error:", ev.error.message));
  return _dev;
}

window.benchModel = async ({ url, refIn = null, refOut = null, warm = 2, reps = 5, profile = true, f16 = true, halfConv = true, halfGemm = false } = {}) => {
  setHalfConv(halfConv);
  setHalfGemm(halfGemm);
  const res = { url, f16, halfConv, halfGemm };
  const bytes = await (await fetch(url)).arrayBuffer();
  const t0 = performance.now();
  const m = liftHtd(parseOnnx(bytes, null));
  res.liftMs = Math.round(performance.now() - t0);
  res.F = m.F; res.T = m.T; res.chs = m.chs;
  const dev = await getDevice();
  const t1 = performance.now();
  const eng = await HtdGpu.create(dev, m, { f16, log: (s) => console.log(s) });
  res.createMs = Math.round(performance.now() - t1);
  res.gpuMiB = +(eng.gpuBytes / (1024 * 1024)).toFixed(1);
  res.flops = +(flopsOf(m).total / 1e9).toFixed(2);
  res.nKernels = eng.steps.length;

  let inF;
  if (refIn) {
    const inp = new Float32Array(await (await fetch(refIn)).arrayBuffer());
    inF = toFrames(inp, 4, m.F, m.T);
  } else {
    inF = new Float32Array(4 * m.F * m.T);
    for (let i = 0; i < inF.length; i++) inF[i] = Math.sin(i * 0.13) * 0.5;
  }

  let out;
  for (let w = 0; w < warm; w++) out = await eng.run(inF);
  const ts = [];
  for (let r = 0; r < reps; r++) {
    const t = performance.now();
    out = await eng.run(inF);
    ts.push(+(performance.now() - t).toFixed(2));
  }
  const sorted = ts.slice().sort((a, b) => a - b);
  res.msAll = ts;
  res.msMedian = sorted[Math.floor(sorted.length / 2)];
  res.msMin = sorted[0];
  res.xrt = +(7.7787 * 1000 / res.msMedian).toFixed(2);

  if (refOut) {
    const outRef = new Float32Array(await (await fetch(refOut)).arrayBuffer());
    const refF = toFrames(outRef, 4, m.F, m.T);
    res.snr = snr(refF, out);
  }

  if (profile) {
    const p = await eng.profile(inF);
    res.profileTotal = +p.reduce((a, x) => a + x.ms, 0).toFixed(2);
    const by = {};
    for (const x of p) {
      const k = x.name.replace(/^(enc|dec)\d\./, "$1.").replace(/^bot\d\./, "bot.").replace(/dc\d\./, "dc.");
      by[k] = +((by[k] || 0) + x.ms).toFixed(2);
    }
    res.byKind = by;
    res.kernels = p;
  }

  // Explicitly destroy GPU buffers to keep memory low across multi-model runs
  for (const b of eng.bufs) b.destroy();
  for (const b of eng.ring) b.destroy();
  return res;
};

window.benchBatch = async (jobs) => {
  const out = [];
  for (const j of jobs) {
    try {
      out.push(await window.benchModel(j));
    } catch (e) {
      out.push({ url: j.url, error: String(e.stack || e.message) });
    }
  }
  return out;
};

window.__ready = true;
