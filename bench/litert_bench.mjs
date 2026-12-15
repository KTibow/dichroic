#!/usr/bin/env node
// Times .tflite models in headless Chromium with LiteRT.js 2.6 (the runtime Better Lyrics Composer uses for Dichroic),
// on WebGPU (fp16) or on the CPU (XNNPACK WASM), and checks each output against an fp32 ONNX Runtime reference.
//
//   node bench/litert_bench.mjs <jobs.json> [--passes=3] [--composer=<Composer checkout>]
//
// With --composer, a job with "song" (a .wav/.flac) separates the whole song with Composer's own host code
// (bench/composer_host.mjs: its STFT, iSTFT and chunk loop) and reports whole-song speed, as Composer would see it;
// "vocals" (the true vocal stem) adds the SDR of the result.
//
// jobs.json: [{ "name", "tflite", "ref": "<prefix>" (prefix.in.f32 / prefix.out.f32, NCHW, from bench/make_ref.py),
//               "dims": [1, 4, F, T], "accel": "webgpu" | "wasm", "threads": 1, "warm": 2, "reps": 5 }, ...]
// Each job gets a fresh browser (one LiteRT instance per page is all LiteRT allows), and jobs are shuffled within each
// pass so slow drift on a shared machine doesn't land on one model. Times are per chunk: copy in, run, read back to
// the CPU (as Composer does), median of `reps`. Prints one JSON line per job and pass.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { execFileSync, spawn } from "node:child_process";
import os from "node:os";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const jobs = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const passes = Number((process.argv.find((a) => a.startsWith("--passes=")) || "=1").split("=")[1]);
const lrt = path.join(here, "node_modules/.pnpm/@litertjs+core@2.6.0/node_modules/@litertjs");
const composerArg = (process.argv.find((a) => a.startsWith("--composer=")) || "").split("=")[1];
const hosts = {};
if (composerArg) {
  const { buildHost } = await import("./composer_host.mjs");
  for (const fr of [512, 336]) hosts[fr] = await buildHost(composerArg, fr);
}
// Songs as interleaved stereo f32 at 44.1 kHz, decoded once with ffmpeg
const decoded = new Map();
function decode(file) {
  if (!decoded.has(file)) {
    const out = path.join(os.tmpdir(), `litert-bench-${process.pid}-${decoded.size}.f32`);
    execFileSync("ffmpeg", ["-v", "error", "-nostdin", "-y", "-i", file, "-f", "f32le", "-ac", "2", "-ar", "44100", out]);
    decoded.set(file, out);
  }
  return decoded.get(file);
}
const availMB = () => +/MemAvailable:\s+(\d+)/.exec(fs.readFileSync("/proc/meminfo", "utf8"))[1] / 1024;

const page = `<!doctype html><title>litert</title>
<script type="importmap">{"imports": {"@litertjs/core": "/lrt/core/dist/index.js", "@litertjs/wasm-utils": "/lrt/wasm-utils/dist/index.js"}}</script>
<script type="module">
import * as L from "@litertjs/core";
const f32 = async (u) => new Float32Array(await (await fetch(u)).arrayBuffer());
// NCHW <-> NHWC for [1, C, H, W]
const toNhwc = (a, [, C, H, W]) => { const o = new Float32Array(a.length); for (let c = 0; c < C; c++) for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) o[(h * W + w) * C + c] = a[(c * H + h) * W + w]; return o; };
const toNchw = (a, [, C, H, W]) => { const o = new Float32Array(a.length); for (let c = 0; c < C; c++) for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) o[(c * H + h) * W + w] = a[(h * W + w) * C + c]; return o; };
window.bench = async (job) => {
  await L.loadLiteRt("/lrt/core/wasm/");
  const opts = job.accel === "wasm" ? { accelerator: "wasm", cpuOptions: { numThreads: job.threads || 1 } }
                                    : { accelerator: "webgpu", gpuOptions: { precision: job.precision || "fp16" } };
  const t0 = performance.now();
  const model = await L.loadAndCompile("/file/" + job.tflite, opts);
  const compileMs = performance.now() - t0;
  const ishape = model.getInputDetails()[0].shape, oshape = model.getOutputDetails()[0].shape, d = job.dims;
  const nhwc = (s) => s[3] === d[1] && s[1] !== d[1];
  if (job.song) return await song(job, model, ishape, oshape, d, nhwc, compileMs);
  const x0 = await f32("/file/" + job.ref + ".in.f32"), want = await f32("/file/" + job.ref + ".out.f32");
  const x = nhwc(ishape) ? toNhwc(x0, d) : x0;
  const once = async () => {
    const t = new L.Tensor(x, ishape);
    const outs = await model.run(t);
    const o = job.accel === "wasm" ? outs[0] : await outs[0].moveTo("wasm");
    const y = o.toTypedArray().slice();
    t.delete(); if (o !== outs[0]) o.delete(); for (const z of outs) if (!z.deleted) z.delete();
    return y;
  };
  let y;
  for (let i = 0; i < (job.warm ?? 2); i++) y = await once();
  const ms = [];
  for (let i = 0; i < (job.reps ?? 5); i++) { const s = performance.now(); y = await once(); ms.push(performance.now() - s); }
  const yo = nhwc(oshape) ? toNchw(y, d) : y;
  let num = 0, den = 0, bad = 0;
  for (let i = 0; i < want.length; i++) { if (!Number.isFinite(yo[i])) { bad++; continue; } num += want[i] * want[i]; den += (want[i] - yo[i]) ** 2; }
  ms.sort((a, b) => a - b);
  model.delete();
  return { msMedian: +ms[ms.length >> 1].toFixed(1), msMin: +ms[0].toFixed(1), ms: ms.map((v) => +v.toFixed(1)), compileMs: Math.round(compileMs),
           snr: +(10 * Math.log10(num / Math.max(den, 1e-30))).toFixed(2), nonFinite: bad, ishape, oshape };
};
// Composer's spectra are [F][T][4] (NHWC); a model with NCHW output gets its output transposed (counted in the time).
async function song(job, model, ishape, oshape, d, nhwc, compileMs) {
  const host = await import("/host/" + d[3] + ".mjs");
  const inter = await f32("/abs" + job.songF32);
  const n = inter.length / 2, channels = [new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) { channels[0][i] = inter[2 * i]; channels[1][i] = inter[2 * i + 1]; }
  const run = async (spec) => {
    const t = new L.Tensor(spec, ishape);
    const outs = await model.run(t);
    const o = job.accel === "wasm" ? outs[0] : await outs[0].moveTo("wasm");
    let y = o.toTypedArray().slice();
    t.delete(); if (o !== outs[0]) o.delete(); for (const z of outs) if (!z.deleted) z.delete();
    if (!nhwc(oshape)) y = toNhwc(y, d);
    return y;
  };
  const passes = [];
  let vocals;
  for (let p = 0; p < (job.passes ?? 1); p++) {
    const t0 = performance.now();
    vocals = await host.demixVocals({ channels, totalFrames: n, dimF: d[2], run, isCancelled: () => false, onProgress: () => {} });
    passes.push(performance.now() - t0);
  }
  let sdr = null;
  if (job.vocalsF32) {
    const ref = await f32("/abs" + job.vocalsF32);
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) for (let c = 0; c < 2; c++) { const r = ref[2 * i + c]; num += r * r; den += (r - vocals[c][i]) ** 2; }
    sdr = +(10 * Math.log10((num + 1e-10) / (den + 1e-10))).toFixed(3);
  }
  model.delete();
  return { songS: +(n / 44100).toFixed(2), songMs: passes.map((v) => Math.round(v)), msMedian: passes[0], compileMs: Math.round(compileMs), sdr };
}
window.ready = true;
</script>`;

const MIME = { ".js": "text/javascript", ".wasm": "application/wasm" };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split("?")[0]);
  const h = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
  if (u === "/") { res.writeHead(200, { ...h, "Content-Type": "text/html" }); return res.end(page); }
  if (u.startsWith("/host/")) { res.writeHead(200, { ...h, "Content-Type": "text/javascript" }); return res.end(hosts[u.slice(6, -4)]); }
  const fp = u.startsWith("/lrt/") ? path.join(lrt, u.slice(5)) : u.startsWith("/file/") ? path.resolve(u.slice(6)) : u.startsWith("/abs/") ? u.slice(4) : null;
  if (!fp || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404, h); return res.end(); }
  res.writeHead(200, { ...h, "Content-Type": MIME[path.extname(fp)] || "application/octet-stream", "Content-Length": fs.statSync(fp).size });
  fs.createReadStream(fp).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;

async function runJob(job) {
  for (let i = 0; i < 80 && availMB() < 2500; i++) await new Promise((r) => setTimeout(r, 15000));
  const prof = `/tmp/claude-litert-bench-${process.pid}`;
  const chrome = spawn("/usr/bin/chromium", ["--headless=new", "--no-sandbox", "--enable-unsafe-webgpu", "--enable-features=Vulkan",
    "--use-angle=vulkan", "--use-vulkan=native", "--disable-dev-shm-usage", "--remote-debugging-port=0", `--user-data-dir=${prof}`,
    "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const wd = setInterval(() => { if (availMB() < 1000) { console.error("killed: low memory"); chrome.kill("SIGKILL"); } }, 300);
  const logs = [];
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      let buf = ""; const t = setTimeout(() => reject(new Error("no DevTools URL")), 20000);
      chrome.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\/\/\S+)/); if (m) { clearTimeout(t); resolve(m[1]); } });
    });
    const targets = await (await fetch(`http://127.0.0.1:${new URL(wsUrl).port}/json`)).json();
    const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let id = 0; const pend = new Map();
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
      else if (m.method === "Runtime.consoleAPICalled") logs.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    };
    ws.onclose = () => { for (const p of pend.values()) p.rej(new Error("browser connection closed")); pend.clear(); };
    const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
    await send("Runtime.enable");
    await send("Page.navigate", { url: base + "/" });
    for (let i = 0; i < 100; i++) {
      if ((await send("Runtime.evaluate", { expression: "window.ready === true", returnByValue: true })).result.value) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    const r = await send("Runtime.evaluate", { expression: `bench(${JSON.stringify(job)})`, awaitPromise: true, returnByValue: true, timeout: 900000 });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    // LiteRT logs ops that fall back to the CPU; a model that doesn't run whole on the GPU isn't a fair WebGPU number
    const fallback = logs.filter((l) => /operations will run|not supported|fall ?back/i.test(l)).map((l) => l.slice(0, 200));
    return { ...r.result.value, ...(fallback.length ? { fallback } : {}) };
  } finally {
    clearInterval(wd); chrome.kill("SIGKILL"); fs.rmSync(prof, { recursive: true, force: true });
  }
}

for (let p = 0; p < passes; p++) {
  const order = jobs.map((j) => [Math.random(), j]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  for (const job of order) {
    const load = fs.readFileSync("/proc/loadavg", "utf8").split(" ")[0];
    try {
      if (job.song) { job.songF32 = decode(job.song); if (job.vocals) job.vocalsF32 = decode(job.vocals); }
      const r = await runJob(job);
      const chunkS = job.song ? r.songS : (job.dims[3] - 1) * 1024 / 44100;
      console.log(JSON.stringify({ name: job.name, accel: job.accel, pass: p, load: +load, xRT: +(chunkS / (r.msMedian / 1000)).toFixed(2), ...r }));
    } catch (e) {
      console.log(JSON.stringify({ name: job.name, accel: job.accel, pass: p, load: +load, error: String(e.message || e).slice(0, 400) }));
    }
  }
}
server.close();
