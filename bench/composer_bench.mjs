#!/usr/bin/env node
// Times Better Lyrics Composer's own vocal separation (its real workers, STFT and chunking included) in headless
// Chromium on this machine's GPU, through Composer's local bench page (src/bench-sep.ts, built with
// VITE_VOCAL_MODEL_BASE_URL=http://127.0.0.1:8796). This is the HTDemucs baseline Dichroic's speeds are quoted against.
//
//   node bench/composer_bench.mjs <composer dist> <models dir> <clip.wav> <variant>[:wasm] [...] [--reps=3]
//
// Variants are Composer's: fp16 / fp32 (HTDemucs on ONNX Runtime Web), dichroic-5x ... dichroic-2x, voc-ft (LiteRT.js).
// ":wasm" forces the CPU path. Prints one JSON line per run; each run is a fresh page (fresh worker, model compiled
// again), and processMs excludes that load.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const opt = Object.fromEntries(process.argv.slice(2).filter((a) => a.startsWith("--")).map((a) => a.slice(2).split("=")));
const [dist, models, clip, ...variants] = args;
const reps = Number(opt.reps || 3);
const MIME = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml" };

const availMB = () => +/MemAvailable:\s+(\d+)/.exec(fs.readFileSync("/proc/meminfo", "utf8"))[1] / 1024;

function serve(root, port, extra) {
  return new Promise((r) => {
    const s = http.createServer((req, res) => {
      const u = decodeURIComponent(req.url.split("?")[0]);
      const h = { "Access-Control-Allow-Origin": "*", "Cross-Origin-Resource-Policy": "cross-origin" };
      if (extra && extra(req, res, u, h)) return;
      const fp = path.join(root, u === "/" ? "index.html" : u);
      if (!fp.startsWith(root) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404, h); res.end(); return; }
      res.writeHead(200, { ...h, "Content-Type": MIME[path.extname(fp)] || "application/octet-stream", "Content-Length": fs.statSync(fp).size });
      fs.createReadStream(fp).pipe(res);
    });
    s.listen(port, "127.0.0.1", () => r(s));
  });
}

// :8796 is what the build expects: model files, plus the clip under /clip/<name>.
const clipName = path.basename(clip);
const files = await serve(path.resolve(models), 8796, (req, res, u, h) => {
  if (req.method === "OPTIONS") { res.writeHead(204, { ...h, "Access-Control-Allow-Headers": "*", "Access-Control-Allow-Methods": "GET,POST" }); res.end(); return true; }
  if (u === `/clip/${clipName}`) { res.writeHead(200, { ...h, "Content-Type": "audio/wav" }); fs.createReadStream(clip).pipe(res); return true; }
  return false;
});
const site = await serve(path.resolve(dist), 0);
const base = `http://127.0.0.1:${site.address().port}`;

async function runOne(variant, forceWasm) {
  const gate = Number(process.env.MIN_FREE_MB || 2000), floor = Number(process.env.KILL_FREE_MB || 1000);
  if (availMB() < gate) throw new Error(`MemAvailable ${availMB() | 0} MB < ${gate}`);
  const chrome = spawn("/usr/bin/chromium", ["--headless=new", "--no-sandbox", "--enable-unsafe-webgpu", "--enable-features=Vulkan",
    "--use-angle=vulkan", "--use-vulkan=native", "--disable-dev-shm-usage", "--remote-debugging-port=0",
    `--user-data-dir=/tmp/claude-composer-bench-${process.pid}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const wd = setInterval(() => { if (availMB() < floor) { chrome.kill("SIGKILL"); console.error("killed: low memory"); } }, 300);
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
      else if (m.method === "Runtime.consoleAPICalled" && process.env.VERBOSE) console.error("[page]", m.params.args.map((a) => a.value ?? a.description).join(" ").slice(0, 300));
      else if (m.method === "Runtime.exceptionThrown") console.error("[page error]", m.params.exceptionDetails.exception?.description?.slice(0, 300));
    };
    ws.onclose = () => { for (const p of pend.values()) p.rej(new Error("browser connection closed")); pend.clear(); };
    const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Page.navigate", { url: `${base}/bench-sep.html` });
    for (let i = 0; i < 100; i++) {
      const r = await send("Runtime.evaluate", { expression: "typeof window.benchSep", returnByValue: true });
      if (r.result.value === "function") break;
      await new Promise((r) => setTimeout(r, 200));
    }
    const gpu = await send("Runtime.evaluate", { awaitPromise: true, returnByValue: true, expression:
      "navigator.gpu?.requestAdapter().then(a => a ? [a.info.vendor, a.info.architecture, a.info.description].filter(Boolean).join(' ') : 'none')" });
    const expr = `benchSep(${JSON.stringify({ variant, forceWasm, clips: [`clip/${clipName}`] })})`;
    const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, timeout: 1800000 });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return { gpu: gpu.result.value, ...r.result.value[0] };
  } finally {
    clearInterval(wd); chrome.kill("SIGKILL");
    fs.rmSync(`/tmp/claude-composer-bench-${process.pid}`, { recursive: true, force: true });
  }
}

for (const v of variants) {
  const [variant, mode] = v.split(":");
  for (let k = 0; k < reps; k++) {
    try {
      const r = await runOne(variant, mode === "wasm");
      console.log(JSON.stringify({ variant, backend: mode === "wasm" ? "wasm" : "webgpu", rep: k, ...r, xRT: +(r.seconds / (r.processMs / 1000)).toFixed(2) }));
    } catch (e) {
      console.log(JSON.stringify({ variant, backend: mode === "wasm" ? "wasm" : "webgpu", rep: k, error: String(e.message || e).slice(0, 300) }));
    }
  }
}
files.close(); site.close();
