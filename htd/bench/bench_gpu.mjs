#!/usr/bin/env node
// Zero-dependency CDP WebGPU benchmark runner for HTD custom engine on headless Chromium (Vulkan).
// Usage: node htd/bench/bench_gpu.mjs <jobs.json>   (job URLs are relative to htd/)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const jobsFile = process.argv[2];
if (!jobsFile) {
  console.error("Usage: node bench_gpu.mjs <jobs.json>");
  process.exit(2);
}
const jobs = JSON.parse(fs.readFileSync(jobsFile, "utf8"));

const availMB = () => +/MemAvailable:\s+(\d+)/.exec(fs.readFileSync("/proc/meminfo", "utf8"))[1] / 1024;
if (availMB() < 1800) {
  console.error(`Refusing to start: MemAvailable ${availMB() | 0} MB < 1800 MB`);
  process.exit(5);
}

const MIME = { ".html": "text/html", ".js": "application/javascript", ".mjs": "application/javascript", ".onnx": "application/octet-stream", ".f32": "application/octet-stream", ".json": "application/json" };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split("?")[0]);
  const fp = path.join(ROOT, u);
  if (!fp.startsWith(ROOT) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) {
    res.writeHead(404); res.end("not found"); return;
  }
  res.writeHead(200, { "Content-Type": MIME[path.extname(fp)] || "application/octet-stream" });
  fs.createReadStream(fp).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const chrome = spawn("/usr/bin/chromium", [
  "--headless=new", "--no-sandbox", "--enable-unsafe-webgpu",
  "--enable-features=Vulkan", "--use-angle=vulkan", "--use-vulkan=native",
  "--enable-webgpu-developer-features", "--disable-dev-shm-usage",
  "--remote-debugging-port=0", "about:blank",
], { stdio: ["ignore", "pipe", "pipe"] });

const wd = setInterval(() => {
  if (availMB() < 1000) {
    console.error(`Watchdog kill: MemAvailable ${availMB() | 0} MB`);
    chrome.kill("SIGKILL");
    process.exit(6);
  }
}, 300);

const cdpUrl = await new Promise((resolve, reject) => {
  let buf = "";
  const t = setTimeout(() => reject(new Error("Chromium CDP timeout")), 15000);
  chrome.stderr.on("data", (d) => {
    buf += d.toString();
    const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
    if (m) { clearTimeout(t); resolve(m[1]); }
  });
});

// Get page target WebSocket URL
const cdpPort = new URL(cdpUrl).port;
const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
const pageTarget = targets.find((t) => t.type === "page") || targets[0];
const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });

let msgId = 1;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) rej(new Error(JSON.stringify(m.error)));
    else res(m.result);
  } else if (m.method === "Runtime.consoleAPICalled") {
    const txt = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
    if (!/powerPreference/.test(txt)) console.error("[page]", txt.slice(0, 400));
  } else if (m.method === "Runtime.exceptionThrown") {
    console.error("[pageerror]", JSON.stringify(m.params.exceptionDetails));
  }
};
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = msgId++;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params }));
});

await send("Page.enable");
await send("Runtime.enable");
await send("Page.navigate", { url: `http://127.0.0.1:${port}/bench/bench.html` });

// Wait for window.__ready
for (let i = 0; i < 100; i++) {
  const r = await send("Runtime.evaluate", { expression: "Boolean(window.__ready)", returnByValue: true });
  if (r.result.value) break;
  await new Promise((r) => setTimeout(r, 100));
}

const evalRes = await send("Runtime.evaluate", {
  expression: `window.benchBatch(${JSON.stringify(jobs)})`,
  awaitPromise: true,
  returnByValue: true,
});

clearInterval(wd);
ws.close();
chrome.kill();
server.close();

if (evalRes.exceptionDetails) {
  console.error("Eval exception:", JSON.stringify(evalRes.exceptionDetails));
  process.exit(1);
}
console.log(JSON.stringify(evalRes.result.value, null, 2));
