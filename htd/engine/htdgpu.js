// WebGPU engine for spectral HTDemucs cores (htdmodel.js's model description -> hand-written WGSL kernels).
// Activations are [F rows][C][T] (rows = frequency, T contiguous), stored f16 when the device has shader-f16 and the
// caller allows it (f32 otherwise); the transformer, GroupNorm inputs and all statistics stay f32, and so does all math.
// The graph input and output are frame-major [T][4][F] f32, which is what the STFT makes and the iSTFT takes.
// GroupNorm/LayerNorm statistics: per-workgroup (n, mean, M2) partials merged with Chan's formula, never sum of squares.

const u = (x) => `${x >>> 0}u`;
const f = (x) => { const s = Number(x).toPrecision(9); return /[.e]/.test(s) ? s : s + ".0"; };

const FUNCS = `
fn erf_(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }
fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
`;
export function toF16Bits(a) {
  const out = new Uint16Array(Math.ceil(a.length / 8) * 8), fb = new Float32Array(1), ib = new Uint32Array(fb.buffer);
  for (let k = 0; k < a.length; k++) {
    fb[0] = a[k]; const x = ib[0], sg = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
    if (e >= 31) { out[k] = sg | 0x7c00; continue; }
    if (e <= 0) { if (e < -10) { out[k] = sg; continue; } m |= 0x800000; const sh = 14 - e; let v = m >>> sh; if ((m >>> (sh - 1)) & 1 && ((m & ((1 << (sh - 1)) - 1)) || (v & 1))) v++; out[k] = sg | v; continue; }
    let v = (e << 10) | (m >>> 13); if ((m & 0x1000) && ((m & 0xfff) || (v & 1))) v++; out[k] = sg | v;
  }
  return out;
}
let FTZ = true;
export function setFtz(v) { FTZ = v; }

// workgroup statistics: (n, mean, M2) per thread in rn/rm/rq, merged pairwise (Chan et al.)
const statsDecl = (NT) => `
var<workgroup> rn: array<f32, ${NT}>; var<workgroup> rm: array<f32, ${NT}>; var<workgroup> rq: array<f32, ${NT}>;
fn mergeInto(i: u32, nb: f32, mb: f32, qb: f32) {
  let na = rn[i]; let n = na + nb;
  if (nb > 0.0) { let d = mb - rm[i]; rm[i] = rm[i] + d * (nb / n); rq[i] = rq[i] + qb + d * d * (na * (nb / n)); rn[i] = n; }
}
fn reduceStats(li: u32) {
  for (var s = ${u(NT / 2)}; s > 0u; s = s >> 1u) {
    if (li < s) { mergeInto(li, rn[li + s], rm[li + s], rq[li + s]); }
    workgroupBarrier();
  }
}`;
// code that merges P partials (vec4 n, mean, M2, -) of buffer `buf` starting at `base` into (mean, var) variables
const loadStats = (buf, base, P, NT, mv, vv) => `
  rn[li] = 0.0; rm[li] = 0.0; rq[li] = 0.0;
  for (var p = li; p < ${u(P)}; p += ${u(NT)}) { let s = ${buf}[${base} + p]; mergeInto(li, s.x, s.y, s.z); }
  workgroupBarrier();
  reduceStats(li);
  let ${mv} = rm[0]; let ${vv} = rq[0] / rn[0];
  workgroupBarrier();`;
// code: thread-local stats of the listed (value, valid) pairs -> workgroup partial written by thread 0 to buf[idx]
const writeStats = (vals, buf, idx) => {
  let s = `  { var ln = 0.0; var ls = 0.0;\n`;
  for (const [v, ok] of vals) s += `    if (${ok}) { ln += 1.0; ls += ${v}; }\n`;
  s += `    let lm = select(0.0, ls / ln, ln > 0.0); var lq = 0.0;\n`;
  for (const [v, ok] of vals) s += `    if (${ok}) { let d = ${v} - lm; lq += d * d; }\n`;
  s += `    rn[li] = ln; rm[li] = lm; rq[li] = lq;\n  }\n  workgroupBarrier();\n  reduceStats(li);\n  if (li == 0u) { ${buf}[${idx}] = vec4<f32>(rn[0], rm[0], rq[0], 0.0); }\n`;
  return s;
};

// ---------- kernel generators. Each returns { name, code, groups, binds: [{ t: tensor } | { data: Float32Array }], flops } ----------
class Binds {
  constructor(f16) { this.list = []; this.decl = []; this.f16 = f16; }
  ty(t) { return t.dtype === "act" && this.f16 ? "f16" : "f32"; }
  tensor(name, t, rw = false, vec4 = false) { const ty = vec4 ? `vec4<${this.ty(t)}>` : this.ty(t); this.decl.push(`@group(0) @binding(${this.list.length}) var<storage, ${rw ? "read_write" : "read"}> ${name}: array<${ty}>;`); this.list.push({ t }); return this; }
  data(name, arr, type = "f32") { this.decl.push(`@group(0) @binding(${this.list.length}) var<storage, read> ${name}: array<${type}>;`); this.list.push({ data: arr }); return this; }
  header() { return (this.f16 ? "enable f16;\n" : "") + this.decl.join("\n") + "\n" + FUNCS + (this.f16 ? (FTZ ? "fn h16(x: f32) -> f16 { return f16(select(x, 0.0, abs(x) < 6.2e-5)); }\n" : "fn h16(x: f32) -> f16 { return f16(x); }\n") : ""); }
}

// Direct conv over [F][C][T] rows. Output row fo reads input rows fo*sy + ky - py (ky < kh), time taps t + kx*dw - pw.
// W: [ci][tap][Cop] (Cop = blocks * COT). mode: "gelu" | "glu" (block = CH value channels then their CH gate channels) |
// "raw" (f32 out + GroupNorm partials). rowAdd: [Co][Fo] added after the activation (frequency embedding).
export function genConv(o) {
  const { name, x, y, Ci, kh, sy, py, kw, dw, pw, W, bias, mode, rowAdd = null, f16 } = o;
  const COT = o.COT, TN = o.TN || 2, NT = o.NT || 64;
  const taps = kh * kw, Cop = W.length / (Ci * taps), GX = Cop / COT, T = x.T, Fi = x.F, Fo = y.F, Co = y.C, GY = Math.ceil(Fo * T / (NT * TN));
  if (T % TN) throw new Error("htdgpu: T not a multiple of TN");
  const CH = mode === "glu" ? COT / 2 : COT;
  const half = !!(o.half && f16 && x.dtype === "act"), FB = o.FB || 8;
  const b = new Binds(f16).tensor("X", x).data("Wt", half ? toF16Bits(W) : W, half ? "vec4<f16>" : "vec4<f32>").data("Bs", bias);
  if (rowAdd) b.data("RA", rowAdd);
  b.tensor("Y", y, true);
  const span = (TN - 1) + (kw - 1) * dw + 1, C4 = COT / 4;
  let body = "";
  for (let ky = 0; ky < kh; ky++) {
    body += `    { let hi = i32(fo * ${u(sy)}) + ${ky - py}; let ok = hi >= 0 && hi < ${Fi}; let rb = (u32(max(hi, 0)) * ${u(Ci)} + ci) * ${u(T)};\n`;
    for (let p = 0; p < span; p++) body += half
      ? `      let x${p} = vec2<f16>(select(0.0h, X[rb + u32(clamp(ti0 + ${p}, 0, ${T - 1}))], ok && ti0 + ${p} >= 0 && ti0 + ${p} < ${T}));\n`
      : `      let x${p} = select(0.0, f32(X[rb + u32(clamp(ti0 + ${p}, 0, ${T - 1}))]), ok && ti0 + ${p} >= 0 && ti0 + ${p} < ${T});\n`;
    for (let kx = 0; kx < kw; kx++) {
      body += `      { let wb = (ci * ${u(taps)} + ${u(ky * kw + kx)}) * ${u(Cop / 4)} + cb;\n`;
      for (let c4 = 0; c4 < C4; c4++) {
        body += `        let w${c4} = Wt[wb + ${u(c4)}];\n`;
        if (half) for (let p = 0; p < TN; p++) for (let e = 0; e < 2; e++) body += `        h${c4 * 2 + e}_${p} = fma(w${c4}.${e ? "zw" : "xy"}, x${p + kx * dw}, h${c4 * 2 + e}_${p});\n`;
        else for (let e = 0; e < 4; e++) for (let p = 0; p < TN; p++) body += `        a${c4 * 4 + e}_${p} = fma(w${c4}[${e}], x${p + kx * dw}, a${c4 * 4 + e}_${p});\n`;
      }
      body += `      }\n`;
    }
    body += `    }\n`;
  }
  let flush = "";
  if (half) for (let q = 0; q < COT / 2; q++) for (let p = 0; p < TN; p++) flush += `    a${2 * q}_${p} += f32(h${q}_${p}.x); a${2 * q + 1}_${p} += f32(h${q}_${p}.y); h${q}_${p} = vec2<f16>(0.0h);\n`;
  const yt = y.dtype === "act" && f16 ? "h16" : "f32";
  let epi = "";
  const stv = [];
  for (let p = 0; p < TN; p++) for (let c = 0; c < COT; c++) epi += `  let v${c}_${p} = a${c}_${p} + Bs[co0 + ${u(c)}];\n`;
  for (let p = 0; p < TN; p++) {
    epi += `  { let t = t0 + ${u(p)};\n`;
    for (let c = 0; c < CH; c++) {
      const co = `cb0 + ${u(c)}`;
      let val = mode === "gelu" ? `gelu(v${c}_${p})` : mode === "relu" ? `max(v${c}_${p}, 0.0)` : mode === "glu" ? `v${c}_${p} * sigm(v${c + CH}_${p})` : `v${c}_${p}`;
      if (rowAdd) val = `${val} + RA[(${co}) * ${u(Fo)} + fo]`;
      epi += `    if (t < ${u(T)} && ${co} < ${u(Co)}) { Y[(fo * ${u(Co)} + ${co}) * ${u(T)} + t] = ${yt}(${val}); }\n`;
    }
    epi += `  }\n`;
  }
  const statsCode = "";
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let p0 = (wg.y * ${u(NT)} + li) * ${u(TN)}; let fo = min(p0 / ${u(T)}, ${u(Fo - 1)}); let t0 = select(p0 % ${u(T)}, ${u(T)}, p0 >= ${u(Fo * T)});
  let co0 = wg.x * ${u(COT)}; let cb = co0 / 4u; let cb0 = wg.x * ${u(CH)};
  let ti0 = i32(t0) - ${pw};
${Array.from({ length: COT * TN }, (_, q) => `  var a${Math.floor(q / TN)}_${q % TN} = 0.0;`).join("\n")}
${half ? Array.from({ length: COT * TN / 2 }, (_, q) => `  var h${Math.floor(q / TN)}_${q % TN} = vec2<f16>(0.0h);`).join("\n") : ""}
${half ? `  for (var c0 = 0u; c0 < ${u(Ci)}; c0 += ${u(FB)}) {
  for (var ci = c0; ci < min(c0 + ${u(FB)}, ${u(Ci)}); ci++) {
${body}  }
${flush}  }` : `  for (var ci = 0u; ci < ${u(Ci)}; ci++) {
${body}  }`}
${epi}${statsCode}}
`;
  return { name, code, groups: [GX, GY, 1], binds: b.list, flops: 2 * Cop * Ci * taps * Fo * T };
}

// conv weights [Co][Ci][kh][kw] -> [ci][tap][Cop]; glu: blocks of COT = CH value channels (c) then CH gate channels (C + c)
export function packConv(w, Co, Ci, taps, COT, glu) {
  const C = glu ? Co / 2 : Co, CH = glu ? COT / 2 : COT, blocks = Math.ceil(C / CH), Cop = blocks * COT;
  const W = new Float32Array(Ci * taps * Cop), B = (bias) => { const o = new Float32Array(Cop); for (let s = 0; s < Cop; s++) { const src = srcOf(s); if (src >= 0) o[s] = bias[src]; } return o; };
  const srcOf = (s) => { const bl = Math.floor(s / COT), k = s % COT; if (!glu) return s < Co ? s : -1; const c = bl * CH + (k % CH); if (c >= C) return -1; return k < CH ? c : C + c; };
  for (let s = 0; s < Cop; s++) { const o = srcOf(s); if (o < 0) continue; for (let ci = 0; ci < Ci; ci++) for (let t = 0; t < taps; t++) W[(ci * taps + t) * Cop + s] = w[(o * Ci + ci) * taps + t]; }
  return { W, B, Cop };
}

// ConvTranspose (8,1) stride 4 along F, cropped by 2 rows: output row fo takes input rows q = (fo+2)/4 (tap r = (fo+2)%4)
// and q-1 (tap r+4). W: [k][ci][Cop]. mode "gelu_add": y = gelu(v) + skip; "final": out[t][co][fo] = (v * std + mean) * 64.
function genConvT(o) {
  const { name, x, y, Ci, Co, W, bias, mode, skip = null, stats = null, out = null, f16, outScale = 64 } = o;
  const COT = o.COT, TN = o.TN || 2, NT = o.NT || 64;
  const Cop = W.length / (8 * Ci), GX = Cop / COT, T = x.T, Fi = x.F, Fo = 4 * Fi, GY = Math.ceil(T / (NT * TN)), C4 = COT / 4;
  const b = new Binds(f16).tensor("X", x).data("Wt", W, "vec4<f32>").data("Bs", bias);
  if (mode === "gelu_add") b.tensor("SK", skip).tensor("Y", y, true);
  else b.tensor("ST", stats, false, true).tensor("OUT", out, true);
  let body = "";
  for (const [qq, kk, guard] of [["q", "r", `q < ${u(Fi)}`], ["q - 1u", "r + 4u", "q >= 1u"]]) {
    body += `    if (${guard}) { let rb = ((${qq}) * ${u(Ci)} + ci) * ${u(T)};\n`;
    for (let p = 0; p < TN; p++) body += `      let x${p} = f32(X[rb + min(t0 + ${u(p)}, ${u(T - 1)})]);\n`;
    body += `      let wb = ((${kk}) * ${u(Ci)} + ci) * ${u(Cop / 4)} + cb;\n`;
    for (let c4 = 0; c4 < C4; c4++) {
      body += `      let w${c4} = Wt[wb + ${u(c4)}];\n`;
      for (let e = 0; e < 4; e++) for (let p = 0; p < TN; p++) body += `      a${c4 * 4 + e}_${p} = fma(w${c4}[${e}], x${p}, a${c4 * 4 + e}_${p});\n`;
    }
    body += `    }\n`;
  }
  const yt = y && y.dtype === "act" && f16 ? "h16" : "f32";
  let epi = mode === "final" ? `  let st = ST[0]; let sd = st.z; let mu = st.x;\n` : "";
  for (let p = 0; p < TN; p++) for (let c = 0; c < COT; c++) {
    const co = `co0 + ${u(c)}`, t = `t0 + ${u(p)}`;
    epi += `  if (${t} < ${u(T)} && ${co} < ${u(Co)}) { let v = a${c}_${p} + Bs[${co}]; `;
    if (mode === "gelu_add") { const idx = `(fo * ${u(Co)} + ${co}) * ${u(T)} + ${t}`; epi += `Y[${idx}] = ${yt}(gelu(v) + f32(SK[${idx}])); }\n`; }
    else epi += `OUT[((${t}) * ${u(Co)} + ${co}) * ${u(Fo)} + fo] = (v * sd + mu) * ${f(outScale)}; }\n`;
  }
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let fo = wg.z; let q = (fo + 2u) / 4u; let r = (fo + 2u) % 4u;
  let t0 = (wg.y * ${u(NT)} + li) * ${u(TN)}; let co0 = wg.x * ${u(COT)}; let cb = co0 / 4u;
${Array.from({ length: COT * TN }, (_, q) => `  var a${Math.floor(q / TN)}_${q % TN} = 0.0;`).join("\n")}
  for (var ci = 0u; ci < ${u(Ci)}; ci++) {
${body}  }
${epi}}
`;
  return { name, code, groups: [GX, GY, Fo], binds: b.list, flops: 2 * Co * Ci * 2 * Fo * T };
}

// Last ConvTranspose (C -> 4 channels) writing frame-major f32 output: tiled by input-pair (q, t) with 64 threads
// coalesced along t (reading X[q] and X[q-1] ONCE for all 4 output rows fo = 4*q - 2 + r, uniform weights).
function genConvTFinal(o) {
  const { name, x, Ci, Co, w, bias, stats, out, f16, outScale = 64 } = o, NT = 64;
  if (Co !== 4) throw new Error("htdgpu: final ConvT expects 4 channels");
  const T = x.T, Fi = x.F, Fo = 4 * Fi;
  // W layout: [8][Ci][4] as vec4<f32> (or vec4<f16> when half)
  const W = new Float32Array(8 * Ci * 4);
  for (let k = 0; k < 8; k++) for (let ci = 0; ci < Ci; ci++) for (let co = 0; co < 4; co++) W[(k * Ci + ci) * 4 + co] = w[(ci * Co + co) * 8 + k];
  const B4 = new Float32Array(4); B4.set(bias);
  const b = new Binds(f16).tensor("X", x).data("Wt", W, "vec4<f32>").data("Bs", B4, "vec4<f32>").tensor("ST", stats, false, true).tensor("OUT", out, true);
  // Each workgroup handles one q in [0, Fi] (producing up to 4 output rows fo = 4*q - 2 + r, r in 0..3) and 64 consecutive t's
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let q = wg.y;
  let t = wg.x * ${u(NT)} + li;
  if (t >= ${u(T)}) { return; }
  let b0 = Bs[0];
  var a0 = b0; var a1 = b0; var a2 = b0; var a3 = b0;
  let hasQ = q < ${u(Fi)};
  let hasQm1 = q >= 1u;
  if (hasQ) {
    let xb = q * ${u(Ci * T)} + t;
    for (var ci = 0u; ci < ${u(Ci)}; ci++) {
      let xv = vec4<f32>(f32(X[xb + ci * ${u(T)}]));
      a0 = fma(Wt[ci], xv, a0);
      a1 = fma(Wt[${u(Ci)} + ci], xv, a1);
      a2 = fma(Wt[${u(2 * Ci)} + ci], xv, a2);
      a3 = fma(Wt[${u(3 * Ci)} + ci], xv, a3);
    }
  }
  if (hasQm1) {
    let xb = (q - 1u) * ${u(Ci * T)} + t;
    for (var ci = 0u; ci < ${u(Ci)}; ci++) {
      let xv = vec4<f32>(f32(X[xb + ci * ${u(T)}]));
      a0 = fma(Wt[${u(4 * Ci)} + ci], xv, a0);
      a1 = fma(Wt[${u(5 * Ci)} + ci], xv, a1);
      a2 = fma(Wt[${u(6 * Ci)} + ci], xv, a2);
      a3 = fma(Wt[${u(7 * Ci)} + ci], xv, a3);
    }
  }
  let st = ST[0];
  let sd = st.z; let mu = st.x;
  let fBase = i32(q * 4u) - 2;
  let ob = t * ${u(4 * Fo)};
  if (fBase >= 0 && fBase < ${Fo}) { let v = (a0 * sd + mu) * ${f(outScale)}; let fo = u32(fBase); OUT[ob + fo] = v.x; OUT[ob + ${u(Fo)} + fo] = v.y; OUT[ob + ${u(2 * Fo)} + fo] = v.z; OUT[ob + ${u(3 * Fo)} + fo] = v.w; }
  if (fBase + 1 >= 0 && fBase + 1 < ${Fo}) { let v = (a1 * sd + mu) * ${f(outScale)}; let fo = u32(fBase + 1); OUT[ob + fo] = v.x; OUT[ob + ${u(Fo)} + fo] = v.y; OUT[ob + ${u(2 * Fo)} + fo] = v.z; OUT[ob + ${u(3 * Fo)} + fo] = v.w; }
  if (fBase + 2 >= 0 && fBase + 2 < ${Fo}) { let v = (a2 * sd + mu) * ${f(outScale)}; let fo = u32(fBase + 2); OUT[ob + fo] = v.x; OUT[ob + ${u(Fo)} + fo] = v.y; OUT[ob + ${u(2 * Fo)} + fo] = v.z; OUT[ob + ${u(3 * Fo)} + fo] = v.w; }
  if (fBase + 3 >= 0 && fBase + 3 < ${Fo}) { let v = (a3 * sd + mu) * ${f(outScale)}; let fo = u32(fBase + 3); OUT[ob + fo] = v.x; OUT[ob + ${u(Fo)} + fo] = v.y; OUT[ob + ${u(2 * Fo)} + fo] = v.z; OUT[ob + ${u(3 * Fo)} + fo] = v.w; }
}
`;
  return { name, code, groups: [Math.ceil(T / NT), Fi + 1, 1], binds: b.list, flops: 2 * Co * Ci * 2 * Fo * T };
}
function packConvT(w, Ci, Co, COT) {             // [Ci][Co][8][1] -> [k][ci][Cop]
  const Cop = Math.ceil(Co / COT) * COT, W = new Float32Array(8 * Ci * Cop);
  for (let k = 0; k < 8; k++) for (let ci = 0; ci < Ci; ci++) for (let co = 0; co < Co; co++) W[(k * Ci + ci) * Cop + co] = w[(ci * Co + co) * 8 + k];
  return { W, Cop };
}

// DConv second half. phase "stats": z = W2 gelu(GN1(h)) + b2 for all 2C channels, GroupNorm partials only.
// phase "apply": recompute z for value/gate pairs, GN2, GLU, x += scale * glu (in place). One thread per time step.
function genDconv2(o) {
  const { name, x, h, ps1, P1, ps2, P2, l, phase, f16 } = o;
  const NT = 64, T = x.T, F = x.F, C = l.C, Hd = l.Hd, GY = Math.ceil(T / NT);
  const COT = phase === "stats" ? 16 : 16, CH = 8;
  const blocks = phase === "stats" ? Math.ceil(2 * C / COT) : Math.ceil(C / CH), Cop = blocks * COT;
  // weights [j][Cop] + per-slot bias / gamma2 / beta2 (+ scale per value channel)
  const srcOf = (s) => { const bl = Math.floor(s / COT), k = s % COT; if (phase === "stats") return s < 2 * C ? s : -1; const c = bl * CH + (k % CH); if (c >= C) return -1; return k < CH ? c : C + c; };
  const W = new Float32Array(Hd * Cop), P = new Float32Array(4 * Cop);
  for (let s = 0; s < Cop; s++) { const src = srcOf(s); if (src < 0) continue; for (let j = 0; j < Hd; j++) W[j * Cop + s] = l.w2[src * Hd + j]; P[s] = l.b2[src]; P[Cop + s] = l.n2.gamma[src]; P[2 * Cop + s] = l.n2.beta[src]; P[3 * Cop + s] = src < C ? l.scale[src] : 0; }
  const G1 = new Float32Array(2 * Hd); G1.set(l.n1.gamma); G1.set(l.n1.beta, Hd);
  const b = new Binds(f16).tensor("H", h).tensor("PS1", ps1, false, true).data("Wt", W, "vec4<f32>").data("Pp", P).data("G1", G1);
  if (phase === "stats") b.tensor("PS2", ps2, true, true); else b.tensor("PS2", ps2, false, true).tensor("X", x, true);
  const xt = x.dtype === "act" && f16 ? "h16" : "f32";
  let comp = "";
  for (let c4 = 0; c4 < COT / 4; c4++) {
    comp += `      let w${c4} = Wt[j * ${u(Cop / 4)} + cb + ${u(c4)}];\n`;
    for (let e = 0; e < 4; e++) comp += `      a${c4 * 4 + e} = fma(w${c4}[${e}], hv, a${c4 * 4 + e});\n`;
  }
  let epi = "";
  if (phase === "stats") {
    const vals = [];
    for (let c = 0; c < COT; c++) { epi += `  let v${c} = a${c} + Pp[co0 + ${u(c)}];\n`; vals.push([`v${c}`, `t < ${u(T)} && co0 + ${u(c)} < ${u(2 * C)}`]); }
    epi += writeStats(vals, "PS2", `f * ${u(blocks * GY)} + wg.y * ${u(blocks)} + wg.x`);
  } else {
    epi += loadStats("PS2", `f * ${u(P2)}`, P2, NT, "m2", "var2");
    epi += `  let rs2 = inverseSqrt(var2 + ${f(l.n2.eps)});\n`;
    for (let c = 0; c < CH; c++) {
      const sa = `co0 + ${u(c)}`, sg = `co0 + ${u(c + CH)}`, cc = `wg.x * ${u(CH)} + ${u(c)}`;
      epi += `  if (t < ${u(T)} && ${cc} < ${u(C)}) {
    let za = (a${c} + Pp[${sa}] - m2) * rs2 * Pp[${u(Cop)} + ${sa}] + Pp[${u(2 * Cop)} + ${sa}];
    let zg = (a${c + CH} + Pp[${sg}] - m2) * rs2 * Pp[${u(Cop)} + ${sg}] + Pp[${u(2 * Cop)} + ${sg}];
    let idx = (f * ${u(C)} + ${cc}) * ${u(T)} + t;
    X[idx] = ${xt}(f32(X[idx]) + Pp[${u(3 * Cop)} + ${sa}] * za * sigm(zg));
  }\n`;
    }
  }
  const code = `${b.header()}${statsDecl(NT)}
var<workgroup> hn: array<f32, ${Hd * NT}>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let f = wg.z; let t = wg.y * ${u(NT)} + li; let co0 = wg.x * ${u(COT)}; let cb = co0 / 4u;
${loadStats("PS1", `f * ${u(P1)}`, P1, NT, "m1", "var1")}
  let rs1 = inverseSqrt(var1 + ${f(l.n1.eps)});
  for (var i = li; i < ${u(Hd * NT)}; i += ${u(NT)}) {
    let j = i / ${u(NT)}; let tt = wg.y * ${u(NT)} + i % ${u(NT)};
    let v = f32(H[(f * ${u(Hd)} + j) * ${u(T)} + min(tt, ${u(T - 1)})]);
    hn[i] = gelu((v - m1) * rs1 * G1[j] + G1[${u(Hd)} + j]);
  }
  workgroupBarrier();
${Array.from({ length: COT }, (_, c) => `  var a${c} = 0.0;`).join("\n")}
  for (var j = 0u; j < ${u(Hd)}; j++) {
    let hv = hn[j * ${u(NT)} + li];
${comp}  }
${epi}}
`;
  return { name, code, groups: [blocks, GY, F], binds: b.list, flops: 2 * Cop * Hd * F * T, partials: blocks * GY };
}


// DConv, second half, as two kernels. (1) one workgroup per row: GroupNorm-1 statistics of h (two passes), hn = GELU(GN1(h))
// written as [F][T][Hd4], then GroupNorm-2 statistics of z = W2 hn + b2 over all 2C channels and T (two passes, z recomputed,
// never stored) -> RS[f] = (mean2, rstd2). (2) apply: z for value/gate pairs, GN2, GLU, x += scale * glu in place.
export function genDconvRow(o) {
  // GroupNorm-2 statistics without computing z: with mu = mean_t hn and S = cov_t(hn) (population), channel o has
  // mean_o = w_o.mu + b_o and var_t(z_o) = w_o' S w_o, so mean2 = avg_o mean_o, var2 = avg_o var_t(z_o) + var_o(mean_o).
  // S is accumulated from centered hn staged TC frames at a time in workgroup memory.
  const { name, h, hn, rs, l, T, F } = o, sk = o.skip || {}, NT = 256, Hd = l.Hd, Hd4 = Math.ceil(Hd / 4) * 4, C2 = 2 * l.C, Q = Hd4 / 4, NP = Hd * (Hd + 1) / 2;
  const TC = Math.max(4, Math.min(64, Math.floor(1024 / Hd))), NPT = Math.ceil(NP / NT);
  if (4 * (NT + Hd + TC * Hd + Hd * Hd) > 16384) throw new Error("htdgpu: DConv hidden size too large for workgroup memory");
  const W = new Float32Array(C2 * Hd); for (let c = 0; c < C2; c++) for (let j = 0; j < Hd; j++) W[c * Hd + j] = l.w2[c * Hd + j];
  const G1 = new Float32Array(2 * Hd); G1.set(l.n1.gamma); G1.set(l.n1.beta, Hd);
  const PI = new Uint32Array(2 * NPT * NT); { let k = 0; for (let i = 0; i < Hd; i++) for (let j = i; j < Hd; j++) { PI[2 * k] = i; PI[2 * k + 1] = j; k++; } for (; k < NPT * NT; k++) { PI[2 * k] = 0; PI[2 * k + 1] = 0; } }
  const b = new Binds(false).tensor("H", h).data("W2", W).data("B2", l.b2).data("G1", G1).data("PI", PI, "u32").tensor("HN", hn, true, true).tensor("RS", rs, true, true);
  const red = (v, out) => `  red[li] = ${v}; workgroupBarrier();
  for (var q = ${u(NT / 2)}; q > 0u; q = q >> 1u) { if (li < q) { red[li] += red[li + q]; } workgroupBarrier(); }
  let ${out} = red[0]; workgroupBarrier();
`;
  let pairs = "", acc = "", wr = "";
  for (let k = 0; k < NPT; k++) {
    pairs += `  let pi${k} = PI[2u * (li + ${u(k * NT)})]; let pj${k} = PI[2u * (li + ${u(k * NT)}) + 1u]; var c${k} = 0.0;\n`;
    acc += `      c${k} += sh[tt * ${u(Hd)} + pi${k}] * sh[tt * ${u(Hd)} + pj${k}];\n`;
    wr += `  if (li + ${u(k * NT)} < ${u(NP)}) { cv[pi${k} * ${u(Hd)} + pj${k}] = c${k} / ${f(T)}; cv[pj${k} * ${u(Hd)} + pi${k}] = c${k} / ${f(T)}; }\n`;
  }
  const code = `${b.header()}
var<workgroup> red: array<f32, ${NT}>;
var<workgroup> mu: array<f32, ${Hd}>;
var<workgroup> sh: array<f32, ${TC * Hd}>;
var<workgroup> cv: array<f32, ${Hd * Hd}>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let f = wg.x; let hb = f * ${u(Hd * T)};
${sk.gn1stats ? `  let m1 = 0.0; let sq1 = 0.0;\n` : `  var s1 = 0.0;
  for (var i = li; i < ${u(Hd * T)}; i += ${u(NT)}) { s1 += H[hb + i]; }
${red("s1", "sum1")}  let m1 = sum1 / ${f(Hd * T)};
  var q1 = 0.0;
  for (var i = li; i < ${u(Hd * T)}; i += ${u(NT)}) { let d = H[hb + i] - m1; q1 += d * d; }
${red("q1", "sq1")}`}  let r1 = inverseSqrt(sq1 / ${f(Hd * T)} + ${f(l.n1.eps)});
  for (var t = li; t < ${u(T)}; t += ${u(NT)}) {
    for (var jq = 0u; jq < ${u(Q)}; jq++) {
      var v = vec4<f32>(0.0);
      for (var e = 0u; e < 4u; e++) { let j = jq * 4u + e; if (j < ${u(Hd)}) { v[e] = ${sk.gelu ? "" : "gelu"}(${sk.gn1apply ? `H[hb + j * ${u(T)} + t]` : `(H[hb + j * ${u(T)} + t] - m1) * r1 * G1[j] + G1[${u(Hd)} + j]`}); } }
      HN[(f * ${u(T)} + t) * ${u(Q)} + jq] = v;
    }
  }
${sk.gn2stats ? `  if (li == 0u) { RS[f] = vec4<f32>(0.0, 1.0, 0.0, 0.0); }` : `  storageBarrier(); workgroupBarrier();
  for (var j = li; j < ${u(Hd)}; j += ${u(NT)}) { var sm = 0.0; for (var t = 0u; t < ${u(T)}; t++) { sm += HN[(f * ${u(T)} + t) * ${u(Q)} + j / 4u][j % 4u]; } mu[j] = sm / ${f(T)}; }
  workgroupBarrier();
${pairs}  for (var t0 = 0u; t0 < ${u(T)}; t0 += ${u(TC)}) {
    for (var i = li; i < ${u(TC * Hd)}; i += ${u(NT)}) {
      let tt = i / ${u(Hd)}; let j = i % ${u(Hd)}; let t = t0 + tt;
      sh[i] = select(0.0, HN[(f * ${u(T)} + min(t, ${u(T - 1)})) * ${u(Q)} + j / 4u][j % 4u] - mu[j], t < ${u(T)});
    }
    workgroupBarrier();
    for (var tt = 0u; tt < ${u(TC)}; tt++) {
${acc}    }
    workgroupBarrier();
  }
${wr}  workgroupBarrier();
  var sm = 0.0; var sv = 0.0;
  for (var c = li; c < ${u(C2)}; c += ${u(NT)}) {
    var m = B2[c]; var v = 0.0;
    for (var i = 0u; i < ${u(Hd)}; i++) {
      let wi = W2[c * ${u(Hd)} + i]; m += wi * mu[i];
      var r = 0.0; for (var j = 0u; j < ${u(Hd)}; j++) { r += cv[i * ${u(Hd)} + j] * W2[c * ${u(Hd)} + j]; }
      v += wi * r;
    }
    sm += m; sv += v;
  }
${red("sm", "msum")}  let m2 = msum / ${f(C2)};
${red("sv", "vsum")}  var dv = 0.0;
  for (var c = li; c < ${u(C2)}; c += ${u(NT)}) { var m = B2[c]; for (var i = 0u; i < ${u(Hd)}; i++) { m += W2[c * ${u(Hd)} + i] * mu[i]; } let d = m - m2; dv += d * d; }
${red("dv", "dsum")}  if (li == 0u) { RS[f] = vec4<f32>(m2, inverseSqrt(vsum / ${f(C2)} + dsum / ${f(C2)} + ${f(l.n2.eps)}), 0.0, 0.0); }`}
}
`;
  return { name, code, groups: [F, 1, 1], binds: b.list, flops: 2 * (NP * T + C2 * Hd * Hd) * F };
}

// genDconvRow for small hidden sizes (Hd <= 12): each thread computes hn for its frames in registers and accumulates the
// row's sums of hn and hn_i hn_j (raw moments, f32) on the fly; one column reduction through workgroup memory.
export function genDconvRowSmall(o) {
  const { name, h, hn, rs, l, T, F } = o, Hd = l.Hd, Hd4 = Math.ceil(Hd / 4) * 4, C2 = 2 * l.C, Q = Hd4 / 4;
  const pairs = []; for (let i = 0; i < Hd; i++) for (let j = i; j < Hd; j++) pairs.push([i, j]);
  const NC = Hd + pairs.length;
  let NT = 64; while (NT > 32 && NT * NC * 4 > 12288) NT /= 2;
  if (NT * NC * 4 > 12288) return null;
  const W = new Float32Array(C2 * Hd); for (let c = 0; c < C2; c++) for (let j = 0; j < Hd; j++) W[c * Hd + j] = l.w2[c * Hd + j];
  const G1 = new Float32Array(2 * Hd); G1.set(l.n1.gamma); G1.set(l.n1.beta, Hd);
  const b = new Binds(false).tensor("H", h).data("W2", W).data("B2", l.b2).data("G1", G1).tensor("HN", hn, true, true).tensor("RS", rs, true, true);
  const red = (v, out) => `  red[li] = ${v}; workgroupBarrier();
  for (var q = ${u(NT / 2)}; q > 0u; q = q >> 1u) { if (li < q) { red[li] += red[li + q]; } workgroupBarrier(); }
  let ${out} = red[0]; workgroupBarrier();
`;
  const R = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join("");
  const code = `${b.header()}
var<workgroup> red: array<f32, ${NT}>;
var<workgroup> cols: array<f32, ${NT * NC}>;
var<workgroup> mom: array<f32, ${NC}>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let f = wg.x; let hb = f * ${u(Hd * T)};
  var s1 = 0.0;
  for (var i = li; i < ${u(Hd * T)}; i += ${u(NT)}) { s1 += H[hb + i]; }
${red("s1", "sum1")}  let m1 = sum1 / ${f(Hd * T)};
  var q1 = 0.0;
  for (var i = li; i < ${u(Hd * T)}; i += ${u(NT)}) { let d = H[hb + i] - m1; q1 += d * d; }
${red("q1", "sq1")}  let r1 = inverseSqrt(sq1 / ${f(Hd * T)} + ${f(l.n1.eps)});
${R(NC, (k) => `  var a${k} = 0.0;\n`)}  for (var t = li; t < ${u(T)}; t += ${u(NT)}) {
${R(Hd, (j) => `    let v${j} = gelu((H[hb + ${u(j * T)} + t] - m1) * r1 * G1[${u(j)}] + G1[${u(Hd + j)}]);\n`)}${R(Q, (q) => `    HN[(f * ${u(T)} + t) * ${u(Q)} + ${u(q)}] = vec4<f32>(${[0, 1, 2, 3].map((e) => (4 * q + e < Hd ? `v${4 * q + e}` : "0.0")).join(", ")});\n`)}${R(Hd, (j) => `    a${j} += v${j};\n`)}${pairs.map(([i, j], k) => `    a${Hd + k} += v${i} * v${j};\n`).join("")}  }
${R(NC, (k) => `  cols[${u(k)} * ${u(NT)} + li] = a${k};\n`)}  workgroupBarrier();
  for (var k = li; k < ${u(NC)}; k += ${u(NT)}) { var sm = 0.0; for (var i = 0u; i < ${u(NT)}; i++) { sm += cols[k * ${u(NT)} + i]; } mom[k] = sm / ${f(T)}; }
  workgroupBarrier();
  var sm = 0.0; var sv = 0.0;
  for (var c = li; c < ${u(C2)}; c += ${u(NT)}) {
    var m = B2[c]; var v = 0.0;
${R(Hd, (i) => `    m += W2[c * ${u(Hd)} + ${u(i)}] * mom[${u(i)}];\n`)}${pairs.map(([i, j], k) => `    v += ${i === j ? "1.0" : "2.0"} * W2[c * ${u(Hd)} + ${u(i)}] * W2[c * ${u(Hd)} + ${u(j)}] * (mom[${u(Hd + k)}] - mom[${u(i)}] * mom[${u(j)}]);\n`).join("")}    sm += m; sv += v;
  }
${red("sm", "msum")}  let m2 = msum / ${f(C2)};
${red("sv", "vsum")}  var dv = 0.0;
  for (var c = li; c < ${u(C2)}; c += ${u(NT)}) { var m = B2[c];${R(Hd, (i) => ` m += W2[c * ${u(Hd)} + ${u(i)}] * mom[${u(i)}];`)} let d = m - m2; dv += d * d; }
${red("dv", "dsum")}  if (li == 0u) { RS[f] = vec4<f32>(m2, inverseSqrt(max(vsum, 0.0) / ${f(C2)} + dsum / ${f(C2)} + ${f(l.n2.eps)}), 0.0, 0.0); }
}
`;
  return { name, code, groups: [F, 1, 1], binds: b.list, flops: 2 * (pairs.length * T + C2 * Hd * Hd) * F };
}

export function genDconvApply(o) {
  const { name, x, hn, rs, l, T, F, f16 } = o, sk = o.skip || {}, NT = 64, CH = 8, Hd = l.Hd, Hd4 = Math.ceil(Hd / 4) * 4, Q = Hd4 / 4, C = l.C;
  const blocks = Math.ceil(C / CH);
  // per block: CH value rows then CH gate rows of W2 (Hd4 each), with b2/g2/beta2 per slot and scale per value slot
  const W = new Float32Array(blocks * 2 * CH * Hd4), P = new Float32Array(blocks * 2 * CH * 4);
  for (let bl = 0; bl < blocks; bl++) for (let k = 0; k < 2 * CH; k++) {
    const c = bl * CH + (k % CH); if (c >= C) continue;
    const src = k < CH ? c : C + c, slot = bl * 2 * CH + k;
    for (let j = 0; j < Hd; j++) W[slot * Hd4 + j] = l.w2[src * Hd + j];
    P[slot * 4] = l.b2[src]; P[slot * 4 + 1] = l.n2.gamma[src]; P[slot * 4 + 2] = l.n2.beta[src]; P[slot * 4 + 3] = k < CH ? l.scale[c] : 0;
  }
  const b = new Binds(f16).tensor("HN", hn, false, true).tensor("RS", rs, false, true).data("W2", W, "vec4<f32>").data("Pp", P, "vec4<f32>").tensor("X", x, true);
  const xt = x.dtype === "act" && f16 ? "h16" : "f32";
  let body = "";
  const zOf = (k) => `${Array.from({ length: Q }, (_, i) => `dot(W2[(s0 + ${u(k)}) * ${u(Q)} + ${u(i)}], h${i})`).join(" + ")}`;
  for (let c = 0; c < CH; c++) {
    body += `  { let c = wg.x * ${u(CH)} + ${u(c)};
    if (c < ${u(C)}) {
      let pa = Pp[s0 + ${u(c)}]; let pg = Pp[s0 + ${u(c + CH)}];
      let ra = ${sk.conv2 ? "h0.x" : `(${zOf(c)})`} + pa.x; let rg = ${sk.conv2 ? "h0.y" : `(${zOf(c + CH)})`} + pg.x;
      let za = ${sk.gn2apply ? "ra" : "(ra - st.x) * st.y * pa.y + pa.z"};
      let zg = ${sk.gn2apply ? "rg" : "(rg - st.x) * st.y * pg.y + pg.z"};
      let idx = (f * ${u(C)} + c) * ${u(T)} + t;
      X[idx] = ${xt}(f32(X[idx]) + pa.w * ${sk.glu ? "za" : "za * sigm(zg)"});
    } }
`;
  }
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let f = wg.z; let t = wg.y * ${u(NT)} + li;
  if (t >= ${u(T)}) { return; }
  let st = RS[f]; let s0 = wg.x * ${u(2 * CH)};
${Array.from({ length: Q }, (_, i) => `  let h${i} = HN[(f * ${u(T)} + t) * ${u(Q)} + ${u(i)}];`).join("\n")}
${body}}
`;
  return { name, code, groups: [blocks, Math.ceil(T / NT), F], binds: b.list, flops: 2 * 2 * C * Hd * F * T };
}


// Winograd F(2x2, 3x3) for a 3x3 pad-1 conv C -> 2C + GLU, in three kernels (used where rows are few and channels many):
// V[xi][c][tile] = B^T d B (input transform), M[xi][o][tile] = sum_c U[xi][c][o] V[xi][c][tile] (16 batched direct
// GEMMs, weights at uniform addresses), Y = GLU(A^T M A + bias) (output transform).
function genWinoIn(o) {
  const { name, x, v, f16 } = o, NT = 64, F = x.F, C = x.C, T = x.T, tw = T / 2, NTl = Math.ceil(F / 2) * tw, n = C * NTl;
  const b = new Binds(f16).tensor("X", x).tensor("V", v, true);
  const vt = v.dtype === "act" && f16 ? "h16" : "f32";
  let ld = "";
  for (let r = 0; r < 4; r++) for (let q = 0; q < 4; q++) ld += `  let d${r}${q} = xv(i32(2u * tf) - 1 + ${r}, i32(2u * tt) - 1 + ${q}, c);\n`;
  const e = [];
  for (let q = 0; q < 4; q++) e.push(`  let e0${q} = d0${q} - d2${q}; let e1${q} = d1${q} + d2${q}; let e2${q} = d2${q} - d1${q}; let e3${q} = d1${q} - d3${q};`);
  let out = "";
  for (let r = 0; r < 4; r++) {
    const vv = [`e${r}0 - e${r}2`, `e${r}1 + e${r}2`, `e${r}2 - e${r}1`, `e${r}1 - e${r}3`];
    for (let q = 0; q < 4; q++) out += `  V[(${u(r * 4 + q)} * ${u(C)} + c) * ${u(NTl)} + tile] = ${vt}(${vv[q]});\n`;
  }
  const code = `${b.header()}
fn xv(f: i32, t: i32, c: u32) -> f32 {
  if (f < 0 || f >= ${F} || t < 0 || t >= ${T}) { return 0.0; }
  return f32(X[(u32(f) * ${u(C)} + c) * ${u(T)} + u32(t)]);
}
@compute @workgroup_size(${NT})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * ${u(NT * 1024)};
  if (i >= ${u(n)}) { return; }
  let tile = i % ${u(NTl)}; let c = i / ${u(NTl)};
  let tf = tile / ${u(tw)}; let tt = tile % ${u(tw)};
${ld}${e.join("\n")}
${out}}
`;
  const g = Math.ceil(n / NT);
  return { name, code, groups: [Math.min(g, 1024), Math.ceil(g / 1024), 1], binds: b.list, flops: 0 };
}
function genWinoGemm(o) {
  const { name, v, mm, U, Cin, Cout, NTl, f16 } = o, COT = 16, TN = 2, NT = 64, C4 = COT / 4, FB = 8;
  const half = !!(HALF3 && f16 && v.dtype === "act");
  const Cop = U.length / (16 * Cin), GX = Cop / COT, GY = Math.ceil(NTl / (NT * TN));
  const b = new Binds(f16).tensor("V", v).data("Wt", half ? toF16Bits(U) : U, half ? "vec4<f16>" : "vec4<f32>").tensor("M", mm, true);
  let body = "";
  for (let p = 0; p < TN; p++) body += half ? `    let x${p} = vec2<f16>(V[(xi * ${u(Cin)} + ci) * ${u(NTl)} + min(t0 + ${u(p)}, ${u(NTl - 1)})]);\n`
    : `    let x${p} = f32(V[(xi * ${u(Cin)} + ci) * ${u(NTl)} + min(t0 + ${u(p)}, ${u(NTl - 1)})]);\n`;
  body += `    let wb = (xi * ${u(Cin)} + ci) * ${u(Cop / 4)} + cb;\n`;
  for (let c4 = 0; c4 < C4; c4++) {
    body += `    let w${c4} = Wt[wb + ${u(c4)}];\n`;
    if (half) for (let p = 0; p < TN; p++) for (let e = 0; e < 2; e++) body += `    h${c4 * 2 + e}_${p} = fma(w${c4}.${e ? "zw" : "xy"}, x${p}, h${c4 * 2 + e}_${p});\n`;
    else for (let e = 0; e < 4; e++) for (let p = 0; p < TN; p++) body += `    a${c4 * 4 + e}_${p} = fma(w${c4}[${e}], x${p}, a${c4 * 4 + e}_${p});\n`;
  }
  let flush = "";
  if (half) for (let q = 0; q < COT / 2; q++) for (let p = 0; p < TN; p++) flush += `    a${2 * q}_${p} += f32(h${q}_${p}.x); a${2 * q + 1}_${p} += f32(h${q}_${p}.y); h${q}_${p} = vec2<f16>(0.0h);\n`;
  let st = "";
  for (let c = 0; c < COT; c++) for (let p = 0; p < TN; p++) st += `  if (co0 + ${u(c)} < ${u(Cout)} && t0 + ${u(p)} < ${u(NTl)}) { M[(xi * ${u(Cout)} + co0 + ${u(c)}) * ${u(NTl)} + t0 + ${u(p)}] = a${c}_${p}; }\n`;
  const loop = half ? `  for (var c0 = 0u; c0 < ${u(Cin)}; c0 += ${u(FB)}) {
  for (var ci = c0; ci < min(c0 + ${u(FB)}, ${u(Cin)}); ci++) {
${body}  }
${flush}  }` : `  for (var ci = 0u; ci < ${u(Cin)}; ci++) {
${body}  }`;
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let xi = wg.z; let t0 = (wg.y * ${u(NT)} + li) * ${u(TN)}; let co0 = wg.x * ${u(COT)}; let cb = co0 / 4u;
${Array.from({ length: COT * TN }, (_, q) => `  var a${Math.floor(q / TN)}_${q % TN} = 0.0;`).join("\n")}
${half ? Array.from({ length: COT * TN / 2 }, (_, q) => `  var h${Math.floor(q / TN)}_${q % TN} = vec2<f16>(0.0h);`).join("\n") : ""}
${loop}
${st}}
`;
  return { name, code, groups: [GX, GY, 16], binds: b.list, flops: 2 * 16 * Cop * Cin * NTl };
}
function genWinoOut(o) {
  const { name, mm, y, bias, C, f16 } = o, NT = 64, F = y.F, T = y.T, tw = T / 2, NTl = Math.ceil(F / 2) * tw, n = C * NTl;
  const b = new Binds(f16).tensor("M", mm).data("Bs", bias).tensor("Y", y, true);
  const yt = y.dtype === "act" && f16 ? "h16" : "f32";
  const tr = (base, pre) => {
    let s = "";
    for (let k = 0; k < 16; k++) s += `  let ${pre}${k} = M[(${u(k)} * ${u(2 * C)} + ${base}) * ${u(NTl)} + tile];\n`;
    s += `  let ${pre}r00 = ${pre}0 + ${pre}4 + ${pre}8; let ${pre}r01 = ${pre}1 + ${pre}5 + ${pre}9; let ${pre}r02 = ${pre}2 + ${pre}6 + ${pre}10; let ${pre}r03 = ${pre}3 + ${pre}7 + ${pre}11;
  let ${pre}r10 = ${pre}4 - ${pre}8 - ${pre}12; let ${pre}r11 = ${pre}5 - ${pre}9 - ${pre}13; let ${pre}r12 = ${pre}6 - ${pre}10 - ${pre}14; let ${pre}r13 = ${pre}7 - ${pre}11 - ${pre}15;
  let ${pre}b = Bs[${base}];
  let ${pre}y00 = ${pre}r00 + ${pre}r01 + ${pre}r02 + ${pre}b; let ${pre}y01 = ${pre}r01 - ${pre}r02 - ${pre}r03 + ${pre}b;
  let ${pre}y10 = ${pre}r10 + ${pre}r11 + ${pre}r12 + ${pre}b; let ${pre}y11 = ${pre}r11 - ${pre}r12 - ${pre}r13 + ${pre}b;\n`;
    return s;
  };
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * ${u(NT * 1024)};
  if (i >= ${u(n)}) { return; }
  let tile = i % ${u(NTl)}; let c = i / ${u(NTl)};
  let f0 = 2u * (tile / ${u(tw)}); let t0 = 2u * (tile % ${u(tw)});
${tr("c", "a")}${tr(`${u(C)} + c`, "g")}
  let r0 = (f0 * ${u(C)} + c) * ${u(T)} + t0; let r1 = ((f0 + 1u) * ${u(C)} + c) * ${u(T)} + t0;
  Y[r0] = ${yt}(ay00 * sigm(gy00)); Y[r0 + 1u] = ${yt}(ay01 * sigm(gy01));
  if (f0 + 1u < ${u(F)}) { Y[r1] = ${yt}(ay10 * sigm(gy10)); Y[r1 + 1u] = ${yt}(ay11 * sigm(gy11)); }
}
`;
  const g = Math.ceil(n / NT);
  return { name, code, groups: [Math.min(g, 1024), Math.ceil(g / 1024), 1], binds: b.list, flops: 0 };
}
function winoWeights(w, C) {               // w [2C][C][3][3] -> U [xi][c][Cop] (o natural order, Cop = 2C rounded to 16)
  const Co = 2 * C, Cop = Math.ceil(Co / 16) * 16, U = new Float32Array(16 * C * Cop);
  const G = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]];
  for (let o = 0; o < Co; o++) for (let c = 0; c < C; c++) {
    const g = (ky, kx) => w[((o * C + c) * 3 + ky) * 3 + kx];
    for (let a = 0; a < 4; a++) for (let bb = 0; bb < 4; bb++) {
      let v = 0;
      for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) v += G[a][ky] * g(ky, kx) * G[bb][kx];
      U[((a * 4 + bb) * C + c) * Cop + o] = v;
    }
  }
  return U;
}

// input: frame-major X [T][4][F] -> per-frame stats partials of x * inScale
function genInStats(o) {
  const { X, ps, T, F, inScale } = o, NT = 256, per = Math.ceil(4 * F / NT);
  const b = new Binds(false).tensor("X", X).tensor("PS", ps, true, true);
  const vals = [];
  let ld = "";
  for (let i = 0; i < per; i++) { ld += `  let i${i} = li + ${u(i * NT)}; let v${i} = select(0.0, X[min(wg.x * ${u(4 * F)} + i${i}, ${u(T * 4 * F - 1)})] * ${f(inScale)}, i${i} < ${u(4 * F)});\n`; vals.push([`v${i}`, `i${i} < ${u(4 * F)}`]); }
  const code = `${b.header()}${statsDecl(NT)}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
${ld}${writeStats(vals, "PS", "wg.x")}}
`;
  return { name: "in.stats", code, groups: [T, 1, 1], binds: b.list, flops: 0 };
}
// merges P partials into ST[0] = (mean, var, sqrt(var + e1), 1 / (sqrt(var + e1) + e2))
function genStatsFinal(o) {
  const { name, ps, P, st, e1, e2 } = o, NT = 256;
  const b = new Binds(false).tensor("PS", ps, false, true).tensor("ST", st, true, true);
  const code = `${b.header()}${statsDecl(NT)}
@compute @workgroup_size(${NT})
fn main(@builtin(local_invocation_index) li: u32) {
${loadStats("PS", "0u", P, NT, "m", "vr")}
  if (li == 0u) { let sd = sqrt(vr + ${f(e1)}); ST[0] = vec4<f32>(m, vr, sd, 1.0 / (sd + ${f(e2)})); }
}
`;
  return { name, code, groups: [1, 1, 1], binds: b.list, flops: 0 };
}
// X [T][4][F] f32 -> Y [F][4][T] normalized ((x * inScale - mean) / (std + eps))
function genInNorm(o) {
  const { X, st, y, T, F, inScale, f16 } = o, NT = 256, n = T * 4 * F;
  const b = new Binds(f16).tensor("X", X).tensor("ST", st, false, true).tensor("Y", y, true);
  const yt = y.dtype === "act" && f16 ? "h16" : "f32";
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * ${u(NT * 1024)};
  if (i >= ${u(n)}) { return; }
  let fq = i % ${u(F)}; let c = (i / ${u(F)}) % 4u; let t = i / ${u(4 * F)};
  let st = ST[0];
  Y[(fq * 4u + c) * ${u(T)} + t] = ${yt}((X[i] * ${f(inScale)} - st.x) * st.w);
}
`;
  const g = Math.ceil(n / NT);
  return { name: "in.norm", code, groups: [Math.min(g, 1024), Math.ceil(g / 1024), 1], binds: b.list, flops: 0 };
}

// Fused DConv apply for fixed-stat (folded) GroupNorm: reads f16/f32 hn [F][Hd][T], computes 1x1 conv2 + GLU + LayerScale + residual into X in-place.
function genDconvApplyFixed(o) {
  const { name, x, hn, l, T, F, f16 } = o;
  const NT = 64, C = l.C, Hd = l.Hd, CH = 8, COT = 16, blocks = Math.ceil(C / CH), Cop = blocks * COT, GY = Math.ceil(F * T / NT);
  const srcOf = (s) => { const bl = Math.floor(s / COT), k = s % COT; const c = bl * CH + (k % CH); if (c >= C) return -1; return k < CH ? c : C + c; };
  const W = new Float32Array(Hd * Cop), P = new Float32Array(2 * Cop);
  for (let s = 0; s < Cop; s++) {
    const src = srcOf(s);
    if (src < 0) continue;
    for (let j = 0; j < Hd; j++) W[j * Cop + s] = l.w2[src * Hd + j];
    P[s] = l.b2[src];
    P[Cop + s] = src < C ? l.scale[src] : 0;
  }
  const half = false;
  const b = new Binds(f16).tensor("HN", hn).data("Wt", half ? toF16Bits(W) : W, half ? "vec4<f16>" : "vec4<f32>").data("Pp", P).tensor("X", x, true);
  const xt = x.dtype === "act" && f16 ? "h16" : "f32";
  let comp = "";
  for (let c4 = 0; c4 < COT / 4; c4++) {
    comp += `    let w${c4} = Wt[j * ${u(Cop / 4)} + cb + ${u(c4)}];\n`;
    if (half) {
      comp += `    h${c4 * 2} = fma(w${c4}.xy, hv, h${c4 * 2}); h${c4 * 2 + 1} = fma(w${c4}.zw, hv, h${c4 * 2 + 1});\n`;
    } else {
      for (let e = 0; e < 4; e++) comp += `    a${c4 * 4 + e} = fma(w${c4}[${e}], hv, a${c4 * 4 + e});\n`;
    }
  }
  let epi = "";
  if (half) for (let q = 0; q < COT / 2; q++) epi += `  let a${2 * q} = f32(h${q}.x); let a${2 * q + 1} = f32(h${q}.y);\n`;
  for (let c = 0; c < CH; c++) {
    const sa = `co0 + ${u(c)}`, sg = `co0 + ${u(c + CH)}`, cc = `wg.x * ${u(CH)} + ${u(c)}`;
    epi += `  if (ok && ${cc} < ${u(C)}) {
    let za = a${c} + Pp[${sa}];
    let zg = a${c + CH} + Pp[${sg}];
    let idx = (fr * ${u(C)} + ${cc}) * ${u(T)} + t;
    X[idx] = ${xt}(f32(X[idx]) + Pp[${u(Cop)} + ${sa}] * za * sigm(zg));
  }\n`;
  }
  const code = `${b.header()}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let pos = wg.y * ${u(NT)} + li;
  let ok = pos < ${u(F * T)};
  let fr = min(pos / ${u(T)}, ${u(F - 1)}); let t = pos % ${u(T)};
  let co0 = wg.x * ${u(COT)}; let cb = co0 / 4u;
${half ? Array.from({ length: COT / 2 }, (_, q) => `  var h${q} = vec2<f16>(0.0h);`).join("\n") : Array.from({ length: COT }, (_, c) => `  var a${c} = 0.0;`).join("\n")}
  for (var j = 0u; j < ${u(Hd)}; j++) {
    let hv = ${half ? `vec2<f16>(f16(HN[(fr * ${u(Hd)} + j) * ${u(T)} + t]))` : `f32(HN[(fr * ${u(Hd)} + j) * ${u(T)} + t])`};
${comp}  }
${epi}}
`;
  return { name, code, groups: [blocks, GY, 1], binds: b.list, flops: 2 * F * T * 2 * C * Hd };
}

// Tiled GEMM C[M][N] = A[M][K] B[K][N]: 256 threads, BMx64 tile, TMx4 per thread, BK 16.
// Supports packed-f16 weights & workgroup tiles when o.half && binds.f16 (f32 accumulation per BK=16 step).
function genGemm(o) {
  const { name, M, K, N, B, binds, loadA, store } = o;
  const TM = o.TM || GEMM_TM, BM = 16 * TM, BN = 64, BK = 16, MQ = BM / 4, SL = BM / 64;
  if (K % BK) throw new Error(`htdgpu: GEMM K ${K} not a multiple of ${BK}`);
  const half = !!(o.half && binds.f16);
  const Np = Math.ceil(N / BN) * BN, Wb = new Float32Array(K * Np);
  for (let k = 0; k < K; k++) Wb.set(B.subarray(k * N, k * N + N), k * Np);
  binds.data("Wt", half ? toF16Bits(Wb) : Wb, half ? "vec4<f16>" : "vec4<f32>");
  let acc = "", fma = "", st = "", lda = "", hinit = "", hflush = "";
  for (let i = 0; i < TM; i++) for (let j = 0; j < 4; j++) {
    acc += `  var c${i}_${j} = 0.0;\n`;
    st += `  { let m = m0 + ty * ${u(TM)} + ${u(i)}; let n = n0 + tx * 4u + ${u(j)}; if (m < ${u(M)} && n < ${u(N)}) { store(m, n, c${i}_${j}); } }\n`;
  }
  if (half) {
    for (let i = 0; i < TM; i++) {
      hinit += `    var h${i}_0 = vec2<f16>(0.0h); var h${i}_1 = vec2<f16>(0.0h);\n`;
      fma += `      { let av = vec2<f16>(a${i >> 2}[${i & 3}]); h${i}_0 = fma(av, bv.xy, h${i}_0); h${i}_1 = fma(av, bv.zw, h${i}_1); }\n`;
      hflush += `    c${i}_0 += f32(h${i}_0.x); c${i}_1 += f32(h${i}_0.y); c${i}_2 += f32(h${i}_1.x); c${i}_3 += f32(h${i}_1.y);\n`;
    }
    for (let r = 0; r < SL; r++) lda += `    { let sl = li + ${u(r * 256)}; let am = sl / 4u; let akq = sl % 4u; let m = m0 + am; var v = vec4<f16>(0.0h);
      if (m < ${u(M)}) { v = vec4<f16>(h16(loadA(m, k0 + akq * 4u)), h16(loadA(m, k0 + akq * 4u + 1u)), h16(loadA(m, k0 + akq * 4u + 2u)), h16(loadA(m, k0 + akq * 4u + 3u))); }
      for (var e = 0u; e < 4u; e++) { As[(akq * 4u + e) * ${u(MQ)} + am / 4u][am % 4u] = v[e]; } }\n`;
  } else {
    for (let i = 0; i < TM; i++) for (let j = 0; j < 4; j++) fma += `      c${i}_${j} = fma(a${i >> 2}[${i & 3}], bv[${j}], c${i}_${j});\n`;
    for (let r = 0; r < SL; r++) lda += `    { let sl = li + ${u(r * 256)}; let am = sl / 4u; let akq = sl % 4u; let m = m0 + am; var v = vec4<f32>(0.0);
      if (m < ${u(M)}) { v = vec4<f32>(loadA(m, k0 + akq * 4u), loadA(m, k0 + akq * 4u + 1u), loadA(m, k0 + akq * 4u + 2u), loadA(m, k0 + akq * 4u + 3u)); }
      for (var e = 0u; e < 4u; e++) { As[(akq * 4u + e) * ${u(MQ)} + am / 4u][am % 4u] = v[e]; } }\n`;
  }
  const stTy = half ? "vec4<f16>" : "vec4<f32>";
  const code = `${binds.header()}
${loadA}
${store}
var<workgroup> As: array<${stTy}, ${BK * MQ}>;
var<workgroup> Bs: array<${stTy}, ${BK * BN / 4}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m0 = wg.y * ${u(BM)}; let n0 = wg.x * ${u(BN)};
  let tx = li % 16u; let ty = li / 16u;
  let bk = li / 16u; let bn = li % 16u;
${acc}
  for (var k0 = 0u; k0 < ${u(K)}; k0 += ${u(BK)}) {
${lda}    Bs[bk * 16u + bn] = Wt[(k0 + bk) * ${u(Np / 4)} + n0 / 4u + bn];
    workgroupBarrier();
${hinit}    for (var kk = 0u; kk < ${u(BK)}; kk++) {
${Array.from({ length: TM / 4 }, (_, i) => `      let a${i} = As[kk * ${u(MQ)} + ty * ${u(TM / 4)} + ${u(i)}];`).join("\n")}
      let bv = Bs[kk * 16u + tx];
${fma}    }
${hflush}    workgroupBarrier();
  }
${st}}
`;
  return { name, code, groups: [Np / BN, Math.ceil(M / BM), 1], binds: binds.list, flops: 2 * M * N * K };
}
let GEMM_TM = 8;
let HALF3 = true;
let HALF_CONV = true;
let HALF_GEMM = false;
let WINO_MAX_F = 16;
let SMALL_HD = 12;
let C1_COT = 0, C1_TN = 4;
export function setConv1(cot, tn) { C1_COT = cot; C1_TN = tn; }
export function setSmallHd(v) { SMALL_HD = v; }
export function setWinoMaxF(v) { WINO_MAX_F = v; }
export function setHalf3(v) { HALF3 = v; }
export function setHalfConv(v) { HALF_CONV = v; }
export function setHalfGemm(v) { HALF_GEMM = v; }
export function setGemmTM(v) { GEMM_TM = v; }

// Row-wise LayerNorm over D (one workgroup per row). pre: "lnpe" (x = LN_a(src) + pe, written to XO) |
// "gn" (x = GroupNorm affine of src with global stats ST, written to XO) | "none" (x = src). Then H = LN_b(x).
function genLN(o) {
  const { name, S, D, pre, src, xo = null, h, lnA = null, pe = null, st = null, gn = null, lnB } = o;
  const NT = 64, per = D / NT;
  if (D % NT) throw new Error("htdgpu: LN width");
  const b = new Binds(false).tensor("SRC", src);
  if (xo) b.tensor("XO", xo, true);
  b.tensor("H", h, true);
  const prm = []; const add = (a) => { const off = prm.reduce((s, x) => s + x.length, 0); prm.push(a); return off; };
  const oB = add(lnB.w), oBb = add(lnB.b);
  let oA = 0, oAb = 0, oPe = 0, oG = 0, oGb = 0;
  if (pre === "lnpe") { oA = add(lnA.w); oAb = add(lnA.b); oPe = add(pe); }
  if (pre === "gn") { oG = add(gn.gamma); oGb = add(gn.beta); }
  const Pp = new Float32Array(prm.reduce((s, x) => s + x.length, 0)); { let o2 = 0; for (const a of prm) { Pp.set(a, o2); o2 += a.length; } }
  b.data("Pp", Pp);
  if (st) b.tensor("ST", st, false, true);
  const lnCode = (vin, vout, ow, obias, eps) => {
    let s = `  { var sm = 0.0;\n`;
    for (let i = 0; i < per; i++) s += `    sm += ${vin}${i};\n`;
    s += `    red[li] = sm; workgroupBarrier();\n    for (var q = 32u; q > 0u; q = q >> 1u) { if (li < q) { red[li] += red[li + q]; } workgroupBarrier(); }\n    let mu = red[0] / ${f(D)}; workgroupBarrier();\n    var sq = 0.0;\n`;
    for (let i = 0; i < per; i++) s += `    { let d = ${vin}${i} - mu; sq += d * d; }\n`;
    s += `    red[li] = sq; workgroupBarrier();\n    for (var q = 32u; q > 0u; q = q >> 1u) { if (li < q) { red[li] += red[li + q]; } workgroupBarrier(); }\n    let rs = inverseSqrt(red[0] / ${f(D)} + ${f(eps)}); workgroupBarrier();\n`;
    for (let i = 0; i < per; i++) s += `    ${vout}${i} = (${vin}${i} - mu) * rs * Pp[${u(ow)} + li + ${u(i * NT)}] + Pp[${u(obias)} + li + ${u(i * NT)}];\n`;
    return s + "  }\n";
  };
  let code = `${b.header()}
var<workgroup> red: array<f32, ${NT}>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let row = wg.x * ${u(D)};
${Array.from({ length: per }, (_, i) => `  var s${i} = SRC[row + li + ${u(i * NT)}]; var x${i} = 0.0; var y${i} = 0.0;`).join("\n")}
`;
  if (pre === "lnpe") { code += lnCode("s", "x", oA, oAb, lnA.eps); for (let i = 0; i < per; i++) code += `  x${i} = x${i} + Pp[${u(oPe)} + row + li + ${u(i * NT)}];\n`; }
  else if (pre === "gn") { code += `  let st = ST[0];\n`; for (let i = 0; i < per; i++) code += `  x${i} = (s${i} - st.x) * st.w * Pp[${u(oG)} + li + ${u(i * NT)}] + Pp[${u(oGb)} + li + ${u(i * NT)}];\n`; }
  else for (let i = 0; i < per; i++) code += `  x${i} = s${i};\n`;
  if (xo) for (let i = 0; i < per; i++) code += `  XO[row + li + ${u(i * NT)}] = x${i};\n`;
  code += lnCode("x", "y", oB, oBb, lnB.eps);
  for (let i = 0; i < per; i++) code += `  H[row + li + ${u(i * NT)}] = y${i};\n`;
  code += "}\n";
  return { name, code, groups: [S, 1, 1], binds: b.list, flops: 0 };
}
// per-row stats partials of X [S][D]
function genRowStats(o) {
  const { name, S, D, x, ps } = o, NT = 64, per = D / NT;
  const b = new Binds(false).tensor("X", x).tensor("PS", ps, true, true);
  const vals = []; let ld = "";
  for (let i = 0; i < per; i++) { ld += `  let v${i} = X[wg.x * ${u(D)} + li + ${u(i * NT)}];\n`; vals.push([`v${i}`, "true"]); }
  const code = `${b.header()}${statsDecl(NT)}
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
${ld}${writeStats(vals, "PS", "wg.x")}}
`;
  return { name, code, groups: [S, 1, 1], binds: b.list, flops: 0 };
}

// Attention, flash style: one thread per query, keys/values staged 32 at a time. QKV [S][3D] (q | k | v, head-major
// within each), out [S][D].
function genAttn(o) {
  const { name, S, D, H, dh, qkv, out, scale } = o, NT = 64, KB = 32, DQ = dh / 4, G = 4;
  if (dh % 4) throw new Error("htdgpu: head size");
  const b = new Binds(false).tensor("QKV", qkv, false, true).tensor("O", out, true, true);
  const D3 = 3 * D / 4;
  const R = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
  let inner = "";
  for (let g = 0; g < G; g++) inner += `      let s${g} = select(-1e30, ${R(DQ, (d) => `${d ? " + " : ""}dot(q${d}, Ks[(kk + ${u(g)}) * ${u(DQ)} + ${u(d)}])`)}, k0 + kk + ${u(g)} < ${u(S)});\n`;
  inner += `      let mn = max(mx, max(max(s0, s1), max(s2, s3)));
      let cr = exp(mx - mn); mx = mn;
${R(G, (g) => `      let p${g} = exp(s${g} - mn);\n`)}      l = l * cr + p0 + p1 + p2 + p3;
${R(DQ, (d) => `      a${d} = a${d} * cr + p0 * Vs[kk * ${u(DQ)} + ${u(d)}] + p1 * Vs[(kk + 1u) * ${u(DQ)} + ${u(d)}] + p2 * Vs[(kk + 2u) * ${u(DQ)} + ${u(d)}] + p3 * Vs[(kk + 3u) * ${u(DQ)} + ${u(d)}];\n`)}`;
  const code = `${b.header()}
var<workgroup> Ks: array<vec4<f32>, ${KB * DQ}>;
var<workgroup> Vs: array<vec4<f32>, ${KB * DQ}>;
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.y; let qi = wg.x * ${u(NT)} + li; let qs = min(qi, ${u(S - 1)});
${R(DQ, (d) => `  let q${d} = QKV[qs * ${u(D3)} + h * ${u(DQ)} + ${u(d)}] * ${f(scale)}; var a${d} = vec4<f32>(0.0);\n`)}  var mx = -1e30; var l = 0.0;
  for (var k0 = 0u; k0 < ${u(S)}; k0 += ${u(KB)}) {
    for (var i = li; i < ${u(KB * DQ)}; i += ${u(NT)}) {
      let kk = min(k0 + i / ${u(DQ)}, ${u(S - 1)}); let d = i % ${u(DQ)};
      Ks[i] = QKV[kk * ${u(D3)} + ${u(D / 4)} + h * ${u(DQ)} + d];
      Vs[i] = QKV[kk * ${u(D3)} + ${u(2 * D / 4)} + h * ${u(DQ)} + d];
    }
    workgroupBarrier();
    for (var kk = 0u; kk < ${u(KB)}; kk += ${u(G)}) {
${inner}    }
    workgroupBarrier();
  }
  if (qi < ${u(S)}) {
    let il = 1.0 / l;
${R(DQ, (d) => `    O[qi * ${u(D / 4)} + h * ${u(DQ)} + ${u(d)}] = a${d} * il;\n`)}  }
}
`;
  return { name, code, groups: [Math.ceil(S / NT), H, 1], binds: b.list, flops: 4 * H * S * S * dh };
}

// ---------- model -> kernel list ----------
export function planHtd(m, { f16 = true } = {}) {
  const tensors = [];
  const T = m.T;
  const tensor = (name, F, C, Tt, dtype = "act") => { const t = { id: tensors.length, name, F, C, T: Tt, dtype, elems: F * C * Tt }; tensors.push(t); return t; };
  const flat = (name, n, dtype = "f32") => tensor(name, 1, 1, n, dtype);
  const K = [];
  const input = flat("input", T * 4 * m.F), output = flat("output", T * 4 * m.F);
  const inPs = flat("in.ps", 4 * T), inSt = flat("in.st", 4);
  K.push(genInStats({ X: input, ps: inPs, T, F: m.F, inScale: m.inScale }));
  K.push(genStatsFinal({ name: "in.final", ps: inPs, P: T, st: inSt, e1: m.epsVar, e2: m.epsStd }));
  let x = tensor("x0", m.F, 4, T);
  K.push(genInNorm({ X: input, st: inSt, y: x, T, F: m.F, inScale: m.inScale, f16 }));
  const taps = {};
  const COTfor = (Co) => (Co % 16 === 0 ? 16 : Co % 8 === 0 ? 8 : 4);
  const dconv = (pre, xt, layers) => {
    for (let d = 0; d < layers.length; d++) {
      const l = layers[d], Hd = l.Hd, COT1 = C1_COT === -1 ? (Hd % 8 === 0 ? 8 : 4) : C1_COT ? C1_COT : Math.min(16, Math.ceil(Math.ceil(Hd / 4) * 4 / Math.ceil(Math.ceil(Hd / 4) * 4 / 16) / 4) * 4), w1 = packConv(l.w1, Hd, l.C, 3, COT1, false);
      if (l.gnFixed) {
        const hn = tensor(`${pre}.dc${d}.hn`, xt.F, Hd, T, "act");
        K.push(genConv({ name: `${pre}.dc${d}.conv1`, x: xt, y: hn, Ci: l.C, kh: 1, sy: 1, py: 0, kw: 3, dw: l.dil, pw: l.dil, W: w1.W, bias: w1.B(l.b1), mode: l.act || "gelu", COT: COT1, TN: C1_TN, NT: 64, f16, half: HALF_CONV }));
        K.push(genDconvApplyFixed({ name: `${pre}.dc${d}.apply`, x: xt, hn, l, T, F: xt.F, f16 }));
      } else {
        const hraw = tensor(`${pre}.dc${d}.h`, xt.F, Hd, T, "f32");
        K.push(genConv({ name: `${pre}.dc${d}.conv1`, x: xt, y: hraw, Ci: l.C, kh: 1, sy: 1, py: 0, kw: 3, dw: l.dil, pw: l.dil, W: w1.W, bias: w1.B(l.b1), mode: "raw", COT: COT1, TN: C1_TN, NT: 64, f16, half: HALF_CONV }));
        const hn = tensor(`${pre}.dc${d}.hn`, xt.F, Math.ceil(Hd / 4) * 4, T, "f32"), rs = flat(`${pre}.dc${d}.rs`, 4 * xt.F);
        K.push((Hd <= SMALL_HD && genDconvRowSmall({ name: `${pre}.dc${d}.row`, h: hraw, hn, rs, l, T, F: xt.F })) || genDconvRow({ name: `${pre}.dc${d}.row`, h: hraw, hn, rs, l, T, F: xt.F }));
        K.push(genDconvApply({ name: `${pre}.dc${d}.apply`, x: xt, hn, rs, l, T, F: xt.F, f16 }));
      }
    }
  };
  // encoder
  const skips = [];
  let F = m.F;
  m.enc.forEach((e, i) => {
    const Fo = F / 4, Cm = e.Cmid ?? e.Co;
    const COT = COTfor(Cm), pc = packConv(e.w, Cm, e.Ci, 8, COT, false);
    const y = tensor(`enc${i}.conv`, Fo, Cm, T);
    K.push(genConv({ name: `enc${i}.conv`, x, y, Ci: e.Ci, kh: 8, sy: 4, py: 2, kw: 1, dw: 1, pw: 0, W: pc.W, bias: pc.B(e.b), mode: "gelu", COT, TN: 2, f16, half: HALF_CONV && i >= 1 }));
    if (e.dconv) dconv(`enc${i}`, y, e.dconv);
    const pr = packConv(e.rw, 2 * e.Co, Cm, 1, 16, true);
    const z = tensor(`enc${i}.out`, Fo, e.Co, T);
    let rowAdd = null;
    if (i === 0) rowAdd = m.freqEmb;           // [C0][F0] (param layout [1, C, F, 1])
    K.push(genConv({ name: `enc${i}.rewrite`, x: y, y: z, Ci: Cm, kh: 1, sy: 1, py: 0, kw: 1, dw: 1, pw: 0, W: pr.W, bias: pr.B(e.rb), mode: "glu", rowAdd, COT: 16, TN: 2, f16, half: false }));
    skips.push(z); taps[`enc${i}`] = z;
    x = z; F = Fo;
  });
  // bottleneck
  const Fr = m.F / 256, Cb = m.chs[3];
  let d0in;
  if (m.bot) {
    const bt = m.bot, S = bt.S, D = bt.D, tp = bt.tpool;
    const up = flat("bot.up", S * D), xa = flat("bot.xa", S * D), xb = flat("bot.xb", S * D), hb = flat("bot.h", S * D);
    {
      const bb = new Binds(f16).tensor("X3", x).tensor("Y", up, true).data("Bias", bt.upB);
      let sum = ""; for (let j = 0; j < tp; j++) sum += `${j ? " + " : ""}f32(X3[base + ${u(j)}])`;
      K.push(genGemm({ name: "bot.up", M: S, K: Cb, N: D, B: bt.up, binds: bb, half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { let t1 = m / ${u(Fr)}; let fr = m % ${u(Fr)}; let base = (fr * ${u(Cb)} + k) * ${u(T)} + t1 * ${u(tp)}; return (${sum}) * ${f(1 / tp)}; }`,
        store: `fn store(m: u32, n: u32, v: f32) { Y[m * ${u(D)} + n] = v + Bias[n]; }` }));
    }
    const qkv = flat("bot.qkv", S * 3 * D), att = flat("bot.att", S * D), ffh = flat("bot.ffh", S * bt.layers[0].Hf);
    const gps = flat("bot.gps", 4 * S), gst = flat("bot.gst", 4);
    let cur = xa, other = xb;
    bt.layers.forEach((L, li) => {
      const p = `bot${li}`;
      if (li === 0) K.push(genLN({ name: `${p}.ln1`, S, D, pre: "lnpe", src: up, xo: cur, h: hb, lnA: bt.lnIn, pe: bt.pe, lnB: L.ln1 }));
      else K.push(genLN({ name: `${p}.ln1`, S, D, pre: "gn", src: other, xo: cur, h: hb, st: gst, gn: bt.layers[li - 1].no, lnB: L.ln1 }));
      if (li === 0) taps.botIn = cur;
      K.push(genGemm({ name: `${p}.qkv`, M: S, K: D, N: 3 * D, B: L.qkv, binds: new Binds(f16).tensor("A", hb).tensor("Y", qkv, true).data("Bias", L.qkvB), half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { return A[m * ${u(D)} + k]; }`, store: `fn store(m: u32, n: u32, v: f32) { Y[m * ${u(3 * D)} + n] = v + Bias[n]; }` }));
      K.push(genAttn({ name: `${p}.attn`, S, D, H: L.H, dh: L.dh, qkv, out: att, scale: 1 / Math.sqrt(L.dh) }));
      K.push(genGemm({ name: `${p}.out`, M: S, K: D, N: D, B: L.out, binds: new Binds(f16).tensor("A", att).tensor("R", cur).tensor("Y", other, true).data("Bias", L.outB).data("G", L.g1), half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { return A[m * ${u(D)} + k]; }`, store: `fn store(m: u32, n: u32, v: f32) { let i = m * ${u(D)} + n; Y[i] = R[i] + G[n] * (v + Bias[n]); }` }));
      K.push(genLN({ name: `${p}.ln2`, S, D, pre: "none", src: other, h: hb, lnB: L.ln2 }));
      K.push(genGemm({ name: `${p}.ff1`, M: S, K: D, N: L.Hf, B: L.l1, binds: new Binds(f16).tensor("A", hb).tensor("Y", ffh, true).data("Bias", L.l1B), half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { return A[m * ${u(D)} + k]; }`, store: `fn store(m: u32, n: u32, v: f32) { Y[m * ${u(L.Hf)} + n] = gelu(v + Bias[n]); }` }));
      K.push(genGemm({ name: `${p}.ff2`, M: S, K: L.Hf, N: D, B: L.l2, binds: new Binds(f16).tensor("A", ffh).tensor("R", other).tensor("Y", cur, true).data("Bias", L.l2B).data("G", L.g2), half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { return A[m * ${u(L.Hf)} + k]; }`, store: `fn store(m: u32, n: u32, v: f32) { let i = m * ${u(D)} + n; Y[i] = R[i] + G[n] * (v + Bias[n]); }` }));
      K.push(genRowStats({ name: `${p}.gstats`, S, D, x: cur, ps: gps }));
      K.push(genStatsFinal({ name: `${p}.gfinal`, ps: gps, P: S, st: gst, e1: L.no.eps, e2: 0 }));
      [cur, other] = [other, cur];
    });
    const last = bt.layers[bt.layers.length - 1].no;
    d0in = tensor("dec0.in", Fr, Cb, T);
    {
      const skip3 = skips[3];
      const gp = new Float32Array(2 * D); gp.set(last.gamma); gp.set(last.beta, D);
      const yt = d0in.dtype === "act" && f16 ? "h16" : "f32";
      let sc = ""; for (let j = 0; j < tp; j++) sc += `Y[base + ${u(j)}] = ${yt}(v + bias + f32(SK[base + ${u(j)}])); `;
      K.push(genGemm({ name: "bot.down", M: S, K: D, N: Cb, B: bt.down, binds: new Binds(f16).tensor("A", other).tensor("ST", gst, false, true).tensor("SK", skip3).tensor("Y", d0in, true).data("Bias", bt.downB).data("GP", gp), half: HALF_GEMM,
        loadA: `fn loadA(m: u32, k: u32) -> f32 { let st = ST[0]; return (A[m * ${u(D)} + k] - st.x) * st.w * GP[k] + GP[${u(D)} + k]; }`,
        store: `fn store(m: u32, n: u32, v0: f32) { let v = v0; let bias = Bias[n]; let t1 = m / ${u(Fr)}; let fr = m % ${u(Fr)}; let base = (fr * ${u(Cb)} + n) * ${u(T)} + t1 * ${u(tp)}; ${sc}}` }));
    }
  } else {
    d0in = skips[3];
  }
  taps.dec0in = d0in;
  // decoder
  x = d0in; F = Fr;
  m.dec.forEach((d, j) => {
    const Ci = d.Ci ?? d.C, rk = d.rk ?? 3;
    const y = tensor(`dec${j}.rw`, F, d.C, T);
    if (rk === 3 && F <= WINO_MAX_F && T % 2 === 0 && Ci === d.C) {
      const NTl = Math.ceil(F / 2) * (T / 2);
      const v = tensor(`dec${j}.wv`, 16, Ci, NTl), mm = tensor(`dec${j}.wm`, 16, 2 * d.C, NTl, "f32");
      K.push(genWinoIn({ name: `dec${j}.rewrite.win`, x, v, f16 }));
      K.push(genWinoGemm({ name: `dec${j}.rewrite.wgemm`, v, mm, U: winoWeights(d.rw, d.C), Cin: Ci, Cout: 2 * d.C, NTl, f16 }));
      K.push(genWinoOut({ name: `dec${j}.rewrite.wout`, mm, y, bias: d.rb, C: d.C, f16 }));
    } else {
      const pr = packConv(d.rw, 2 * d.C, Ci, rk * rk, 16, true);
      K.push(genConv({ name: `dec${j}.rewrite`, x, y, Ci, kh: rk, sy: 1, py: rk >> 1, kw: rk, dw: 1, pw: rk >> 1, W: pr.W, bias: pr.B(d.rb), mode: "glu", COT: 16, TN: 2, f16, half: rk === 3 ? HALF3 : false }));
    }
    if (d.dconv) dconv(`dec${j}`, y, d.dconv);
    const COT = d.last ? 4 : COTfor(d.Co), pt = packConvT(d.tw, d.C, d.Co, COT);
    const tb = new Float32Array(pt.Cop); tb.set(d.tb);
    if (!d.last) {
      const z = tensor(`dec${j}.out`, 4 * F, d.Co, T);
      K.push(genConvT({ name: `dec${j}.convT`, x: y, y: z, Ci: d.C, Co: d.Co, W: pt.W, bias: tb, mode: "gelu_add", skip: skips[2 - j], COT, TN: 2, f16 }));
      taps[`dec${j}`] = z;
      x = z;
    } else {
      K.push(genConvTFinal({ name: `dec${j}.convT`, x: y, Ci: d.C, Co: d.Co, w: d.tw, bias: d.tb, stats: inSt, out: output, f16 }));
    }
    F *= 4;
  });
  return { kernels: K, tensors, input, output, taps };
}

// ---------- runtime ----------
export class HtdGpu {
  static async create(device, model, { f16 = device.features.has("shader-f16"), log = () => {} } = {}) {
    const e = new HtdGpu();
    e.device = device; e.f16 = f16; e.model = model;
    const plan = planHtd(model, { f16 });
    e.plan = plan;
    const L = device.limits;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    let total = 0;
    e.bufs = plan.tensors.map((t) => {
      const bytes = Math.ceil(t.elems * (t.dtype === "act" && f16 ? 2 : 4) / 16) * 16;
      if (bytes > L.maxStorageBufferBindingSize || bytes > L.maxBufferSize) throw new Error(`htdgpu: ${t.name} (${bytes} bytes) is over this GPU's binding limit`);
      total += bytes;
      return device.createBuffer({ size: Math.max(bytes, 16), usage });
    });
    e.inElems = plan.input.elems; e.outElems = plan.output.elems;
    e.input = e.bufs[plan.input.id]; e.output = e.bufs[plan.output.id];
    e.ring = [0, 1].map(() => device.createBuffer({ size: e.outElems * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    e.ringAt = 0;
    let wbytes = 0;
    device.pushErrorScope("validation");
    e.steps = await Promise.all(plan.kernels.map(async (k) => {
      for (const d of k.groups) if (d > L.maxComputeWorkgroupsPerDimension) throw new Error("htdgpu: dispatch too large in " + k.name);
      if (k.binds.length > L.maxStorageBuffersPerShaderStage) throw new Error(`htdgpu: ${k.name} needs ${k.binds.length} storage buffers`);
      const module = device.createShaderModule({ code: k.code });
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
      const entries = k.binds.map((bd, j) => {
        if (bd.t) return { binding: j, resource: { buffer: e.bufs[bd.t.id] } };
        const buf = device.createBuffer({ size: Math.max(16, Math.ceil(bd.data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buf, 0, bd.data); wbytes += buf.size;
        return { binding: j, resource: { buffer: buf } };
      });
      const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      return { k, pipeline, bg };
    }));
    const err = await device.popErrorScope();
    if (err) throw new Error("htdgpu: " + err.message);
    e.flops = plan.kernels.reduce((a, k) => a + k.flops, 0);
    e.gpuBytes = total + wbytes;
    log(`htdgpu: ${e.steps.length} kernels, ${(e.flops / 1e9).toFixed(1)} GFLOP/chunk, ${(total / 2 ** 20).toFixed(0)} MiB activations, ${(wbytes / 2 ** 20).toFixed(0)} MiB weights, f16 ${f16}`);
    return e;
  }

  encode(enc, from = 0, to = this.steps.length) {
    const pass = enc.beginComputePass();
    for (let i = from; i < to; i++) { const s = this.steps[i]; pass.setPipeline(s.pipeline); pass.setBindGroup(0, s.bg); pass.dispatchWorkgroups(...s.k.groups); }
    pass.end();
  }

  submit(spec) {
    const d = this.device, rb = this.ring[this.ringAt++ & 1];
    d.queue.writeBuffer(this.input, 0, spec);
    const enc = d.createCommandEncoder();
    this.encode(enc);
    enc.copyBufferToBuffer(this.output, 0, rb, 0, this.outElems * 4);
    d.queue.submit([enc.finish()]);
    const p = rb.mapAsync(GPUMapMode.READ);
    return { p, take: (into) => { into.set(new Float32Array(rb.getMappedRange())); rb.unmap(); return into; } };
  }

  async run(spec) { const j = this.submit(spec); await j.p; return j.take(new Float32Array(this.outElems)); }

  // read a tensor back as f32
  async read(t) {
    const d = this.device, half = t.dtype === "act" && this.f16, bytes = Math.ceil(t.elems * (half ? 2 : 4) / 4) * 4;
    const st = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder(); enc.copyBufferToBuffer(this.bufs[t.id], 0, st, 0, bytes); d.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const raw = st.getMappedRange().slice(0); st.unmap(); st.destroy();
    if (!half) return new Float32Array(raw, 0, t.elems);
    const h = new Uint16Array(raw, 0, t.elems), o = new Float32Array(t.elems);
    for (let i = 0; i < t.elems; i++) { const x = h[i], s = x & 0x8000 ? -1 : 1, ex = (x >> 10) & 0x1f, mt = x & 0x3ff; o[i] = ex === 0 ? s * mt * 2 ** -24 : ex === 31 ? (mt ? NaN : s * Infinity) : s * (1 + mt / 1024) * 2 ** (ex - 15); }
    return o;
  }

  async profile(spec) {
    const d = this.device, n = this.steps.length;
    d.queue.writeBuffer(this.input, 0, spec);
    const res = [];
    if (d.features.has("timestamp-query")) {
      const qs = d.createQuerySet({ type: "timestamp", count: 2 * n });
      const rb = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const mb = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = d.createCommandEncoder();
      for (let i = 0; i < n; i++) {
        const s = this.steps[i];
        const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        pass.setPipeline(s.pipeline); pass.setBindGroup(0, s.bg); pass.dispatchWorkgroups(...s.k.groups); pass.end();
      }
      enc.resolveQuerySet(qs, 0, 2 * n, rb, 0); enc.copyBufferToBuffer(rb, 0, mb, 0, 16 * n);
      d.queue.submit([enc.finish()]);
      await mb.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(mb.getMappedRange().slice(0)); mb.unmap();
      for (let i = 0; i < n; i++) res.push(Number(t[2 * i + 1] - t[2 * i]) / 1e6);
    } else {
      for (let i = 0; i < n; i++) {
        await d.queue.onSubmittedWorkDone();
        const t = performance.now();
        const enc = d.createCommandEncoder(); this.encode(enc, i, i + 1); d.queue.submit([enc.finish()]);
        await d.queue.onSubmittedWorkDone();
        res.push(performance.now() - t);
      }
    }
    return this.steps.map((s, i) => ({ i, name: s.k.name, ms: +res[i].toFixed(3), gflops: s.k.flops ? +(s.k.flops / res[i] / 1e6).toFixed(0) : 0, groups: s.k.groups.join("x") }));
  }
}
