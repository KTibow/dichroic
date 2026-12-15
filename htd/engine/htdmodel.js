// Lifts an ONNX export of SpectralHTDemucsVoc (work/arch/htd_voc.py: spectral-only HTDemucs in the mdx layout) into a
// model description: its configuration and weights, by module. Every compute node of the graph has to be accounted for
// by a module we know, with the constants we expect (GELU's sqrt(2), the 1/64 input scale, norm epsilons, ...);
// anything else throws, and the worker falls back to ONNX Runtime.
//
// Weight layouts are ONNX's own: conv2d [Co][Ci][kh][kw], conv1d [Co][Ci][k], ConvTranspose [Ci][Co][kh][kw],
// MatMul right sides [K][N].

const SHAPE_OPS = new Set(["Reshape", "Transpose", "Shape", "Squeeze", "Unsqueeze", "Split", "Slice", "Expand", "ConstantOfShape",
  "Equal", "Where", "Cast", "Identity", "Concat", "Gather"]);

export function liftHtd(g) {
  // the exporter shares identical initializers through Identity nodes (an untrained model's norms are all ones), and an
  // fp16 export casts its constants: both are constants here
  for (const n of g.nodes) if ((n.op === "Identity" || n.op === "Cast") && g.inits.has(n.inputs[0])) g.inits.set(n.outputs[0], g.inits.get(n.inputs[0]));
  const byName = new Map(g.nodes.map((n) => [n.name, n]));
  const producer = new Map(); for (const n of g.nodes) for (const o of n.outputs) producer.set(o, n);
  const consumers = new Map(); for (const n of g.nodes) for (const i of n.inputs) { if (!consumers.has(i)) consumers.set(i, []); consumers.get(i).push(n); }
  const claimed = new Set();
  const fail = (m) => { throw new Error("htd: " + m); };
  const node = (name, op) => { const n = byName.get(name); if (!n) fail("no node " + name); if (op && n.op !== op) fail(`${name} is ${n.op}, not ${op}`); claimed.add(n); return n; };
  const has = (name) => byName.has(name);
  const cst = (name) => { const t = g.inits.get(name); if (!t) return null; return t.f32 ? t.f32 : t.i64 ? Float64Array.from(t.i64) : null; };
  const constOf = (n, want = null) => {              // the constant input of a binary node
    for (const i of n.inputs) { const c = cst(i); if (c) { if (want !== null && !(c.length === 1 && Math.abs(c[0] - want) <= 1e-6 * Math.max(1, Math.abs(want)))) fail(`${n.name}: constant ${c[0]} != ${want}`); return c; } }
    fail(n.name + " has no constant input");
  };
  const W = (n, i) => { const t = g.inits.get(n.inputs[i]); if (!t || !t.f32) fail(`${n.name} input ${i} isn't a constant`); return { dims: t.dims.slice(), f32: t.f32 }; };
  const claimPrefix = (p) => { for (const n of g.nodes) if (n.name.startsWith(p) && (SHAPE_OPS.has(n.op))) claimed.add(n); };
  const gelu = (p) => { node(p + "Div", "Div"); constOf(byName.get(p + "Div"), Math.SQRT2); node(p + "Erf", "Erf"); }; // the Add 1 / Mul / Mul 0.5 that follow are named per site
  const geluTail = (add, mul, mul5) => { constOf(node(add, "Add"), 1); node(mul, "Mul"); constOf(node(mul5, "Mul"), 0.5); };
  const conv = (name, k) => {
    const n = node(name, "Conv"), w = W(n, 1), b = n.inputs[2] ? W(n, 2).f32 : new Float32Array(w.dims[0]);
    if ((n.attrs.group ?? 1) !== 1) fail(name + " grouped");
    return { w: w.f32, dims: w.dims, b, pads: n.attrs.pads, strides: n.attrs.strides, dil: n.attrs.dilations || [1] };
  };
  const groupNorm1 = (p) => {         // Reshape -> InstanceNormalization (ones / zeros) -> Reshape -> Mul gamma -> Add beta
    const inorm = node(p + "InstanceNormalization", "InstanceNormalization");
    const s = cst(inorm.inputs[1]), b = cst(inorm.inputs[2]);
    if (!s || !b || s.some((v) => v !== 1) || b.some((v) => v !== 0)) fail(p + " InstanceNorm affine isn't identity");
    const gamma = constOf(node(p + "Mul", "Mul")), beta = constOf(node(p + "Add", "Add"));
    return { gamma: Float32Array.from(gamma), beta: Float32Array.from(beta), eps: inorm.attrs.epsilon ?? 1e-5 };
  };
  const dconv = (p) => {
    const layers = [];
    for (let d = 0; has(`${p}layers.${d}/conv1/Conv`); d++) {
      const q = `${p}layers.${d}/`;
      const c1 = conv(q + "conv1/Conv");
      const gnFixed = !has(q + "norm1/InstanceNormalization");
      const n1 = gnFixed ? null : groupNorm1(q + "norm1/");
      let act = "gelu";
      if (has(q + "Relu")) {
        node(q + "Relu", "Relu");
        act = "relu";
      } else {
        gelu(q);
        // When norm1 is absent (gnFixed), Add/Mul/Mul_1 indices might still be Add/Mul/Mul_1
        geluTail(q + "Add", q + "Mul", q + "Mul_1");
      }
      const c2 = conv(q + "conv2/Conv");
      const n2 = gnFixed ? null : groupNorm1(q + "norm2/");
      node(q + "Sigmoid", "Sigmoid");
      // Find the GLU Mul, LayerScale Mul, and Residual Add by prefix (robust to Relu/gnFixed numbering)
      const qMuls = g.nodes.filter((n) => n.name.startsWith(q) && n.op === "Mul" && !claimed.has(n));
      const qAdds = g.nodes.filter((n) => n.name.startsWith(q) && n.op === "Add" && !claimed.has(n));
      if (qMuls.length !== 2 || qAdds.length !== 1) fail(`${q} unexpected muls/adds (${qMuls.length}/${qAdds.length})`);
      const scaleNode = qMuls.find((n) => n.inputs.some((i) => cst(i)));
      const gluMul = qMuls.find((n) => n !== scaleNode);
      if (!scaleNode || !gluMul) fail(q + " missing glu or scale mul");
      claimed.add(gluMul); claimed.add(scaleNode); claimed.add(qAdds[0]);
      const scale = constOf(scaleNode);
      const C = c1.dims[1], Hd = c1.dims[0];
      if (c1.dims[2] !== 3 || c2.dims[0] !== 2 * C || c2.dims[1] !== Hd || c2.dims[2] !== 1 || scale.length !== C) fail(q + " shapes");
      if (c1.pads[0] !== c1.dil[0] || c1.pads[1] !== c1.dil[0]) fail(q + " conv1 padding");
      layers.push({ C, Hd, dil: c1.dil[0], gnFixed, act, w1: c1.w, b1: c1.b, n1, w2: c2.w, b2: c2.b, n2, scale: Float32Array.from(scale) });
      claimPrefix(q);
    }
    return layers.length ? layers : null;
  };

  // input normalization
  const inName = g.inputs[0].name, idims = g.inputs[0].dims;
  if (idims.length !== 4 || idims[1] !== 4) fail("input isn't [1, 4, F, T]");
  const F = idims[2], T = idims[3];
  const inScale = constOf(node("/Mul", "Mul"))[0];
  if (Math.abs(inScale - 1 / 64) > 1e-9) fail("input scale " + inScale);
  node("/ReduceMean", "ReduceMean"); node("/Sub", "Sub"); constOf(node("/Pow", "Pow"), 2); node("/ReduceMean_1", "ReduceMean");
  const epsVar = constOf(node("/Add", "Add"))[0]; node("/Sqrt", "Sqrt"); const epsStd = constOf(node("/Add_1", "Add"))[0]; node("/Div", "Div");
  if (producer.get(node("/Mul").outputs[0]) !== byName.get("/Mul") || node("/Mul").inputs[0] !== inName) fail("graph doesn't start with the input scale");

  // encoder
  const enc = [];
  for (let i = 0; has(`/encoder.${i}/conv/Conv`); i++) {
    const p = `/encoder.${i}/`;
    const c = conv(p + "conv/Conv");
    if (c.dims[2] !== 8 || c.dims[3] !== 1 || c.strides[0] !== 4 || c.strides[1] !== 1 || c.pads[0] !== 2 || c.pads[2] !== 2 || c.pads[1] || c.pads[3]) fail(p + " conv shape");
    gelu(p); geluTail(p + "Add", p + "Mul", p + "Mul_1");
    const dc = dconv(p + "dconv/");
    const rw = conv(p + "rewrite/Conv");
    node(p + "Sigmoid", "Sigmoid"); node(p + "Mul_2", "Mul");
    const Cmid = c.dims[0], Ci = c.dims[1], Co = rw.dims[0] / 2;
    if (rw.dims[0] % 2 !== 0 || rw.dims[1] !== Cmid || rw.dims[2] !== 1 || rw.dims[3] !== 1) fail(p + " rewrite shape");
    enc.push({ Ci, Cmid, Co, w: c.w, b: c.b, dconv: dc, rw: rw.w, rb: rw.b });
    claimPrefix(p);
  }
  if (enc.length !== 4) fail(`${enc.length} encoder levels`);
  if (enc[0].Ci !== 4 || F % 256) fail("encoder 0");
  // frequency embedding: Add of a [1, C0, F/4, 1] constant to encoder 0's output
  const e0out = byName.get("/encoder.0/Mul_2").outputs[0];
  const feAdd = (consumers.get(e0out) || []).find((n) => n.op === "Add");
  if (!feAdd) fail("no frequency embedding");
  claimed.add(feAdd);
  const fe = constOf(feAdd);
  if (fe.length !== enc[0].Co * F / 4) fail("frequency embedding size");
  const freqEmb = Float32Array.from(fe);

  // bottleneck
  const Fr = F / 256, Cb = enc[3].Co;
  let bot = null;
  if (has("/up_proj/MatMul")) {
    const up = W(node("/up_proj/MatMul", "MatMul"), 1), upB = constOf(node("/up_proj/Add", "Add"));
    const D = up.dims[1];
    if (up.dims[0] !== Cb) fail("up_proj");
    const lnIn = node("/norm_in/LayerNormalization", "LayerNormalization");
    const lnOut = lnIn.outputs[0];
    const peAdd = (consumers.get(lnOut) || []).find((n) => n.op === "Add");
    if (!peAdd) fail("no positional embedding"); claimed.add(peAdd);
    const pe = Float32Array.from(constOf(peAdd));
    const S = pe.length / D, Tp = S / Fr, tpool = T / Tp;
    if (!Number.isInteger(S) || !Number.isInteger(Tp) || !Number.isInteger(tpool)) fail("token count");
    if (tpool > 1) { const rm = node("/ReduceMean_2", "ReduceMean"); if (String(rm.attrs.axes) !== "-1") fail("time pool axes"); }
    const ln = (n) => ({ w: W(n, 1).f32, b: W(n, 2).f32, eps: n.attrs.epsilon ?? 1e-5 });
    const layers = [];
    for (let l = 0; has(`/bot_layers.${l}/norm1/LayerNormalization`); l++) {
      const p = `/bot_layers.${l}/`;
      const ln1 = ln(node(p + "norm1/LayerNormalization", "LayerNormalization"));
      const qkv = W(node(p + "MatMul", "MatMul"), 1), qkvB = Float32Array.from(constOf(node(p + "Add", "Add")));
      const rs = cst(node(p + "Reshape", "Reshape").inputs[1]);
      const H = rs ? rs[3] : 0, dh = rs ? rs[4] : 0;
      if (H * dh !== D || qkv.dims[0] !== D || qkv.dims[1] !== 3 * D) fail(p + " attention shape");
      const qScale = constOf(node(p + "Mul", "Mul"))[0];
      if (Math.abs(qScale - 1 / Math.sqrt(dh)) > 1e-6) fail(p + " q scale " + qScale);
      node(p + "MatMul_1", "MatMul"); const sm = node(p + "Softmax", "Softmax"); if ((sm.attrs.axis ?? -1) !== -1 && sm.attrs.axis !== 3) fail("softmax axis"); node(p + "MatMul_2", "MatMul");
      const out = W(node(p + "out_proj/MatMul", "MatMul"), 1), outB = Float32Array.from(constOf(node(p + "out_proj/Add", "Add")));
      const g1 = Float32Array.from(constOf(node(p + "Mul_1", "Mul"))); node(p + "Add_1", "Add");
      const ln2 = ln(node(p + "norm2/LayerNormalization", "LayerNormalization"));
      const l1 = W(node(p + "linear1/MatMul", "MatMul"), 1), l1B = Float32Array.from(constOf(node(p + "linear1/Add", "Add")));
      gelu(p); geluTail(p + "Add_2", p + "Mul_2", p + "Mul_3");
      const l2 = W(node(p + "linear2/MatMul", "MatMul"), 1), l2B = Float32Array.from(constOf(node(p + "linear2/Add", "Add")));
      const g2 = Float32Array.from(constOf(node(p + "Mul_4", "Mul"))); node(p + "Add_3", "Add");
      const no = groupNorm1(p + "norm_out/");
      const Hf = l1.dims[1];
      if (l1.dims[0] !== D || l2.dims[0] !== Hf || l2.dims[1] !== D || out.dims[0] !== D || out.dims[1] !== D) fail(p + " shapes");
      layers.push({ ln1, qkv: qkv.f32, qkvB, H, dh, out: out.f32, outB, g1, ln2, l1: l1.f32, l1B, Hf, l2: l2.f32, l2B, g2, no });
      claimPrefix(p);
    }
    if (!layers.length) fail("no transformer layers");
    const down = W(node("/down_proj/MatMul", "MatMul"), 1), downB = Float32Array.from(constOf(node("/down_proj/Add", "Add")));
    if (down.dims[0] !== D || down.dims[1] !== Cb) fail("down_proj");
    bot = { D, S, Tp, Fr, tpool, up: up.f32, upB: Float32Array.from(upB), lnIn: ln(lnIn), pe, layers, down: down.f32, downB };
  } else {
    bot = null;
  }

  // decoder
  const dec = [];
  for (let j = 0; has(`/decoder.${j}/rewrite/Conv`); j++) {
    const p = `/decoder.${j}/`;
    node(p + "Add", "Add");                         // + skip
    const rw = conv(p + "rewrite/Conv");
    const rk = rw.dims[2];
    const wantPad = rk === 3 ? "1,1,1,1" : "0,0,0,0";
    if ((rk !== 3 && rk !== 1) || rw.dims[3] !== rk || String(rw.pads || [0,0,0,0]) !== wantPad || String(rw.strides || [1, 1]) !== "1,1") fail(p + " rewrite shape");
    node(p + "Sigmoid", "Sigmoid"); node(p + "Mul", "Mul");
    const dc = dconv(p + "dconv/");
    const ct = node(p + "conv_tr/ConvTranspose", "ConvTranspose");
    const cw = W(ct, 1), cb = W(ct, 2).f32;
    if (cw.dims[2] !== 8 || cw.dims[3] !== 1 || String(ct.attrs.strides) !== "4,1" || (ct.attrs.pads || []).some((v) => v) || (ct.attrs.group ?? 1) !== 1) fail(p + " conv_tr");
    const sl = node(p + "Slice", "Slice");
    const st = cst(sl.inputs[1]), en = cst(sl.inputs[2]), ax = cst(sl.inputs[3]);
    if (!st || st[0] !== 2 || !en || en[0] !== -2 || !ax || (ax[0] !== 2 && ax[0] !== -2)) fail(p + " crop");
    const last = !has(`/decoder.${j + 1}/rewrite/Conv`);
    if (!last) { gelu(p); geluTail(p + "Add_1", p + "Mul_1", p + "Mul_2"); }
    const Ci = rw.dims[1], C = rw.dims[0] / 2;
    if (rw.dims[0] % 2 !== 0 || cw.dims[0] !== C) fail(p + " channels");
    dec.push({ Ci, C, Co: cw.dims[1], rk, rw: rw.w, rb: rw.b, dconv: dc, tw: cw.f32, tb: cb, last });
    claimPrefix(p);
  }
  if (dec.length !== 4 || dec[3].Co !== 4) fail("decoder");
  for (let j = 0; j < 4; j++) if (dec[j].Ci !== enc[3 - j].Co || (j < 3 && dec[j].Co !== enc[3 - j].Ci)) fail("decoder channels");
  // output: (h * std + mean) * 64
  const outNode = producer.get(g.outputs[0].name);
  if (!outNode || outNode.op !== "Mul") fail("output isn't a Mul");
  claimed.add(outNode);
  if (Math.abs(constOf(outNode)[0] - 64) > 1e-9) fail("output scale");
  const addMean = producer.get(outNode.inputs.find((i) => !g.inits.has(i))), mulStd = addMean && producer.get(addMean.inputs.find((i) => producer.get(i)?.op === "Mul"));
  if (!addMean || addMean.op !== "Add" || !addMean.inputs.includes(byName.get("/ReduceMean").outputs[0])) fail("output mean");
  if (!mulStd || !mulStd.inputs.includes(byName.get("/Sqrt").outputs[0])) fail("output std");
  claimed.add(addMean); claimed.add(mulStd);
  for (const n of g.nodes) if (n.name.startsWith("/") && !n.name.slice(1).includes("/") && SHAPE_OPS.has(n.op)) claimed.add(n);
  // shape arithmetic (Shape -> Mul / Equal / Where ...) only ever touches static values
  const stat = new Set(g.inits.keys());
  for (const n of g.nodes) {
    if (n.op === "Shape" || n.inputs.every((i) => !i || stat.has(i))) { for (const o of n.outputs) stat.add(o); claimed.add(n); }
  }
  const stray = g.nodes.filter((n) => !claimed.has(n));
  if (stray.length) fail(`${stray.length} nodes not understood, e.g. ${stray.slice(0, 4).map((n) => n.op + " " + n.name).join(", ")}`);
  return { F, T, inScale, epsVar, epsStd, enc, freqEmb, bot, dec, chs: enc.map((e) => e.Co) };
}

// FLOPs per chunk by module class (for profiling summaries)
export function flopsOf(m) {
  const { T } = m; let f = { encConv: 0, rewrite: 0, dconv: 0, attnProj: 0, attn: 0, ffn: 0, decConv3: 0, convT: 0 };
  let Fr = m.F;
  for (const e of m.enc) {
    Fr /= 4;
    const Cm = e.Cmid ?? e.Co;
    f.encConv += 2 * Cm * e.Ci * 8 * Fr * T; f.rewrite += 2 * 2 * e.Co * Cm * Fr * T;
    if (e.dconv) for (const l of e.dconv) f.dconv += 2 * Fr * T * (l.Hd * l.C * 3 + 2 * l.C * l.Hd);
  }
  const b = m.bot;
  if (b) {
    f.attnProj += 2 * b.S * b.D * Math.max(m.chs[3], 1) * 2;
    for (const l of b.layers) { f.attnProj += 2 * b.S * b.D * (4 * b.D); f.attn += 2 * 2 * b.S * b.S * b.D; f.ffn += 2 * 2 * b.S * b.D * l.Hf; }
  }
  for (const d of m.dec) {
    const Ci = d.Ci ?? d.C, rk = d.rk ?? 3;
    f.decConv3 += 2 * 2 * d.C * Ci * rk * rk * Fr * T;
    if (d.dconv) for (const l of d.dconv) f.dconv += 2 * Fr * T * (l.Hd * l.C * 3 + 2 * l.C * l.Hd);
    f.convT += 2 * d.C * d.Co * 8 * Fr * T; Fr *= 4;
  }
  f.total = Object.values(f).reduce((a, v) => a + v, 0);
  return f;
}
