// Minimal ONNX (protobuf) reader: enough of ModelProto for an inference graph. Weights may sit in the graph (raw_data,
// float_data) or in the external-data file the site splits off (location/offset/length into `data`).
// Returns { nodes: [{op, name, inputs, outputs, attrs}], inits: Map(name -> {dims, dtype, f32: Float32Array}), inputs, outputs }.

function reader(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 0;
  // Up to 64 bits. Negative int64s are 10-byte varints; those are returned already negative (sint below is then a no-op),
  // since 2^64 - k doesn't survive a double.
  const varint = () => {
    let x = 0, mul = 1, b, n = 0;
    const s = p;
    do { b = u8[p++]; x += (b & 0x7f) * mul; mul *= 128; n++; } while (b & 0x80);
    if (n >= 10) {
      let v = 0n, sh = 0n;
      for (let q = s; q < p; q++) { v |= BigInt(u8[q] & 0x7f) << sh; sh += 7n; }
      v = BigInt.asIntN(64, v);
      return Number(v);
    }
    return x;
  };
  return {
    u8, dv,
    get pos() { return p; }, set pos(v) { p = v; },
    varint,
    sint() { return varint(); },
    fields(end, cb) {                   // cb(fieldNo, wireType, readValue)
      while (p < end) {
        const key = varint(), f = Math.floor(key / 8), wt = key & 7;
        if (wt === 0) cb(f, wt, varint());
        else if (wt === 1) { cb(f, wt, dv.getFloat64(p, true)); p += 8; }
        else if (wt === 5) { cb(f, wt, dv.getFloat32(p, true)); p += 4; }
        else if (wt === 2) { const len = varint(), s = p; cb(f, wt, { start: s, end: s + len }); p = s + len; }
        else throw new Error("onnx: unsupported wire type " + wt);
      }
    },
  };
}

const td = new TextDecoder();

function f16ToF32Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

export function parseOnnx(bytes, data) {
  const r = reader(bytes);
  const dataU8 = data ? new Uint8Array(data) : null;
  const str = (v) => td.decode(r.u8.subarray(v.start, v.end));

  function packedInts(v, out) { const save = r.pos; r.pos = v.start; while (r.pos < v.end) out.push(r.sint()); r.pos = save; }
  function packedFloats(v, out) { for (let q = v.start; q < v.end; q += 4) out.push(r.dv.getFloat32(q, true)); }

  function tensor(v) {
    const t = { dims: [], dtype: 0, name: "", raw: null, floats: [], ints: [], ext: {} };
    r.fields(v.end, (f, wt, x) => {
      if (f === 1) { if (wt === 2) packedInts(x, t.dims); else t.dims.push(x); }
      else if (f === 2) t.dtype = x;
      else if (f === 4) { if (wt === 2) packedFloats(x, t.floats); else t.floats.push(x); }
      else if (f === 7) { if (wt === 2) packedInts(x, t.ints); else t.ints.push(x); }
      else if (f === 8) t.name = str(x);
      else if (f === 9) t.raw = r.u8.slice(x.start, x.end);
      else if (f === 13) { let k = "", val = ""; r.pos = x.start; r.fields(x.end, (g, _w, y) => { if (g === 1) k = str(y); else if (g === 2) val = str(y); }); t.ext[k] = val; }
    });
    const n = t.dims.reduce((a, b) => a * b, 1);
    let bytesOf = t.raw;
    if (!bytesOf && t.ext.location) {
      if (!dataU8) throw new Error("onnx: weights are external but no data file was given");
      const off = +(t.ext.offset || 0), len = +(t.ext.length || n * (t.dtype === 10 ? 2 : t.dtype === 7 ? 8 : 4));
      bytesOf = dataU8.slice(off, off + len);
    }
    let f32 = null, i64 = null;
    if (t.dtype === 1) f32 = bytesOf ? new Float32Array(bytesOf.buffer.slice(bytesOf.byteOffset, bytesOf.byteOffset + 4 * n)) : Float32Array.from(t.floats);
    else if (t.dtype === 10) f32 = bytesOf ? f16ToF32Array(new Uint16Array(bytesOf.buffer.slice(bytesOf.byteOffset, bytesOf.byteOffset + 2 * n))) : f16ToF32Array(Uint16Array.from(t.ints));
    else if (t.dtype === 7) i64 = bytesOf ? Array.from(new BigInt64Array(bytesOf.buffer.slice(bytesOf.byteOffset, bytesOf.byteOffset + 8 * n)), Number) : t.ints;
    return { name: t.name, dims: t.dims, dtype: t.dtype, f32, i64 };
  }

  function attribute(v) {
    const a = { name: "", f: null, i: null, s: null, floats: [], ints: [], t: null };
    r.fields(v.end, (f, wt, x) => {
      if (f === 1) a.name = str(x);
      else if (f === 2) a.f = x;
      else if (f === 3) a.i = x;
      else if (f === 4) a.s = str(x);
      else if (f === 5) { const s = r.pos; r.pos = x.start; a.t = tensor(x); r.pos = s; }
      else if (f === 7) { if (wt === 2) packedFloats(x, a.floats); else a.floats.push(x); }
      else if (f === 8) { if (wt === 2) packedInts(x, a.ints); else a.ints.push(x); }
    });
    return a;
  }

  function node(v) {
    const n = { op: "", name: "", inputs: [], outputs: [], attrs: {}, domain: "" };
    r.fields(v.end, (f, _wt, x) => {
      if (f === 1) n.inputs.push(str(x));
      else if (f === 2) n.outputs.push(str(x));
      else if (f === 3) n.name = str(x);
      else if (f === 4) n.op = str(x);
      else if (f === 7) n.domain = str(x);
      else if (f === 5) {
        const s = r.pos; r.pos = x.start; const a = attribute(x); r.pos = s;
        n.attrs[a.name] = a.ints.length ? a.ints : a.floats.length ? a.floats : a.i !== null ? a.i : a.f !== null ? a.f : a.s !== null ? a.s : a.t;
      }
    });
    return n;
  }

  function valueInfo(v) {
    let name = "";
    const dims = [];
    r.fields(v.end, (f, _wt, x) => {
      if (f === 1) name = str(x);
      else if (f === 2) {               // TypeProto -> tensor_type (1) -> shape (2) -> dim (1) -> dim_value (1) | dim_param (2)
        r.pos = x.start;
        r.fields(x.end, (g, _w, y) => { if (g !== 1) return; r.pos = y.start;
          r.fields(y.end, (h, _w2, z) => { if (h !== 2) return; r.pos = z.start;
            r.fields(z.end, (k, _w3, d) => { if (k !== 1) return; let val = null; r.pos = d.start;
              r.fields(d.end, (j, _w4, q) => { if (j === 1) val = q; else if (j === 2) val = str(q); }); dims.push(val); }); }); });
      }
    });
    return { name, dims };
  }

  let graph = null;
  r.fields(r.u8.length, (f, _wt, x) => { if (f === 7) graph = x; });
  if (!graph) throw new Error("onnx: no graph");
  const out = { nodes: [], inits: new Map(), inputs: [], outputs: [] };
  r.pos = graph.start;
  r.fields(graph.end, (f, _wt, x) => {
    const s = r.pos; r.pos = x.start;
    if (f === 1) out.nodes.push(node(x));
    else if (f === 5) { const t = tensor(x); out.inits.set(t.name, t); }
    else if (f === 11) out.inputs.push(valueInfo(x));
    else if (f === 12) out.outputs.push(valueInfo(x));
    r.pos = s;
  });
  // Constant nodes become initializers
  for (const n of out.nodes) if (n.op === "Constant" && n.attrs.value) out.inits.set(n.outputs[0], { ...n.attrs.value, name: n.outputs[0] });
  out.nodes = out.nodes.filter((n) => n.op !== "Constant");
  out.inputs = out.inputs.filter((i) => !out.inits.has(i.name));
  return out;
}
