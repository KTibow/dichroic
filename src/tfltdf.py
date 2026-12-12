# tfltdf.py schema_dir in.tflite out.tflite [relu] [ntc]
# LiteRT's WebGPU delegate (ML Drift) only runs BATCH_MATMUL with a constant RHS, as a 1x1 conv over the last ("channel")
# axis, so MDX's frequency MatMuls need F last. onnx2tf gets there with NHWC->NCHW transposes ([1,T,F,C] -> [1,C,T,F]).
#  relu: fold each "CONV_2D -> TRANSPOSE -> RELU" into the conv's fused activation (RELU then runs before the transpose).
#  ntc : use [1,T,C,F] (perm 0,1,3,2: a per-frame 2D transpose) instead of [1,C,T,F] for the TDF blocks; BN constants
#        [1,C,1,1] become [C,1].
import sys, numpy as np, flatbuffers
sys.path.insert(0, sys.argv[1]); import schema_generated as S
buf = open(sys.argv[2], "rb").read(); m = S.ModelT.InitFromPackedBuf(buf, 0)
codes = [oc.builtinCode if oc.builtinCode else oc.deprecatedBuiltinCode for oc in m.operatorCodes]
B = S.BuiltinOperator; sg = m.subgraphs[0]; T = sg.tensors; opts = set(sys.argv[4:])
const = lambda i: i >= 0 and T[i].buffer and m.buffers[T[i].buffer].data is not None and len(m.buffers[T[i].buffer].data) > 0
def arr(i):
    t = T[i]; dt = {S.TensorType.FLOAT32: np.float32, S.TensorType.INT32: np.int32}[t.type]
    return np.frombuffer(bytes(m.buffers[t.buffer].data), dt).reshape([int(d) for d in t.shape])
def new_const(a, like):
    b = S.BufferT(); b.data = np.frombuffer(np.ascontiguousarray(a).tobytes(), np.uint8); m.buffers.append(b)
    t = S.TensorT(); t.shape = list(a.shape); t.type = like; t.buffer = len(m.buffers) - 1; t.name = f"tdf_c{len(T)}"; T.append(t); return len(T) - 1
ops = sg.operators
cons = {}
for k, op in enumerate(ops):
    for i in op.inputs: cons.setdefault(int(i), []).append(k)
prod = {int(o): k for k, op in enumerate(ops) for o in op.outputs}
drop, nrelu, nperm, nbn = set(), 0, 0, 0
if "relu" in opts:
    for k, op in enumerate(ops):
        if codes[op.opcodeIndex] != B.RELU: continue
        t_in = int(op.inputs[0]); tk = prod.get(t_in)
        if tk is None or codes[ops[tk].opcodeIndex] != B.TRANSPOSE or len(cons[t_in]) != 1: continue
        c_out = int(ops[tk].inputs[0]); ck = prod.get(c_out)
        if ck is None or codes[ops[ck].opcodeIndex] != B.CONV_2D or len(cons[c_out]) != 1: continue
        o = ops[ck].builtinOptions
        if o.fusedActivationFunction != S.ActivationFunctionType.NONE: continue
        o.fusedActivationFunction = S.ActivationFunctionType.RELU
        # the transpose now feeds the RELU's consumers directly
        ops[tk].outputs = [int(op.outputs[0])]; drop.add(k); nrelu += 1
if "ntc" in opts:
    conv = set()   # tensors re-laid out from [1,C,T,F] to [1,T,C,F]
    for k, op in enumerate(ops):
        if k in drop: continue
        c = codes[op.opcodeIndex]; ins = [int(i) for i in op.inputs]; outs = [int(i) for i in op.outputs]
        if c == B.TRANSPOSE and const(ins[1]):
            p = [int(v) for v in arr(ins[1])]
            if p == [0, 3, 1, 2]:                     # [1,T,F,C] -> [1,C,T,F]  becomes -> [1,T,C,F]
                op.inputs = [ins[0], new_const(np.array([0, 1, 3, 2], np.int32), S.TensorType.INT32)]
                sh = [int(d) for d in T[outs[0]].shape]; T[outs[0]].shape = [sh[0], sh[2], sh[1], sh[3]]; conv.add(outs[0]); nperm += 1
            elif ins[0] in conv:                          # NCHW axis j now sits at [0,2,1,3][j]
                q = [[0, 2, 1, 3][j] for j in p]
                op.inputs = [ins[0], new_const(np.array(q, np.int32), S.TensorType.INT32)]; nperm += 1
            continue
        if any(i in conv for i in ins):
            if c not in (B.RELU, B.ADD, B.MUL, B.SUB, B.BATCH_MATMUL): raise SystemExit(f"op {c} on converted tensor")
            new_in = []; Cn = next(int(T[j].shape[2]) for j in ins if j in conv)   # [1,T,C,F] after the rewrite
            for i in ins:
                if const(i) and T[i].shape is not None and len(T[i].shape) == 4:
                    a = arr(i)
                    if a.shape[0] == 1 and a.shape[2] == 1 and a.shape[3] == 1: i = new_const(a.reshape(-1, 1).astype(np.float32), S.TensorType.FLOAT32)
                    elif a.shape[:3] == (1, 1, 1) and a.shape[3] == Cn:
                        # onnx2tf bug: when C == F (e.g. [1,192,64,192]) it lays the folded BatchNorm constant out as
                        # [1,1,1,C], i.e. along F in this NCHW region (native SNR 15.7 dB on g35a32); it is per-C
                        i = new_const(a.reshape(-1, 1).astype(np.float32), S.TensorType.FLOAT32); nbn += 1
                    else: raise SystemExit(f"const {a.shape}")
                new_in.append(i)
            op.inputs = new_in
            sh = [int(d) for d in T[outs[0]].shape]; T[outs[0]].shape = [sh[0], sh[2], sh[1], sh[3]]; conv.add(outs[0])
sg.operators = [op for k, op in enumerate(ops) if k not in drop]
for t in T: t.shapeSignature = None
print(f"relu fused {nrelu}, transposes re-permuted {nperm}, C==F BN consts fixed {nbn}, ops {len(sg.operators)}")
bld = flatbuffers.Builder(len(buf) + 4096); bld.Finish(m.Pack(bld), file_identifier=b"TFL3"); open(sys.argv[3], "wb").write(bld.Output())
