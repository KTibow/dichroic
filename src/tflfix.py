"""Make a .tflite run whole on LiteRT.js WebGPU (ML Drift). From vocal-frontier work/engine-forms/frameworks/scripts.

    python src/tflfix.py <onnx2tf output dir (for schema_generated.py)> in.tflite out.tflite
"""
# Drop shape_signature and resolve -1 entries in constant SLICE sizes from the op output shape (the WebGPU delegate
# rejects any dynamic tensor).
import sys, numpy as np, flatbuffers
sys.path.insert(0, sys.argv[1]); import schema_generated as S
buf = open(sys.argv[2], "rb").read()
m = S.ModelT.InitFromPackedBuf(buf, 0)
codes = [oc.builtinCode if oc.builtinCode else oc.deprecatedBuiltinCode for oc in m.operatorCodes]
SLICE = S.BuiltinOperator.SLICE
nfix = 0
for sg in m.subgraphs:
    for t in sg.tensors: t.shapeSignature = None
    for op in sg.operators:
        if codes[op.opcodeIndex] != SLICE: continue
        size_t = sg.tensors[op.inputs[2]]; b = m.buffers[size_t.buffer]
        if b.data is None or len(b.data) == 0: continue
        dt = np.int64 if size_t.type == S.TensorType.INT64 else np.int32
        sz = np.frombuffer(bytes(b.data), dt).copy()
        if (sz < 0).any():
            out = sg.tensors[op.outputs[0]].shape; sz = np.array(out, dt); b.data = np.frombuffer(sz.tobytes(), np.uint8); nfix += 1
# ML Drift (LiteRT WebGPU) turns BATCH_MATMUL with a constant RHS into a 1x1 conv and ignores adj_x (onnx2tf folds a
# Transpose into adj_x): wrong output + "Shape mismatch ... convolution1x1". Materialize the transpose instead.
BMM, TR = S.BuiltinOperator.BATCH_MATMUL, S.BuiltinOperator.TRANSPOSE
tr_idx = next((i for i, c in enumerate(codes) if c == TR), None)
nadj = 0
for sg in m.subgraphs:
    ops = []
    for op in sg.operators:
        o = op.builtinOptions
        if codes[op.opcodeIndex] == BMM and o is not None and o.adjX:
            a = sg.tensors[op.inputs[0]]; r = len(a.shape)
            perm = list(range(r - 2)) + [r - 1, r - 2]
            pb = S.BufferT(); pb.data = np.frombuffer(np.array(perm, np.int32).tobytes(), np.uint8); m.buffers.append(pb)
            pt = S.TensorT(); pt.shape = [r]; pt.type = S.TensorType.INT32; pt.buffer = len(m.buffers) - 1; pt.name = (a.name or b"").decode() + "_adjx_perm" if isinstance(a.name, bytes) else str(a.name) + "_adjx_perm"
            at = S.TensorT(); at.shape = [int(x) for x in a.shape[:-2]] + [int(a.shape[-1]), int(a.shape[-2])]; at.type = a.type
            eb = S.BufferT(); m.buffers.append(eb); at.buffer = len(m.buffers) - 1; at.name = pt.name.replace("_perm", "")
            sg.tensors += [pt, at]
            t = S.OperatorT(); t.opcodeIndex = tr_idx; t.inputs = [op.inputs[0], len(sg.tensors) - 2]; t.outputs = [len(sg.tensors) - 1]
            t.builtinOptionsType = S.BuiltinOptions.TransposeOptions; t.builtinOptions = S.TransposeOptionsT()
            ops.append(t); op.inputs = [len(sg.tensors) - 1] + [int(i) for i in op.inputs[1:]]; o.adjX = False; nadj += 1
        ops.append(op)
    sg.operators = ops
print("adj_x materialized", nadj)
bld = flatbuffers.Builder(len(buf) + 1024); bld.Finish(m.Pack(bld), file_identifier=b"TFL3")
open(sys.argv[3], "wb").write(bld.Output()); print("slice sizes fixed", nfix)
