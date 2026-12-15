"""Count a model's multiply-adds per chunk (billions) from its ONNX graph: the `gmac` numbers in results/models.json.

    python src/count_macs.py dist/HTD_8k_d1/model.onnx ...
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper
def gmac(p):
    m = onnx.shape_inference.infer_shapes(onnx.load(p), data_prop=True); g = m.graph
    s = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.value_info, *g.input, *g.output]}
    s.update({i.name: list(i.dims) for i in g.initializer})
    for n in g.node:
        if n.op_type == "Constant": s[n.output[0]] = list(numpy_helper.to_array(n.attribute[0].t).shape) if n.attribute[0].HasField("t") else []
    t, miss, by = 0, 0, {}
    for n in g.node:
        if n.op_type not in ("Conv", "ConvTranspose", "MatMul", "Gemm"): continue
        a, b, o = (s.get(x, []) for x in (n.input[0], n.input[1], n.output[0]))
        if not a or not b or not o or 0 in o or 0 in a: miss += 1; continue
        if n.op_type == "Conv": c = np.prod(o) * np.prod(b[1:])
        elif n.op_type == "ConvTranspose": c = np.prod(a) * np.prod(b[1:])
        else: c = np.prod(o) * a[-1]
        t += float(c); by[n.op_type] = by.get(n.op_type, 0) + float(c) / 1e9
    return t / 1e9, miss, {k: round(v, 1) for k, v in by.items()}, [(i.name, s[i.name]) for i in g.input if i.name not in {x.name for x in g.initializer}]
for p in sys.argv[1:]: print(p.split("/")[-2:], gmac(p))
