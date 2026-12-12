# static.py in.onnx out.onnx : batch dim -> 1, shape inference, onnxsim (folds Shape/ConvTranspose output-shape chains)
import sys, onnx, onnxsim
m = onnx.load(sys.argv[1])
for v in list(m.graph.input) + list(m.graph.output):
    for d in v.type.tensor_type.shape.dim:
        if not d.dim_value: d.ClearField("dim_param"); d.dim_value = 1
m, ok = onnxsim.simplify(m); print("onnxsim ok", ok)
onnx.save(m, sys.argv[2])
