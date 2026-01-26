import onnxruntime as ort
import onnx
from onnx import numpy_helper
import numpy as np

session = ort.InferenceSession("policy/PD_CMU_49_20.onnx")

print(session)

for inp in session.get_inputs():
    print("input:", inp.name, inp.shape, inp.type)

for out in session.get_outputs():
    print("output:", out.name, out.shape, out.type)

model_path = "policy/PD_CMU_49_20.onnx"
model = onnx.load(model_path)
graph = model.graph

print("\n=== Initializers (weights) ===")
print("count:", len(graph.initializer))

for init in graph.initializer:
    # init is a TensorProto
    arr = numpy_helper.to_array(init)  # converts to numpy
    print(f"{init.name:60s} shape={tuple(arr.shape)!s:20s} dtype={arr.dtype}")
    # If you also want a small preview:
    # flat = arr.reshape(-1)
    # print("  preview:", flat[:8])