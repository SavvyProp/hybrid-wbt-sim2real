import onnxruntime as ort
import numpy as np
import onnx
session = ort.InferenceSession("data/ft/accad_W2K/policy.onnx")

model = onnx.load("data/ft/accad_W2K/policy.onnx")
metadata_dict = {p.key: p.value for p in model.metadata_props}


print(session)

for inp in session.get_inputs():
    print("input:", inp.name, inp.shape, inp.type)

for out in session.get_outputs():
    print("output:", out.name, out.shape, out.type)

print(dir(session))
print(dir(session.get_modelmeta()))
print(int(metadata_dict["seq_len"]))