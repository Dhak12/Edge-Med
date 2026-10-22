import os
import torch
import onnx
from monai.networks.nets import DenseNet121

checkpoint_path = os.path.join("checkpoints_rtx4070", "best_model.pt")
onnx_path = os.path.join("checkpoints_rtx4070", "mammography_densenet121.onnx")

if not os.path.isfile(checkpoint_path):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

print("Loading saved trained model...")
model = DenseNet121(
    spatial_dims=2,
    in_channels=3,
    out_channels=3,
    pretrained=False
)

try:
    state_dict = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
except TypeError:
    state_dict = torch.load(checkpoint_path, map_location="cpu")

model.load_state_dict(state_dict)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

print("Exporting model to ONNX...")
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={
        "input": {0: "batch"},
        "logits": {0: "batch"}
    },
    opset_version=17,
    dynamo=False
)

print("Checking ONNX file...")
onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)

print("\nSUCCESS: ONNX export and validation completed.")
print(f"Saved to: {os.path.abspath(onnx_path)}")
print(f"File size: {os.path.getsize(onnx_path) / (1024 * 1024):.2f} MB")
