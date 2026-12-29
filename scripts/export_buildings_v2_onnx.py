import sys
from pathlib import Path

import numpy as np
import onnxruntime
import segmentation_models_pytorch as smp
import torch

# usage: export_buildings_v2_onnx.py <FLAIR-INC_rgb_12cl_resnet34-unet_weights.pth> <output.onnx>
WEIGHTS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
TILE = 512
CLASSES = 19
TRAINED_CLASSES = 12
WEIGHT_PREFIX = "model.seg_model."
LARGEST_DIFFERENCE = 0.001

state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
state = {
    name.removeprefix(WEIGHT_PREFIX): value
    for name, value in state.items()
    if name.startswith(WEIGHT_PREFIX)
}
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=CLASSES)
model.load_state_dict(state)
model.eval()

example = torch.randn(1, 3, TILE, TILE)
with torch.no_grad():
    all_classes = model(example).numpy()

head = model.segmentation_head[0]
trained = torch.nn.Conv2d(head.in_channels, TRAINED_CLASSES, head.kernel_size, padding=head.padding)
trained.weight.data = head.weight.data[:TRAINED_CLASSES].clone()
trained.bias.data = head.bias.data[:TRAINED_CLASSES].clone()
model.segmentation_head[0] = trained

torch.onnx.export(
    model,
    example,
    str(OUT),
    input_names=["image"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,
)

exported = onnxruntime.InferenceSession(str(OUT)).run(None, {"image": example.numpy()})[0]
difference = float(np.abs(exported - all_classes[:, :TRAINED_CLASSES]).max())
if difference > LARGEST_DIFFERENCE:
    raise SystemExit(f"the ONNX output differs from PyTorch by {difference}")
print("wrote", OUT, exported.shape, OUT.stat().st_size, "bytes, largest difference", difference)
