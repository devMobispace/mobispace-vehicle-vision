# export_onnx.py — export an already-trained model to ONNX (no retraining)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
import torch
import torch.nn as nn
import torchvision.models as models

#  paths / settings 
DATA_DIR   = Path(r"")      # class folders
MODEL_PATH = Path(r"")           # trained weights (finetune or baseline)
OUT_PATH   = Path(r"")    # output ONNX file
BASE_MODEL = "efficientnet_b0"   # or "efficientnet_b2"
INPUT_SIZE = 256                 # use 256 for finetune, 224 for baseline

classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
num_classes = len(classes)

# build model head to match your classes
if BASE_MODEL == "efficientnet_b2":
    try:
        weights = models.EfficientNet_B2_Weights.DEFAULT
        model = models.efficientnet_b2(weights=weights)
    except AttributeError:
        model = models.efficientnet_b2(pretrained=True)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
else:
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    except AttributeError:
        model = models.efficientnet_b0(pretrained=True)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

state = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state)
model.eval()

dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
torch.onnx.export(
    model, dummy, OUT_PATH,
    input_names=["input"], output_names=["output"],
    dynamic_axes={"input": {0:"batch"}, "output": {0:"batch"}},
    opset_version=13,
    dynamo=False,        # <- avoids the new exporter that needs onnxscript
)
print(f"Exported ONNX to {OUT_PATH}")
