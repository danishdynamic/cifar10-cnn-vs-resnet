"""Save and reload trained models (.pt for PyTorch, .onnx for serving)."""
import json

import numpy as np
import torch

from . import config as C
from .models import build_custom, build_resnet18


def export_model(model, name, arch, test_acc):
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.save(model.state_dict(), C.MODEL_DIR / f"{name}.pt")
    dummy = torch.rand(1, 3, 32, 32)
    onnx_path = C.MODEL_DIR / f"{name}.onnx"
    kwargs = dict(input_names=["image"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:  # newer PyTorch: pick the classic exporter explicitly
        torch.onnx.export(model, dummy, onnx_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, onnx_path, **kwargs)
    meta = {"name": name, "arch": arch, "size": model.size, "classes": C.CLASSES,
            "input": "float32 NCHW, RGB, 32x32, scaled to [0, 1]",
            "test_acc": test_acc, "fast_run": C.FAST_RUN}
    (C.MODEL_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print("Saved", name, "to", C.MODEL_DIR)


def load_model(name):
    meta = json.loads((C.MODEL_DIR / f"{name}.json").read_text())
    if meta["arch"] == "simple_cnn":
        model = build_custom()
    else:
        model = build_resnet18(pretrained=False, size=meta["size"])
    model.load_state_dict(torch.load(C.MODEL_DIR / f"{name}.pt", map_location="cpu",
                                     weights_only=True))
    return model.eval()


def check_onnx(model, name):
    """PyTorch and ONNX Runtime should give (almost) the same numbers."""
    import onnxruntime as ort
    x = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        expected = model.cpu().eval()(x).numpy()
    session = ort.InferenceSession(str(C.MODEL_DIR / f"{name}.onnx"),
                                   providers=["CPUExecutionProvider"])
    got = session.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    print(f"{name}: max difference PyTorch vs ONNX = {diff:.2e}")
    assert diff < 1e-2, "ONNX export does not match PyTorch"
