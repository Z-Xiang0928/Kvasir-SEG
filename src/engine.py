from pathlib import Path
import warnings
import torch
from src.models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path("outputs")


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["cfg"].copy()
    if DEVICE.type == "cpu":
        cfg["amp"] = "fp32"
    elif cfg["amp"] == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        warnings.warn("Native BF16 unavailable: using FP32 for inference", RuntimeWarning)
        cfg["amp"] = "fp32"
        cfg["batch_size"] = min(2, cfg["batch_size"])
    model = build_model(dict(cfg, pretrained=False))
    model.load_state_dict(state["model"])
    return model.to(DEVICE).eval(), cfg


def forward(model, x, cfg):
    enabled = DEVICE.type == "cuda" and cfg["amp"] == "bf16"
    if enabled and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 required")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
        y = model(x)
    if enabled and y.dtype != torch.bfloat16:
        raise RuntimeError(y.dtype)
    return y.float()


@torch.inference_mode()
def predict(model, x, cfg, tta=False):
    prob = forward(model, x, cfg).sigmoid()
    if tta:
        for dim in (2, 3):
            prob += forward(model, x.flip(dim), cfg).sigmoid().flip(dim)
        prob /= 3
    return prob
