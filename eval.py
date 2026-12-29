import argparse
import json
import time
from pathlib import Path
import torch
from src.engine import DEVICE, load, predict
from src.datasets.kvasir import loader
from src.utils.metrics import metrics
from src.utils.health import Foreground


@torch.inference_mode()
def evaluate(checkpoint, tta=False, *, output=None, batch_size=None):
    checkpoint = Path(checkpoint)
    model, cfg = load(checkpoint)
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        cfg["batch_size"] = batch_size
    scores = []
    counts = Foreground()
    for x, y in loader("test", cfg):
        prob = predict(model, x.to(DEVICE), cfg, tta)
        if not torch.isfinite(prob).all():
            raise FloatingPointError("test")
        prob = prob.cpu()
        counts.update(prob, y)
        scores.append(metrics(prob, y))
    result = {k: torch.cat([s[k] for s in scores]).mean().item() for k in scores[0]}
    result.update(counts.summary())
    x = x[:1].to(DEVICE)
    for _ in range(3):
        predict(model, x, cfg, tta)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        predict(model, x, cfg, tta)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter()-start)*50
    result.update({"Params(M)": sum(p.numel() for p in model.parameters())/1e6,
                   "ms": ms, "FPS": 1000/ms, "tta": tta, "n": sum(len(s["dice"]) for s in scores)})
    result.update(device=DEVICE.type, precision_mode=cfg["amp"], batch_size=cfg["batch_size"])
    folder = checkpoint.parent if output is None else Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/("test_metrics_tta.json" if tta else "test_metrics.json")
    path.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    print(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    from tempfile import mkdtemp
    if a.output is None:
        root = Path("outputs/evaluation")
        root.mkdir(parents=True, exist_ok=True)
        a.output = Path(mkdtemp(prefix=Path(a.checkpoint).parent.name+"_", dir=root))
    else:
        a.output.mkdir(parents=True, exist_ok=False)
    print("Output:", a.output)
    evaluate(a.checkpoint, a.tta, output=a.output, batch_size=a.batch_size)
