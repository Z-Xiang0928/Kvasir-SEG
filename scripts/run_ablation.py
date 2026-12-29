from pathlib import Path
import argparse
import json
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from train import train
from eval import evaluate
from src.engine import ROOT
from src.utils.health import check_result
from src.utils.visualize import figures, infer


def validate(root, cfg):
    folder = root/cfg["name"]
    history = pd.read_csv(folder/"history.csv")
    if history.epoch.tolist() != list(range(1, cfg["epochs"]+1)) or not all(
            math.isfinite(v) for v in history.values.flat):
        raise ValueError(folder)
    if not history[["val_dice", "val_iou"]].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Invalid validation metrics")
    for key in ("last", "best"):
        state = torch.load(folder/(key+".pt"), map_location="cpu", weights_only=True)
        if state["cfg"] != cfg or not state["model"]:
            raise ValueError(key)
        if key == "last" and state["epoch"] != cfg["epochs"]:
            raise ValueError(key)
        if key == "best" and history.val_dice.iloc[state["epoch"]-1] != history.val_dice.max():
            raise ValueError(key)
        del state
    row = json.loads((folder/"test_metrics.json").read_text())
    if row["tta"] or row["n"] != min(100, cfg.get("limit", 100)):
        raise ValueError(row)
    for k in ("dice", "iou", "precision", "recall", "specificity"):
        if not 0 <= row[k] <= 1:
            raise ValueError(row)
    for k in ("Params(M)", "ms", "FPS"):
        if not math.isfinite(row[k]) or row[k] <= 0:
            raise ValueError(row)
    if "limit" not in cfg:
        if history.val_dice.max() <= 0:
            raise RuntimeError("No valid validation checkpoint")
        check_result(row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--amp", choices=["bf16", "fp32"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mini", action="store_true", help="Small integration test")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output / "mini" if args.mini else args.output
    configs = [yaml.safe_load(p.read_text()) for p in sorted(Path("configs").glob("exp*.yaml"))]
    if len(configs) != 5:
        raise RuntimeError("Expected five experiments")
    from scripts.summarize import NAMES, summarize
    if [cfg["name"] for cfg in configs] != NAMES:
        raise ValueError("Experiment names/order mismatch")
    if not args.resume and root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    names, rows = [], []
    for cfg in configs:
        if args.mini:
            cfg.update(size=96, batch_size=2, epochs=2, limit=6, num_workers=0, amp="fp32")
        if args.amp:
            cfg["amp"] = args.amp
        if args.batch_size is not None:
            cfg["batch_size"] = args.batch_size
        name = cfg["name"]
        names.append(name)
        folder = root/name
        if not (args.resume and (folder/"test_metrics.json").exists()
                and (folder/"history.csv").is_file()
                and len(pd.read_csv(folder/"history.csv")) == cfg["epochs"]):
            best = train(cfg, root, args.resume)
            evaluate(best)
        rows.append(validate(root, cfg))
        print("EXPERIMENT_OK", name, flush=True)
    figures(root, names)
    for name in names:
        dest = root/name/"demo_vis"
        infer(root/name/"best.pt", "demo_samples/images", "demo_samples/masks", dest)
        for suffix in ("mask","error"):
            if len(list(dest.glob("*_"+suffix+".png"))) != 6:
                raise ValueError(dest)
    # Preserve the original default demo path for the proposed Exp4 model.
    import shutil
    shutil.copytree(root/"exp4_resnet34_cbam_hybrid"/"demo_vis", root/"demo_vis", dirs_exist_ok=True)
    images = [root/f"ablation_{k}.png" for k in ("curves", "qualitative")]
    for suffix in ("mask", "error"):
        paths = sorted((root/"demo_vis").glob("*_"+suffix+".png"))
        if len(paths) != 6:
            raise ValueError(paths)
        images.extend(paths)
    for p in images:
        if cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED) is None:
            raise ValueError(p)
    summarize(root, mini=args.mini)
    print("REPORT_OK", root, flush=True)


if __name__ == "__main__":
    main()
