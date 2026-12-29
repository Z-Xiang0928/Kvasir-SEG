import argparse
import math
from pathlib import Path
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from src.datasets.kvasir import loader
from src.engine import DEVICE, ROOT, forward, save
from src.losses.seg_losses import build_loss
from src.models import build_model
from src.utils.metrics import metrics
from src.utils.seed import seed_all
from src.utils.health import Foreground, check_history, check_gradients


def train(cfg, root, resume=False, stop_after=None):
    if DEVICE.type == "cuda" and cfg["amp"] == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Training requires native BF16 or --amp fp32 with a smaller --batch-size")
    for key in ("epochs", "batch_size", "size", "limit"):
        if cfg.get(key, 1) < 1:
            raise ValueError(key)
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after")
    seed_all(cfg["seed"])
    folder = Path(root)/cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder/"last.pt", folder/"best.pt"
    if any(folder.iterdir()) and not resume:
        raise FileExistsError(f"{folder} already exists. Use --resume or a fresh output.")
    state = None
    if resume and any(folder.iterdir()):
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["cfg"] != cfg:
            raise ValueError("Resume configuration mismatch")
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg))
    model = build_model(dict(cfg, pretrained=False) if state else cfg).to(DEVICE)
    loss_fn = build_loss(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=cfg["eta_min"])
    history, high = [], -1.
    if state:
        history, high = state["history"], state["high"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if history[-1]["val_dice"] == high:
            save(dict(model=model.state_dict(), cfg=cfg, epoch=len(history)), best)
        if not best.is_file():
            raise FileNotFoundError(best)
        pd.DataFrame(history).to_csv(folder/"history.csv", index=False)
        print("RESUMED", len(history))
        del state
    print(cfg, DEVICE, folder, flush=True)
    for epoch in range(len(history)+1, min(stop_after or cfg["epochs"], cfg["epochs"])+1):
        seed_all(cfg["seed"]+epoch)
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"])
        for split in ("train", "val"):
            training = split == "train"
            model.train(training)
            batches = loader(split, cfg, epoch)
            if not training:
                counts = Foreground()
            total = dice = iou = 0.
            with torch.set_grad_enabled(training):
                for i, (x, y) in enumerate(tqdm(batches, desc=split, mininterval=30, leave=False)):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    if training:
                        opt.zero_grad(set_to_none=True)
                    logits = forward(model, x, cfg)
                    loss = loss_fn(logits, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(split)
                    if training:
                        loss.backward()
                        if i == 0 and epoch == 1:
                            check_gradients(model)
                        opt.step()
                        if i == 0 and epoch == 1:
                            print("FIRST_BATCH_OK", x.shape, loss.item(), flush=True)
                    else:
                        prob = logits.sigmoid()
                        counts.update(prob, y)
                        scores = metrics(prob, y)
                        dice += scores["dice"].sum().item()
                        iou += scores["iou"].sum().item()
                    total += loss.item()*len(x)
            n = len(batches.dataset)
            row[split+"_loss"] = total/n
            if not training:
                row.update(val_dice=dice/n, val_iou=iou/n)
                row.update({"val_"+k: v for k, v in counts.summary().items()})
        if not all(map(math.isfinite, row.values())):
            raise FloatingPointError(row)
        history.append(row)
        scheduler.step()
        improved = row["val_dice"] >= high
        high = max(high, row["val_dice"])
        snapshot = dict(cfg=cfg, model=model.state_dict(), epoch=epoch)
        save(dict(snapshot, optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                  history=history, high=high), last)
        if improved:
            save(snapshot, best)
        pd.DataFrame(history).to_csv(folder/"history.csv", index=False)
        print(cfg["name"], epoch, "/", cfg["epochs"], row, flush=True)
        check_history(history)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/exp4_resnet34_cbam_hybrid.yaml"))
    p.add_argument("--output", type=Path, default=ROOT)
    for key in ("epochs", "size", "batch-size", "num-workers", "limit", "stop-after"):
        p.add_argument("--"+key, type=int)
    p.add_argument("--amp", choices=["bf16", "fp32"])
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    for k in ("epochs", "size", "batch_size", "num_workers", "limit", "amp"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    train(cfg, a.output, a.resume, a.stop_after)
