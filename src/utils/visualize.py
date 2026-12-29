from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from src.datasets.kvasir import read, tensor, transform
from src.engine import DEVICE, load, predict
from src.utils.metrics import metrics


def segment(model, cfg, image):
    x = tensor(transform(cfg["size"])(image=image)["image"])[None].to(DEVICE)
    prob = predict(model, x, cfg)
    if not prob.isfinite().all():
        raise FloatingPointError("inference")
    return F.interpolate(prob, image.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu() >= .5


def write_png(path, rgb):
    cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(path)


def infer(checkpoint, folder, mask_dir, out):
    model, cfg = load(checkpoint)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    folder = Path(folder)
    paths = [folder] if folder.is_file() else sorted(p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".png", ".jpeg", ".bmp", ".tiff"))
    if not paths:
        raise ValueError(folder)
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Duplicate image stems would overwrite predictions")
    for path in paths:
        image = read(path)
        pred = segment(model, cfg, image)
        p = pred.numpy()
        cv2.imencode(".png", p.astype(np.uint8)*255)[1].tofile(out/(path.stem+"_mask.png"))
        if mask_dir:
            target = Path(mask_dir)/path.name
            if not target.exists():
                target = target.with_suffix(".png")
            g = read(target, True).astype(bool)
            if p.shape != g.shape:
                raise ValueError(path)
            vals = metrics(pred[None], torch.from_numpy(g)[None])
            overlay = image.copy()
            overlay[p & g], overlay[~p & g], overlay[p & ~g] = (0,255,0), (255,0,0), (0,0,255)
            rgb = cv2.addWeighted(image, .48, overlay, .52, 0)
            rgb = cv2.copyMakeBorder(rgb, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
            title = f"Dice {vals['dice'].item():.3f}   IoU {vals['iou'].item():.3f}"
            cv2.putText(rgb, title, (8, 29), cv2.FONT_HERSHEY_SIMPLEX,
                        min(.8, image.shape[1]/500), (255,255,255), 1, cv2.LINE_AA)
            write_png(out/(path.stem+"_error.png"), rgb)
    print("INFER_OK", len(paths), out)


def figures(root, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    labels = ["Exp1 Baseline", "Exp2 ResNet34", "Exp3 +CBAM", "Exp4 CBAM + Hybrid", "Exp5 Hybrid"]
    for name, label in zip(names, labels):
        df = pd.read_csv(root/name/"history.csv")
        for ax, key in zip(axes, ["val_dice", "val_loss"]):
            ax.plot(df.epoch, df[key], label=label, lw=1.5)
            ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").title())
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(root/"ablation_curves.png", dpi=180)
    plt.close(fig)
    demo = Path("demo_samples")
    paths = sorted((demo/"images").glob("*.jpg"))
    images = [read(p) for p in paths]
    fig, axes = plt.subplots(len(paths), 7, figsize=(18, 14), layout="constrained")
    for row, image, path in zip(axes, images, paths):
        row[0].imshow(image)
        row[1].imshow(read(demo/"masks"/path.name, True), cmap="gray", vmin=0, vmax=1)
    for j, k in enumerate(range(5), 2):
        model, cfg = load(root/names[k]/"best.pt")
        for row, image in zip(axes, images):
            row[j].imshow(segment(model, cfg, image), cmap="gray", vmin=0, vmax=1)
    for ax, title in zip(axes[0], ["Image", "Ground Truth", *labels]):
        ax.set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(root/"ablation_qualitative.png", dpi=160)
    plt.close(fig)
