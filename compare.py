"""Run the five packaged checkpoints on the six example images."""
from pathlib import Path
import csv
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from src.models import build_model
from src.datasets.kvasir import transform, read, tensor
from src.utils.metrics import metrics


@torch.inference_mode()
def main():
    root = Path("demo_samples")
    import argparse
    import tempfile
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    out = parser.parse_args().output
    if out is None:
        Path("outputs").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="comparison_", dir="outputs"))
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("Output:", out)
    samples = list(csv.DictReader((root/"samples.csv").open()))
    images, masks, inputs = [], [], []
    preprocess = transform(384)
    for row in samples:
        name = row["name"]
        image = read(root/"images"/name)
        mask = read(root/"masks"/name, True).astype(bool)
        inputs.append(tensor(preprocess(image=image)["image"])[None])
        images.append(image)
        masks.append(mask)
    outputs = []
    paths = sorted(Path("configs").glob("exp*.yaml"))
    if len(paths) != 5:
        raise ValueError("Expected five configurations")
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        folder = out/path.stem
        folder.mkdir(exist_ok=True, parents=True)
        state = torch.load(Path("weights")/path.stem/"best.pt", map_location="cpu", weights_only=True)
        if cfg != state["cfg"] or not 1 <= state["epoch"] <= cfg["epochs"]:
            raise ValueError(path)
        model = build_model(dict(cfg, pretrained=False))
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        print(path.stem, "epoch", state["epoch"], "parameters", sum(p.numel() for p in model.parameters()), flush=True)
        del state
        results = []
        for x, mask, row in zip(inputs, masks, samples):
            prob = model(x).sigmoid()
            if not prob.isfinite().all():
                raise ValueError("Nonfinite prediction")
            p = F.interpolate(prob, mask.shape, mode="bilinear", align_corners=False)[0,0] >= .5
            score = metrics(p[None], torch.from_numpy(mask)[None])["dice"].item()
            results.append((p.numpy(), score))
            cv2.imencode(".png", p.numpy().astype(np.uint8)*255)[1].tofile(folder/(Path(row["name"]).stem+".png"))
        outputs.append(results)
        del model
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(samples), 7, figsize=(15, 12))
    fig.subplots_adjust(left=.025, right=.985, bottom=.035, top=.9, hspace=.31, wspace=.06)
    fig.text(.025,.965,"Kvasir-SEG   /   Five-model comparison",fontsize=19,weight="bold",color="#123353")
    fig.text(.025,.939,"Six selected images   •   Dice on original-size masks   •   Threshold 0.5   •   FP32",fontsize=11,color="#486078")
    for ax, label in zip(axes[0], ["Image","Ground truth","Exp1","Exp2","Exp3","Exp4","Exp5"]):
        ax.set_title(label, weight="bold",color="#123353")
    for i, row in enumerate(axes):
        row[0].imshow(images[i])
        row[1].imshow(masks[i], cmap="gray",vmin=0,vmax=1)
        for ax, result in zip(row[2:], outputs):
            p, score = result[i]
            ax.imshow(p, cmap="gray",vmin=0,vmax=1)
            ax.set_xlabel(f"Dice {score:.3f}",color="#123353")
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
    fig.savefig(out/"comparison.png",dpi=170)
    plt.close(fig)
    print("COMPARISON_OK")


if __name__ == "__main__":
    main()
