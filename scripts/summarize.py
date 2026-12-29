"""Summarize the five experiments with Python's standard library."""
import argparse
import csv
import json
import math
from pathlib import Path

NAMES = ["exp1_unet_bce", "exp2_resnet34_bce", "exp3_resnet34_cbam_bce",
         "exp4_resnet34_cbam_hybrid", "exp5_resnet34_hybrid"]
METRICS = ["dice", "iou", "precision", "recall", "specificity"]


def summarize(root, mini=False, write=True):
    epochs, count = (2, 6) if mini else (300, 100)
    records = []
    for name in NAMES:
        folder = root/name
        with (folder/"history.csv").open(encoding="utf8") as f:
            history = list(csv.DictReader(f))
        if [int(r["epoch"]) for r in history] != list(range(1, epochs+1)):
            raise ValueError(f"Incomplete history: {name}")
        if not all(math.isfinite(float(x)) for r in history for x in r.values()):
            raise ValueError(f"Nonfinite value: {name}")
        best = max(history, key=lambda r: (float(r["val_dice"]), int(r["epoch"])))
        m = json.loads((folder/"test_metrics.json").read_text(encoding="utf8"))
        if m["n"] != count or m["tta"] is not False or any(not 0 <= m[k] <= 1 for k in METRICS):
            raise ValueError(f"Test mismatch: {name}")
        if not mini and (m["dice"] == 0 or m["tp_pixels"] == 0):
            raise ValueError(f"No overlap: {name}")
        if records and m["gt_fraction"] != records[0]["gt_fraction"]:
            raise ValueError("Different test foreground totals")
        records.append(dict(experiment=name, best_epoch=int(best["epoch"]),
                            best_val_dice=float(best["val_dice"]), **m))
    if not write:
        return records
    with (root/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ["# Kvasir-SEG " + ("冒烟测试，非正式结果" if mini else "五组消融实验"),
             "", f"每组 {epochs} 轮，各测试 {count} 张。前五项为逐图宏平均百分数，阈值 0.5，无 TTA。", "",
             "|实验|Dice|IoU|Precision|Recall|Specificity|最佳验证轮次|参数 M|ms|FPS|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        cells = [r["experiment"]] + [f"{100*r[k]:.2f}" for k in METRICS]
        cells += [str(r["best_epoch"])] + [f"{r[k]:.3f}" for k in ("Params(M)", "ms", "FPS")]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## 关键对照（百分点）", ""]
    for i,j in [(2,1),(3,2),(5,2),(4,3),(4,5),(4,2),(4,1)]:
        lines.append(f"- Exp{i} − Exp{j}  " + "，".join(
            f"{k} {100*(records[i-1][k]-records[j-1][k]):+.3f}" for k in METRICS))
    lines += ["", "主方案为 Exp4。单次划分、单种子，差值为描述性结果。"]
    for img in ("curves.png","interaction.png","ablation_curves.png","ablation_qualitative.png"):
        if (root/img).exists():
            lines += ["", f"![{img}]({img})"]
    (root/"ablation_summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--mini", action="store_true")
    p.add_argument("--check", action="store_true", help="Validate without writing")
    args = p.parse_args()
    for r in summarize(args.root, args.mini, not args.check):
        print(r["experiment"], r["best_epoch"], round(r["dice"], 6))
    print("SUMMARY_OK")
