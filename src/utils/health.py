"""Diagnostics only. The loss and the decision threshold are unchanged."""
import math
import torch


class Foreground:
    def __init__(self):
        self.total = self.gt = self.pred = self.tp = self.empty = 0
        self.peak = 0.0

    @torch.no_grad()
    def update(self, prob, target):
        if prob.shape != target.shape or not torch.isfinite(prob).all():
            raise ValueError("Invalid probability map")
        if not ((target == 0) | (target == 1)).all():
            raise ValueError("Target must be binary")
        p, g = prob >= .5, target.bool()
        self.total += p.numel()
        self.gt += g.sum().item()
        self.pred += p.sum().item()
        self.tp += (p & g).sum().item()
        self.empty += (~p.flatten(1).any(1)).sum().item()
        self.peak = max(self.peak, prob.max().item())

    def summary(self):
        if not self.gt or self.gt == self.total:
            raise ValueError("No foreground or no background in the whole split")
        return dict(gt_fraction=self.gt/self.total, pred_fraction=self.pred/self.total,
                    tp_pixels=self.tp, empty_predictions=self.empty, max_prob=self.peak)


def check_history(history, patience=5):
    """Check full epochs only. Save the last checkpoint before calling."""
    def bad(row):
        return row["val_dice"] <= 0 or row.get("val_tp_pixels", 1) == 0 or row.get("val_pred_fraction", .5) in (0, 1)
    if bad(history[-1]):
        print("VAL_WARNING: zero overlap or constant mask", history[-1], flush=True)
        if len(history) >= patience and all(bad(row) for row in history[-patience:]):
            raise RuntimeError(f"SEGMENTATION_STALLED: {patience} consecutive degenerate validation epochs. Inspect history.csv and last.pt before resuming.")


def check_result(row):
    if not all(math.isfinite(row[k]) for k in ("dice", "iou")):
        raise RuntimeError("DEGENERATE_RESULT: nonfinite score")
    if row["dice"] <= 0 or row["iou"] <= 0 or row.get("tp_pixels", 1) <= 0 or row.get("pred_fraction", .5) in (0, 1):
        raise RuntimeError(f"DEGENERATE_RESULT: {row}")


def check_gradients(model):
    groups = {"head": model.out}
    if hasattr(model, "stem"):
        groups["stem"] = model.stem
        for i, gate in enumerate(model.attention):
            if not isinstance(gate, torch.nn.Identity):
                groups[f"cbam{i+1}"] = gate
    norms = {}
    for name, module in groups.items():
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        if any(g is None for g in grads):
            raise RuntimeError(f"Missing gradient in {name}")
        norm = torch.stack([g.detach().float().norm() for g in grads]).norm()
        if not torch.isfinite(norm) or norm.item() == 0:
            raise RuntimeError(f"Invalid gradient in {name}: {norm}")
        norms[name] = norm.item()
    print("GRADIENT_OK", norms, flush=True)
