from torch import nn


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        p, g = logits.float().sigmoid().flatten(1), target.float().flatten(1)
        dice = (2*(p*g).sum(1) + self.smooth) / (p.sum(1) + g.sum(1) + self.smooth)
        return 1 - dice.mean()


class HybridBCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        if not 0 <= bce_weight <= 1:
            raise ValueError(bce_weight)
        self.w = bce_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()

    def forward(self, logits, target):
        return self.w*self.bce(logits, target) + (1-self.w)*self.dice(logits, target)


def build_loss(cfg):
    if cfg["loss"] == "hybrid":
        return HybridBCEDiceLoss(cfg["bce_weight"])
    return {"bce": nn.BCEWithLogitsLoss, "dice": SoftDiceLoss}[cfg["loss"]]()
