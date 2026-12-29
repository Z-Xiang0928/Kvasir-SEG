import torch


def metrics(prob, target):
    """One score per image. Concatenate batches before macro averaging."""
    p, g = (prob >= 0.5).flatten(1), (target > 0.5).flatten(1)
    tp, fp, fn, tn = [m.sum(1).float() for m in (p & g, p & ~g, ~p & g, ~p & ~g)]

    def ratio(a, b):
        return torch.where(b > 0, a / b.clamp_min(1), torch.ones_like(a))

    return dict(dice=ratio(2*tp, 2*tp+fp+fn), iou=ratio(tp, tp+fp+fn),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                specificity=ratio(tn, tn+fp))
