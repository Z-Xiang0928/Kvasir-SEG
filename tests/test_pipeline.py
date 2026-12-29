from pathlib import Path
from src.utils.health import Foreground, check_history, check_result, check_gradients
import pytest
import torch
import yaml
import numpy as np
from src.datasets.kvasir import transform
from src.models import build_model
from src.models.cbam import CBAM
from src.losses.seg_losses import build_loss, SoftDiceLoss, HybridBCEDiceLoss
from src.utils.metrics import metrics


@pytest.mark.parametrize("config", sorted(Path("configs").glob("*.yaml")))
def test_train(config):
    cfg = yaml.safe_load(config.read_text())
    assert cfg["epochs"] == 300
    model = build_model(cfg)
    assert sum(isinstance(m, CBAM) for m in model.modules()) == 4*cfg["use_cbam"]
    x = torch.randn(2, 3, 65, 67)
    y = model(x)
    assert y.shape == (2, 1, 65, 67)
    g = torch.randint_like(y, 2)
    loss = build_loss(cfg)(y, g)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(v.isfinite().all() for v in metrics(y.sigmoid(), g).values())
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 3, 384, 384)).shape == (1, 1, 384, 384)


def test_attention():
    x = torch.randn(2, 64, 11, 9)
    m = CBAM(64)
    z = m.channel(x)*x
    assert m.channel(x).shape == (2, 64, 1, 1)
    assert m.spatial(z).shape == (2, 1, 11, 9)
    torch.testing.assert_close(m(x), z*m.spatial(z))


def test_loss():
    x = torch.zeros(2, 1, 1, 2)
    g = x.clone()
    g[1] = 1
    d = SoftDiceLoss()(x, g)
    assert d.item() == pytest.approx(1-(.5+.75)/2)
    assert HybridBCEDiceLoss(.2)(x, g).item() == pytest.approx(.2*np.log(2)+.8*d.item())


def test_macro():
    p = torch.tensor([[0., 0., 0.], [.5, 1., 0.]])
    g = torch.tensor([[0., 0., 0.], [1., 0., 1.]])
    scores = metrics(p, g)
    for k, v in zip(scores, [.5, 1/3, .5, .5, 0.]):
        torch.testing.assert_close(scores[k], torch.tensor([1., v]))


def test_binary_mask():
    mask = np.eye(50, dtype=np.float32)
    out = transform(64, True)(image=np.zeros((50, 50, 3), np.uint8), mask=mask)
    assert set(np.unique(out["mask"])) <= {0, 1}



def test_empty_prediction():
    p = torch.full((2, 1, 4, 4), .491)
    g = torch.zeros_like(p)
    g[:, :, :2] = 1
    counts = Foreground()
    counts.update(p, g)
    assert counts.summary()["empty_predictions"] == 2
    assert counts.summary()["tp_pixels"] == 0
    assert metrics(p, g)["dice"].sum() == 0
    p[0, 0, 0, 0] = .5
    counts.update(p[:1], g[:1])
    assert counts.summary()["tp_pixels"] == 1
    assert metrics(p, g)["dice"][0] == pytest.approx(2/9)


def test_stall():
    bad = dict(val_dice=0., val_pred_fraction=0., val_tp_pixels=0)
    good = dict(val_dice=.4, val_pred_fraction=.3, val_tp_pixels=9)
    check_history([bad]*4)
    check_history([bad]*4+[good]+[bad]*4)
    with pytest.raises(RuntimeError, match="STALLED"):
        check_history([good]+[bad]*5)
    with pytest.raises(RuntimeError, match="STALLED"):
        check_history([dict(good, val_pred_fraction=1)]*5)


@pytest.mark.parametrize("pred,tp", [(0, 0), (1, 3), (.2, 0)])
def test_degenerate(pred, tp):
    with pytest.raises(RuntimeError, match="DEGENERATE"):
        check_result(dict(dice=.2, iou=.1, pred_fraction=pred, tp_pixels=tp))


def test_bad_targets_and_gradients():
    counts = Foreground()
    x = torch.zeros(2, 1, 4, 4)
    counts.update(x, x)
    with pytest.raises(ValueError):
        counts.summary()
    with pytest.raises(ValueError):
        counts.update(x, x+.5)
    model = torch.nn.Module()
    model.out = torch.nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match="Missing gradient"):
        check_gradients(model)
    (model.out(torch.ones(2, 2))*0).sum().backward()
    with pytest.raises(RuntimeError, match="Invalid gradient"):
        check_gradients(model)

def test_split_integrity(tmp_path):
    from src.datasets.kvasir import checked_split
    import shutil
    for p in Path("data/splits").glob("*.txt"):
        shutil.copy(p, tmp_path/p.name)
    assert len(checked_split("test", tmp_path)) == 100
    test = tmp_path/"test.txt"
    rows = test.read_text().splitlines()
    rows[0] = (tmp_path/"train.txt").read_text().splitlines()[0]
    test.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="overlap"):
        checked_split("test", tmp_path)


def test_nonfinite_result():
    with pytest.raises(RuntimeError):
        check_result({"dice": float("nan"), "iou": .5})


def test_tta_alignment():
    from src.engine import predict
    x = torch.randn(2, 1, 63, 67)
    p = predict(torch.nn.Identity(), x, {"amp": "fp32"}, tta=True)
    torch.testing.assert_close(p, x.sigmoid())


def test_duplicate_names(tmp_path, monkeypatch):
    from src.utils import visualize
    monkeypatch.setattr(visualize, "load", lambda checkpoint: (None, None))
    (tmp_path/"a.jpg").touch()
    (tmp_path/"a.png").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        visualize.infer(None, tmp_path, None, tmp_path/"out")


def test_checkpoint_identity():
    from scripts.summarize import NAMES
    for name, epoch in zip(NAMES, (186, 203, 153, 142, 69)):
        cfg = yaml.safe_load(Path("configs", name+".yaml").read_text())
        state = torch.load(Path("weights", name, "best.pt"), map_location="cpu", weights_only=True)
        assert state["cfg"] == cfg and state["epoch"] == epoch
        model = build_model(dict(cfg, pretrained=False))
        model.load_state_dict(state["model"], strict=True)
        assert all(t.isfinite().all() for t in model.state_dict().values())
        del state, model
