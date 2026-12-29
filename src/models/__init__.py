from .unet import UNet
from .resnet_unet import ResNetUNet


def build_model(cfg):
    if cfg["encoder"] == "unet":
        return UNet()
    if cfg["encoder"] == "resnet34":
        return ResNetUNet(cfg["pretrained"], cfg["use_cbam"])
    raise ValueError(cfg["encoder"])
