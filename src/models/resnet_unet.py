from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights
from .unet import Up
from .cbam import CBAM


class ResNetUNet(nn.Module):
    def __init__(self, pretrained, use_cbam):
        super().__init__()
        # Use the DEFAULT state dict locally. No torch.hub download fallback.
        net = resnet34(weights=None)
        if pretrained:
            path = Path("weights") / ResNet34_Weights.DEFAULT.url.split("/")[-1]
            if not path.is_file():
                raise FileNotFoundError(f"Restore offline ImageNet weights at {path}")
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.stages = nn.ModuleList([nn.Sequential(net.maxpool, net.layer1),
                                     net.layer2, net.layer3, net.layer4])
        self.attention = nn.ModuleList(CBAM(c) if use_cbam else nn.Identity()
                                       for c in (64, 64, 128, 256))
        self.decoder = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128),
                                      Up(128, 64, 64), Up(64, 64, 64)])
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, image):
        x = self.stem(image)
        skips = []
        for layer, gate in zip(self.stages, self.attention):
            skips.append(gate(x))
            x = layer(x)
        for layer, skip in zip(self.decoder, reversed(skips)):
            x = layer(x, skip)
        return self.out(F.interpolate(x, size=image.shape[-2:], mode="bilinear",
                                      align_corners=False))
