import torch
from torch import nn
import torch.nn.functional as F


def double_conv(cin, cout):
    layers = []
    for c in (cin, cout):
        layers.extend([nn.Conv2d(c, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout), nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


class Up(nn.Module):
    def __init__(self, incoming, skip, out):
        super().__init__()
        self.block = double_conv(incoming + skip, out)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [3, 64, 128, 256, 512, 1024]
        self.encoder = nn.ModuleList(double_conv(a, b) for a, b in zip(widths, widths[1:]))
        self.decoder = nn.ModuleList(Up(2*c, c, c) for c in (512, 256, 128, 64))
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder:
            x = block(F.max_pool2d(x, 2) if skips else x)
            skips.append(x)
        for block, skip in zip(self.decoder, skips[-2::-1]):
            x = block(x, skip)
        return self.out(x)
