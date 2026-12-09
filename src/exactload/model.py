"""3D residual U-Net (CORA-style, re-implemented from DESIGN section 4).

4 stages, features [16, 32, 64, 128], residual blocks [1, 2, 2, 2], strides
[1, 2, 2, 2], 4 input channels, 1 output logit. Up-sampling uses transposed
convolutions (deterministic backward, unlike trilinear interpolation).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _norm(kind: str, ch: int) -> nn.Module:
    if kind == "instance":
        return nn.InstanceNorm3d(ch, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(ch)
    raise ValueError(kind)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride, norm, slope):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.n1 = _norm(norm, cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.n2 = _norm(norm, cout)
        self.act = nn.LeakyReLU(slope, inplace=False)
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv3d(cin, cout, 1, stride=stride, bias=False), _norm(norm, cout))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        y = self.act(self.n1(self.conv1(x)))
        y = self.n2(self.conv2(y))
        return self.act(y + self.skip(x))


class ResUNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(16, 32, 64, 128),
                 blocks=(1, 2, 2, 2), strides=(1, 2, 2, 2), norm="instance", negative_slope=0.01):
        super().__init__()
        self.enc = nn.ModuleList()
        cin = in_channels
        for f, nb, s in zip(features, blocks, strides):
            layers = [ResBlock(cin, f, s, norm, negative_slope)]
            layers += [ResBlock(f, f, 1, norm, negative_slope) for _ in range(nb - 1)]
            self.enc.append(nn.Sequential(*layers))
            cin = f
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            s = strides[i]
            self.up.append(nn.ConvTranspose3d(features[i], features[i - 1], kernel_size=s, stride=s))
            self.dec.append(ResBlock(2 * features[i - 1], features[i - 1], 1, norm, negative_slope))
        self.head = nn.Conv3d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def build_model(cfg: dict) -> ResUNet3D:
    m = cfg["model"]
    return ResUNet3D(m["in_channels"], m["out_channels"], tuple(m["features"]), tuple(m["blocks"]),
                     tuple(m["strides"]), m.get("norm", "instance"), m.get("negative_slope", 0.01))
