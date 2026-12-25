"""Error predictor: from the gray input and the three colourings, the chance that the colour error exceeds each tolerance."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import WEIGHTS

IN = 9


class Net(nn.Module):
    def __init__(self, outs=3, pretrained=True, small=False):
        super().__init__()
        import torchvision
        r = (torchvision.models.resnet18 if small else torchvision.models.resnet34)(weights=None)
        if pretrained:
            r.load_state_dict(torch.load(os.path.join(WEIGHTS, "resnet34-b627a593.pth"), map_location="cpu", weights_only=True))
        c = nn.Conv2d(IN, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            c.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, IN, 1, 1) * 3 / IN)
        self.stem, self.pool = nn.Sequential(c, r.bn1, r.relu), r.maxpool
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        up = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))
        self.d = nn.ModuleList([up(512 + 256, 256), up(256 + 128, 128), up(128 + 64, 64), up(64 + 64, 64)])
        self.out = nn.Conv2d(64, outs, 1)

    def forward(self, x):
        s = [self.stem(x)]
        h = self.pool(s[0])
        for l in self.enc:
            h = l(h); s.append(h)
        h = s.pop()
        for d in self.d:
            k = s.pop()
            h = d(torch.cat([F.interpolate(h, size=k.shape[-2:], mode="bilinear", align_corners=False), k], 1))
        return self.out(h)


def pack(g, target, o1, o2, ent):
    """arrays (HxW gray at 2n, ab maps nxnx2, entropy nxn) -> gray channel, map channels"""
    m = np.concatenate([target / 50, o1 / 50, o2 / 50, ent[..., None],
                        np.linalg.norm(target - (o1 + o2) / 2, axis=-1, keepdims=True) / 50], -1)
    return (g.astype(np.float32) / 255 - 0.5) / 0.25, m.transpose(2, 0, 1).astype(np.float32)


def join(g, m):
    return torch.cat([g[:, None], F.interpolate(m, size=g.shape[-2:], mode="bilinear", align_corners=False)], 1)
