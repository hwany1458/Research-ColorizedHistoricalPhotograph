"""The error predictor of pilot 2, as in the main study."""
import os

import numpy as np
import torch

from .models import WEIGHTS
from .net import Net, join, pack


class Predictor:
    def __init__(self, n, device="cuda", small=False):
        self.dev = device; self.net = Net(n, pretrained=False, small=small).to(device)
        self.net.load_state_dict(torch.load(os.path.join(WEIGHTS, "error_predictor.pt"), map_location=device, weights_only=True)); self.net.eval()

    def __call__(self, items):
        """items: (gray, target, other 1, other 2, entropy) -> chance of an error above each tolerance"""
        Z = [pack(g, *(x.astype(np.float32) for x in (t, a, b)), e.astype(np.float32)) for g, t, a, b, e in items]; f = lambda x: torch.from_numpy(np.stack(x)).float().to(self.dev); o = []
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.dev.startswith("cuda")):
            for i in range(0, len(Z), 32):
                o.append(self.net(join(f([z[0] for z in Z[i:i + 32]]), f([z[1] for z in Z[i:i + 32]]))).float().sigmoid().cpu().numpy())
        return np.concatenate(o)
