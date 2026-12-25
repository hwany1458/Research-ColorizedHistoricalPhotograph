"""Colorizers behind one interface: list of gray images -> ab maps (and CIC entropy)."""
import os
import sys
import types

import numpy as np

from .common import ROOT, area, gray2L

EXT = os.environ.get("CT_EXT", os.path.join(ROOT, "external"))
WEIGHTS = os.environ.get("CT_WEIGHTS", os.path.join(ROOT, "weights"))


def _to_maps(t, n):
    a = t.float().cpu().numpy().transpose(0, 2, 3, 1)
    return np.stack([area(x, n) if x.shape[-1] > 1 else area(x, n)[..., None] for x in a])


class Colorizers:
    """names: 'ddc' DDColor (ICCV 2023), 'cic' Zhang 2016, 'sig' Zhang 2017 (automatic mode)."""

    def __init__(self, device="cuda", size_map=128, random_weights=False, ddc_size=512, batch=8):
        import torch
        self.torch, self.dev, self.n, self.ddc_size, self.batch = torch, device, size_map, ddc_size, batch
        sys.path.insert(0, os.path.join(EXT, "DDColor"))
        sys.path.insert(0, os.path.join(EXT, "colorization"))
        sys.modules.setdefault("IPython", types.SimpleNamespace(embed=None))  # imported upstream but unused
        from ddcolor import DDColor
        from colorizers.eccv16 import eccv16
        from colorizers.siggraph17 import siggraph17
        # the two Zhang files use an old format that weights_only cannot read; 01_download.py checked their full SHA-256
        load = lambda f, safe=True: torch.load(os.path.join(WEIGHTS, f), map_location="cpu", weights_only=safe)
        self.cic, self.sig = eccv16(pretrained=False), siggraph17(pretrained=False)
        kw = dict(encoder_name="convnext-l", decoder_name="MultiScaleColorDecoder", num_output_channels=2,
                  last_norm="Spectral", num_queries=100, num_scales=3, dec_layers=9)
        if random_weights:
            kw["encoder_name"] = "convnext-t"
        self.ddc = DDColor(input_size=[ddc_size, ddc_size], **kw)
        if not random_weights:
            self.cic.load_state_dict(load("colorization_release_v2-9b330a0b.pth", False))
            self.sig.load_state_dict(load("siggraph17-df00044c.pth", False))
            sd = load("ddcolor_modelscope.bin")
            miss, extra = self.ddc.load_state_dict(sd.get("params", sd), strict=False)
            miss = [m for m in miss if not m.endswith(("mean", "std"))]
            if miss or extra:
                print(f"DDColor weights: {len(miss)} missing, {len(extra)} unexpected keys", miss[:5], extra[:5])
            if len(miss) > 0.01 * len(self.ddc.state_dict()):
                raise RuntimeError("DDColor weights do not match the code")
        for m in (self.cic, self.sig, self.ddc):
            m.to(device).eval()

    def _run(self, grays, fn):
        out = []
        for i in range(0, len(grays), self.batch):
            with self.torch.inference_mode():
                out.append(fn(grays[i:i + self.batch]))
        return [np.concatenate(z) for z in zip(*out)]

    def _L(self, grays, n):
        import cv2
        return self.torch.from_numpy(np.stack([gray2L(cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA))
                                               for g in grays])[:, None]).to(self.dev)

    def ddcolor(self, grays):
        import cv2
        def f(gs):
            s = self.ddc_size
            x = np.stack([g if g.shape[0] == s else cv2.resize(g, (s, s), interpolation=cv2.INTER_AREA) for g in gs])
            x = self.torch.from_numpy(np.repeat(x[:, None], 3, 1).astype(np.float32)).to(self.dev)
            with self.torch.autocast("cuda", dtype=self.torch.float16, enabled=str(self.dev).startswith("cuda")):
                y = self.ddc(x)
            if not self.torch.isfinite(y).all():
                y = self.ddc(x)  # half precision overflowed: repeat in full precision
            return (_to_maps(y, self.n),)
        return self._run(grays, f)[0]

    def zhang16(self, grays):
        F = self.torch.nn.functional
        def f(gs):
            m, x = self.cic, self._L(gs, 256)
            h = m.normalize_l(x)
            for k in range(1, 9):
                h = getattr(m, f"model{k}")(h)
            pr = h.softmax(1)
            ab = m.unnormalize_ab(m.upsample4(m.model_out(pr)))
            ent = -(pr * pr.clamp_min(1e-12).log()).sum(1, keepdim=True) / np.log(313)
            return _to_maps(ab, self.n), _to_maps(F.interpolate(ent, scale_factor=4, mode="bilinear"), self.n)
        return self._run(grays, f)

    def zhang17(self, grays):
        return self._run(grays, lambda gs: (_to_maps(self.sig(self._L(gs, 256)), self.n),))[0]


class Denoiser:
    """DRUNet (Zhang et al., Plug-and-Play Image Restoration with Deep Denoiser Prior), gray version, from KAIR (MIT licence).

    Film grain is correlated between neighbouring pixels, which this denoiser hardly removes at full size, so it works at half size,
    and only where the half-size noise estimate exceeds `gate`. Both numbers were set on CBSD68 photos, which the pilot does not use."""

    def __init__(self, device="cuda", gain=1.0, gate=0.015, random_weights=False, batch=8):
        import torch
        self.torch, self.dev, self.gain, self.gate, self.batch = torch, device, gain, gate, batch
        import importlib.util
        d = os.path.join(EXT, "KAIR", "models")
        pk = types.ModuleType("kair_models"); pk.__path__ = [d]
        keep = {k: sys.modules.get(k) for k in ("models", "models.basicblock")}  # the upstream file imports "models.basicblock"
        sys.modules["models"] = pk
        for n in ("basicblock", "network_unet"):
            sp = importlib.util.spec_from_file_location("models." + n, os.path.join(d, n + ".py"))
            m = importlib.util.module_from_spec(sp); sys.modules["models." + n] = m; sp.loader.exec_module(m)
            setattr(pk, n, m)
        self.net = m.UNetRes(in_nc=2, out_nc=1, nc=[8, 8, 8, 8] if random_weights else [64, 128, 256, 512], nb=1 if random_weights else 4,
                             act_mode="R", downsample_mode="strideconv", upsample_mode="convtranspose", bias=False)
        for k, v in keep.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
        if not random_weights:
            self.net.load_state_dict(torch.load(os.path.join(WEIGHTS, "drunet_gray.pth"), map_location="cpu", weights_only=True))
        self.net.to(device).eval()

    def __call__(self, grays):
        from .common import noise_level
        import cv2
        T, out = self.torch, list(grays)
        half = [cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA) for g in grays]
        lev = [noise_level(h) for h in half]
        todo = [j for j, e in enumerate(lev) if e > self.gate]
        for i in range(0, len(todo), self.batch):
            J = todo[i:i + self.batch]
            g, s = [half[j] for j in J], [min(self.gain * lev[j], 0.25) for j in J]
            x = T.from_numpy(np.stack([np.stack([a, np.full_like(a, b)]) for a, b in zip(g, s)]).astype(np.float32)).to(self.dev)
            with T.inference_mode():
                Y = self.net(x)[:, 0].float().cpu().numpy()
            for j, y in zip(J, Y):
                out[j] = cv2.resize(y, grays[j].shape[::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
        return out


class Diffusion:
    """Several independent colourings of one gray photo: Stable Diffusion 1.5 + brightness ControlNet. Used only as an uncertainty signal."""

    PROMPT, NEG = "a color photograph, natural colors", "monochrome, black and white, sepia, painting"

    def __init__(self, c, device="cuda", pipe=None, dtype=None):
        import torch
        self.torch, self.c, self.dev = torch, c, device
        if pipe is None:
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
            dtype = dtype or torch.float16
            cn = ControlNetModel.from_pretrained(os.path.join(WEIGHTS, "brightness"), torch_dtype=dtype, local_files_only=True)
            pipe = StableDiffusionControlNetPipeline.from_pretrained(os.path.join(WEIGHTS, "sd15"), controlnet=cn, torch_dtype=dtype, variant="fp16",
                                                                     safety_checker=None, requires_safety_checker=False, local_files_only=True)
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        self.pipe = pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, g, seed):
        from PIL import Image
        k = self.c["samples"]
        im = Image.fromarray(np.round(np.repeat(g[..., None], 3, 2) * 255).astype(np.uint8))
        gen = [self.torch.Generator("cpu").manual_seed(seed + j) for j in range(k)]
        o = self.pipe([self.PROMPT] * k, image=[im] * k, negative_prompt=[self.NEG] * k, num_inference_steps=self.c["steps"],
                      guidance_scale=self.c["guidance"], generator=gen, output_type="np", height=g.shape[0], width=g.shape[1]).images
        from .common import rgb2lab
        return np.stack([area(rgb2lab(x)[..., 1:], self.c["map"]) for x in o])


class Mock:
    """Tests only. Colour is a fixed function of brightness; bright areas are 'hard' and the models disagree there."""

    def __init__(self, size_map=128, **_):
        self.n = size_map

    @staticmethod
    def truth(g):
        return np.stack([35 * np.sin(5 * g), 35 * np.cos(4 * g)], -1).astype(np.float32)

    def _ab(self, grays, k):
        G = np.stack([area(g, self.n) for g in grays])
        return self.truth(G) + (k * 25 * np.clip((G - 0.45) * 4, 0, 1))[..., None].astype(np.float32)

    def ddcolor(self, g): return self._ab(g, 0.0)
    def zhang16(self, g): return [self._ab(g, 0.7), np.stack([area(x, self.n)[..., None] for x in g])]
    def zhang17(self, g): return self._ab(g, 1.0)
    def samples(self, g, k, n):
        G = area(g, n)
        return np.stack([self.truth(G) + (z * 25 * np.clip((G - 0.45) * 4, 0, 1))[..., None].astype(np.float32) for z in np.linspace(-1, 1, k)])
