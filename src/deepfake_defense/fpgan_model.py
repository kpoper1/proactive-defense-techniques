"""
Fixed-Point GAN (Siddiquee et al., ICCV 2019), CelebA attribute editor.

The official code (github.com/mahfuzmohammad/Fixed-Point-GAN), loaded as is:
 * Generator = StarGAN's Generator (conv 7x7, 2 down, 6 residual blocks, 2 up, conv 7x7),
   same 5 CelebA attributes in StarGAN's order (Black_Hair, Blond_Hair, Brown_Hair, Male,
   Young), so StarGAN's make_target_vector applies unchanged.
 * Two differences from StarGAN, both from the official solver.test():
     - the Generator has NO final tanh: it predicts a residual delta
     - output = tanh(x + G(x, c))      (x in [-1, 1])
   So the input (and any perturbation on it) passes into the output through the skip.
   The noise row of the batch is the control for that.
 * InstanceNorm: the official test() never calls G.eval(), so every InstanceNorm uses the
   image's own statistics. Same per-image fix as the StarGAN and AGGAN loaders.
 * Weights: download.sh pretrained_celeba_128 (Dropbox), 200000-G.ckpt (--test_iters default).

Why it is in the thesis: same architecture as StarGAN, independently trained weights. It is the
architecture-vs-weights control for the shared-component hypothesis.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config

MIN_CKPT_BYTES = 1e6
FPGAN_ATTRS = ["Black_Hair", "Blond_Hair", "Brown_Hair", "Male", "Young"]
FPGAN_REPO = "https://github.com/mahfuzmohammad/Fixed-Point-GAN.git"
FPGAN_URL = "https://www.dropbox.com/s/es0d8q0qk29egci/pretrained_celeba_128.zip?dl=1"


def fpgan_root():
    return Path(os.environ.get("FPGAN_DIR", str(Path(config.EXTERNAL_DIR) / "Fixed-Point-GAN")))


def find_checkpoint(root=None):
    """The 200000-G.ckpt under pretrained_models (else the newest *-G.ckpt), CelebA only."""
    root = Path(root or fpgan_root())
    cks = glob.glob(str(root / "pretrained_models" / "**" / "*-G.ckpt"), recursive=True)
    cks = [c for c in cks if os.path.getsize(c) > MIN_CKPT_BYTES and "brats" not in c.lower()]
    if not cks:
        return None
    def it(p):
        s = Path(p).name.split("-")[0]
        return int(s) if s.isdigit() else 0
    cks.sort(key=lambda p: (0 if it(p) == 200000 else 1, -it(p)))
    return cks[0]


def setup(root=None):
    """Clone the official repo and fetch the CelebA-128 weights. Safe to re-run."""
    root = Path(root or fpgan_root())
    if not (root / "model.py").is_file():
        if root.is_dir() and any(root.iterdir()):
            print(f"{root} exists but has no model.py: download the repo ZIP from\n"
                  f"  https://github.com/mahfuzmohammad/Fixed-Point-GAN and unzip it there"); return None
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {FPGAN_REPO} -> {root}")
        r = subprocess.run(["git", "clone", "--depth", "1", FPGAN_REPO, str(root)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"git clone failed:\n{r.stderr.strip()}"); return None
    ck = find_checkpoint(root)
    if ck:
        print("Fixed-Point GAN weights:", ck)
        return ck
    pm = root / "pretrained_models"
    pm.mkdir(parents=True, exist_ok=True)
    zp = pm / "pretrained_celeba_128.zip"
    try:
        print("downloading", FPGAN_URL)
        req = urllib.request.Request(FPGAN_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(zp, "wb") as f:
            f.write(r.read())
        with zipfile.ZipFile(zp) as z:
            z.extractall(pm)
        zp.unlink()
    except Exception as e:
        if zp.exists():
            zp.unlink()
        print(f"download failed ({e}).\n  Open {FPGAN_URL} in a browser, then unzip it into\n  {pm}\n"
              f"  so that a file like .../200000-G.ckpt sits under it. Until then the notebook stops here.")
        return None
    ck = find_checkpoint(root)
    print("Fixed-Point GAN weights:", ck)
    return ck


def _load_official_model_py(root=None):
    """Import the repo's model.py under a private name (StarGAN's repo also has a model.py)."""
    p = Path(root or fpgan_root()) / "model.py"
    spec = importlib.util.spec_from_file_location("fpgan_official_model", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_image_instancenorm(G):
    n = 0
    for m in G.modules():
        if isinstance(m, nn.InstanceNorm2d):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            n += 1
    return n


class FPGANEditor:
    """Same interface as AGGANEditor: .size, .forward_t(x01, c), .edit(u8, c), .official_test_output."""

    def __init__(self, device=None, root=None, ckpt=None):
        self.device = device or config.DEVICE
        self.root = Path(root or fpgan_root())
        ckpt = ckpt or find_checkpoint(self.root)
        if ckpt is None:
            raise FileNotFoundError("Fixed-Point GAN weights not found: run fpgan_model.setup() first.")
        self.ckpt = ckpt
        self.size = 128
        self.official = _load_official_model_py(self.root)
        self.G = self.official.Generator(64, len(FPGAN_ATTRS), 6).to(self.device)
        sd = torch.load(ckpt, map_location=self.device)
        missing, unexpected = self.G.load_state_dict(sd, strict=False)
        bad = [k for k in missing + unexpected if "running" not in k and "num_batches" not in k]
        if bad:
            raise RuntimeError(f"Fixed-Point GAN checkpoint does not match the official Generator: {bad[:6]}")
        self.G.eval()
        self.n_in = per_image_instancenorm(self.G)
        for p in self.G.parameters():
            p.requires_grad_(False)
        print(f"Fixed-Point GAN loaded: {ckpt}\n  size {self.size}, attrs {FPGAN_ATTRS}, "
              f"{self.n_in} InstanceNorm layers on per-image statistics (official test path, expected 17)")

    def forward_t(self, x01, c):
        """Differentiable edit. x01: (B,3,128,128) in [0,1]; c: (B,5). Returns [0,1], not clamped."""
        x = x01 * 2.0 - 1.0
        y = torch.tanh(x + self.G(x, c.to(x01.device)))
        return (y + 1.0) / 2.0

    @torch.no_grad()
    def edit(self, img_u8, c):
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        y = self.forward_t(x.to(self.device), c).clamp(0, 1)
        return y[0].permute(1, 2, 0).cpu().numpy()

    @torch.no_grad()
    def official_test_output(self, img_u8, c):
        """Exactly solver.test(): fresh Generator in TRAINING mode, tanh(x + G(x, c)), denorm."""
        G = self.official.Generator(64, len(FPGAN_ATTRS), 6).to(self.device)
        G.load_state_dict(torch.load(self.ckpt, map_location=self.device))
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        x = x.to(self.device) * 2 - 1
        y = torch.tanh(x + G(x, c.to(self.device)))
        return ((y + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
