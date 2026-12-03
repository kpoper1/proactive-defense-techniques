"""
AttentionGAN / AGGAN (Tang et al., IEEE TNNLS 2021), CelebA attribute editor.

The official AttentionGAN-v1-multi code (github.com/Ha0Tang/AttentionGAN), loaded as is:
 * same Generator class, same 5 CelebA attributes and order as StarGAN
   (Black_Hair, Blond_Hair, Brown_Hair, Male, Young), so StarGAN's make_target_vector applies
 * output = content * attention + input * (1 - attention), no tanh (official model.py)
 * InstanceNorm: the official test() never calls G.eval(), so every InstanceNorm uses the
   statistics of the image itself. eval() would switch to the running averages and change
   the output, so after eval() the running buffers are removed: identical to the official
   test path, and deterministic (no buffer updates). Same fix as the StarGAN loader.
 * preprocessing is StarGAN's in this project: MTCNN crop resized to the model's size.

Used in proactive-defense journals as one of the four standard editors (StarGAN, AGGAN,
AttGAN, HiSD), e.g. Tang et al., ACM TOMM 2024 (FOUND).
"""
from __future__ import annotations

import glob
import importlib.util
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config

MIN_CKPT_BYTES = 1e6        # skips half-finished downloads
AGGAN_ATTRS = ["Black_Hair", "Blond_Hair", "Brown_Hair", "Male", "Young"]
AGGAN_REPO = "https://github.com/Ha0Tang/AttentionGAN.git"
AGGAN_URL = "http://disi.unitn.it/~hao.tang/uploads/models/AttentionGAN/celeba_{size}_pretrained.tar.gz"
AGGAN_FALLBACK = ("CMUA-Watermark (AAAI 2022) mirrors the AGGAN CelebA-256 weights: "
                  "https://pan.baidu.com/s/1GKMob15-xXpZFZTFp6fxqQ?pwd=j662  (folder weights/AttentionGAN)")


def aggan_root():
    return Path(os.environ.get("AGGAN_DIR", str(Path(config.EXTERNAL_DIR) / "AttentionGAN")))


def _multi_dir(root=None):
    return Path(root or aggan_root()) / "AttentionGAN-v1-multi"


def find_checkpoint(root=None):
    """The newest *-G.ckpt under AttentionGAN-v1-multi/checkpoints, preferring celeba_128."""
    cks = glob.glob(str(_multi_dir(root) / "checkpoints" / "**" / "*-G.ckpt"), recursive=True)
    cks = [c for c in cks if os.path.getsize(c) > MIN_CKPT_BYTES]
    if not cks:
        return None
    cks.sort(key=lambda p: (0 if "celeba_128" in p else 1 if "celeba" in p else 2,
                            -int(Path(p).name.split("-")[0]) if Path(p).name.split("-")[0].isdigit() else 0))
    return cks[0]


def setup(size=128, root=None):
    """Clone the official repo and fetch the CelebA weights. Safe to re-run."""
    root = Path(root or aggan_root())
    if not (_multi_dir(root) / "model.py").is_file():
        if root.is_dir() and any(root.iterdir()):
            print(f"{root} exists but has no AttentionGAN-v1-multi/model.py: download the repo ZIP from\n"
                  f"  https://github.com/Ha0Tang/AttentionGAN and unzip it there"); return None
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {AGGAN_REPO} -> {root}")
        r = subprocess.run(["git", "clone", "--depth", "1", AGGAN_REPO, str(root)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"git clone failed:\n{r.stderr.strip()}"); return None
    ck = find_checkpoint(root)
    if ck:
        print("AGGAN weights:", ck)
        return ck
    ck_dir = _multi_dir(root) / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    tar = ck_dir / f"celeba_{size}_pretrained.tar.gz"
    url = AGGAN_URL.format(size=size)
    try:
        print("downloading", url)
        urllib.request.urlretrieve(url, str(tar))
        with tarfile.open(tar) as t:
            t.extractall(ck_dir)
        tar.unlink()
    except Exception as e:
        if tar.exists():
            tar.unlink()
        print(f"download failed ({e}). The official AGGAN link is dead (HTTP 404 since 2026).\n"
              f"  {AGGAN_FALLBACK}\n  Unpack it so that a file like  .../celeba_256_pretrained/200000-G.ckpt  sits under\n"
              f"  {ck_dir}\n  (128 or 256 both work: the size is read from the folder name). Until then the\n"
              f"  notebook runs without AGGAN.")
        return None
    ck = find_checkpoint(root)
    print("AGGAN weights:", ck)
    return ck


def _load_official_model_py(root=None):
    """Import AttentionGAN-v1-multi/model.py under a private name (it is called model.py,
    so a plain import could collide with other repos on sys.path)."""
    p = _multi_dir(root) / "model.py"
    spec = importlib.util.spec_from_file_location("aggan_official_model", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_image_instancenorm(G):
    """Make eval() behave like the official test path: InstanceNorm on the image's own stats."""
    n = 0
    for m in G.modules():
        if isinstance(m, nn.InstanceNorm2d):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            n += 1
    return n


class AGGANEditor:
    def __init__(self, device=None, root=None, ckpt=None, size=None):
        self.device = device or config.DEVICE
        ckpt = ckpt or find_checkpoint(root)
        if ckpt is None:
            raise FileNotFoundError("AGGAN weights not found: run aggan_model.setup() first.\n  " + AGGAN_FALLBACK)
        self.ckpt = ckpt
        self.size = size or (256 if any("256" in p for p in Path(ckpt).parts[-3:-1]) else 128)
        self.official = _load_official_model_py(root)
        self.G = self.official.Generator(64, len(AGGAN_ATTRS), 6).to(self.device)
        sd = torch.load(ckpt, map_location=self.device)
        missing, unexpected = self.G.load_state_dict(sd, strict=False)
        bad = [k for k in missing + unexpected if "running" not in k and "num_batches" not in k]
        if bad:
            raise RuntimeError(f"AGGAN checkpoint does not match the official Generator: {bad[:6]}")
        self.G.eval()
        self.n_in = per_image_instancenorm(self.G)
        for p in self.G.parameters():
            p.requires_grad_(False)
        print(f"AGGAN loaded: {ckpt}\n  size {self.size}, attrs {AGGAN_ATTRS}, "
              f"{self.n_in} InstanceNorm layers on per-image statistics (official test path)")

    def forward_t(self, x01, c):
        """Differentiable edit. x01: (B,3,size,size) in [0,1]; c: (B,5) target vector.
        Returns the edited image in [0,1] (not clamped, so gradients survive)."""
        y, _, _ = self.G(x01 * 2.0 - 1.0, c.to(x01.device))
        return (y + 1.0) / 2.0

    @torch.no_grad()
    def edit(self, img_u8, c):
        """HxWx3 uint8 (already resized to self.size) -> HxWx3 float [0,1]."""
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        y = self.forward_t(x.to(self.device), c).clamp(0, 1)
        return y[0].permute(1, 2, 0).cpu().numpy()

    @torch.no_grad()
    def official_test_output(self, img_u8, c):
        """The edit exactly as the official solver.test() computes it: a fresh Generator with the
        same weights, left in TRAINING mode (InstanceNorm on per-batch stats), no clamp. Used
        only to prove that edit() reproduces the official code."""
        G = self.official.Generator(64, len(AGGAN_ATTRS), 6).to(self.device)
        G.load_state_dict(torch.load(self.ckpt, map_location=self.device), strict=False)
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        y, _, _ = G(x.to(self.device) * 2 - 1, c.to(self.device))
        return ((y + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
