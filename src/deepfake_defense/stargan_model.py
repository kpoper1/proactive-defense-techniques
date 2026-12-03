"""
Section 7 + first half of Section 8: StarGAN (CelebA-128, 5 attrs) loader,
attribute vectors, normalisation helpers and run_G.
"""
from __future__ import annotations

import torch

from . import config
from .compat import repo_context

# StarGAN CelebA-128 pretrained config:
# selected_attrs = Black_Hair Blond_Hair Brown_Hair Male Young
ATTR_NAMES = ["Black_Hair", "Blond_Hair", "Brown_Hair", "Male", "Young"]
ATTR_INDEX = {name: i for i, name in enumerate(ATTR_NAMES)}
ATTR_DIM = len(ATTR_NAMES)


def load_stargan(device=None, ckpt=config.STARGAN_CKPT):
    device = device or config.DEVICE
    with repo_context(config.STARGAN_DIR):
        from model import Generator   # StarGAN's Generator class
        G = Generator(conv_dim=64, c_dim=ATTR_DIM, repeat_num=6)
    if not ckpt.is_file():
        raise FileNotFoundError(f"{ckpt} missing. Run  python scripts/setup_models.py")
    G.load_state_dict(torch.load(str(ckpt), map_location=device))
    G = G.to(device).eval()
    n = use_instance_stats(G)
    print("Loaded StarGAN generator from:", ckpt)
    print(f"StarGAN InstanceNorm layers switched to per-image statistics: {n}  (expected 17)")
    return G


def use_instance_stats(model):
    """Section 7-fix: StarGAN's InstanceNorm must use each image's own statistics.

    The official StarGAN code never calls .eval(); with .eval() these layers switch to
    stored running averages, which gives colour casts, darkening and a grid pattern on
    every output. After this, .eval() is harmless (the layers no longer have running
    stats). Matches the official behaviour exactly and keeps gradients for the attack.
    """
    import torch.nn as nn
    n = 0
    for m in model.modules():
        if isinstance(m, nn.InstanceNorm2d):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            n += 1
    return n


def make_target_vector(attr_name, device=None):
    """Return a (1, ATTR_DIM) tensor for the desired attribute."""
    device = device or config.DEVICE
    c = torch.zeros(1, ATTR_DIM, device=device)
    key = {
        "young": "Young", "male": "Male", "blond": "Blond_Hair",
        "black_hair": "Black_Hair", "brown_hair": "Brown_Hair",
    }.get(attr_name.lower())
    if key is None:
        raise ValueError(f"Unknown attribute name: {attr_name}")
    c[0, ATTR_INDEX[key]] = 1.0
    return c


def norm_for_G(x_rgb01):
    """[0,1] -> [-1,1] for StarGAN."""
    return x_rgb01 * 2.0 - 1.0


def denorm_from_G(x_m1_1):
    """[-1,1] -> [0,1]."""
    return (x_m1_1 + 1.0) / 2.0


def run_G(G, x_rgb01, c):
    """x_rgb01 (1,3,H,W) in [0,1], c (1,ATTR_DIM) -> y in [0,1].
    No @torch.no_grad so gradients can flow from G back to theta."""
    y = G(norm_for_G(x_rgb01), c)
    return torch.clamp(denorm_from_G(y), 0.0, 1.0)
