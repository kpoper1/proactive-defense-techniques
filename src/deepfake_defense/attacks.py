"""
Section 8 (Lab a/b face-only attack) and Section 8b (differentiable JPEG +
compression-aware EOT attack). Logic is unchanged from the notebook.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import kornia as K

from .stargan_model import run_G


# ---------------------------------------------------------------------------
# Section 8: Algorithm-1 style Lab attack (face-only)
# ---------------------------------------------------------------------------
def optimize_lab_face_only(
    x_rgb,            # (1,3,H,W) in [0,1]
    face_mask,        # (1,1,H,W) in [0,1]
    G,                # StarGAN generator
    c_list,           # list of (1,ATTR_DIM) attribute tensors
    K_steps=40,
    eps=9.0,          # max |theta| in Lab a/b
    lr=0.5,
    lambda_l2=0.0,
    use_l1=True,
):
    """Optimize theta_a, theta_b in Lab space against G, restricted to face_mask.
    Returns x_adv_rgb (1,3,H,W) [0,1], theta_a, theta_b (1,1,H,W)."""
    device = x_rgb.device

    with torch.no_grad():
        y_orig_list = [run_G(G, x_rgb, c) for c in c_list]

    lab = K.color.rgb_to_lab(x_rgb).detach()
    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]

    theta_a = torch.zeros_like(A, requires_grad=True)
    theta_b = torch.zeros_like(B, requires_grad=True)
    M = face_mask.to(device)
    optimizer = torch.optim.Adam([theta_a, theta_b], lr=lr)

    def loss_fn(y_adv, y_ref):
        return F.l1_loss(y_adv, y_ref) if use_l1 else F.mse_loss(y_adv, y_ref)

    for _ in range(K_steps):
        optimizer.zero_grad()
        with torch.no_grad():
            theta_a.clamp_(-eps, eps)
            theta_b.clamp_(-eps, eps)
        A_adv = A + theta_a * M
        B_adv = B + theta_b * M
        lab_adv = torch.cat([L, A_adv, B_adv], dim=1)
        x_adv_rgb = torch.clamp(K.color.lab_to_rgb(lab_adv), 0.0, 1.0)

        y_adv_list = [run_G(G, x_adv_rgb, c) for c in c_list]
        loss_dist = 0.0
        for y_orig, y_adv in zip(y_orig_list, y_adv_list):
            loss_dist = loss_dist + loss_fn(y_adv, y_orig)

        if lambda_l2 > 0.0:
            loss = -loss_dist + lambda_l2 * ((theta_a ** 2).mean() + (theta_b ** 2).mean())
        else:
            loss = -loss_dist
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        theta_a.clamp_(-eps, eps)
        theta_b.clamp_(-eps, eps)
        lab_adv = torch.cat([L, A + theta_a * M, B + theta_b * M], dim=1)
        x_adv_rgb = torch.clamp(K.color.lab_to_rgb(lab_adv), 0.0, 1.0)

    return x_adv_rgb, theta_a.detach(), theta_b.detach()


# ---------------------------------------------------------------------------
# Section 8b: differentiable JPEG
# c23 -> QF75, c40 -> QF40 (image-domain proxies for FF++ H.264)
# ---------------------------------------------------------------------------
_Y_TABLE = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_C_TABLE = torch.tensor([
    [17, 18, 24, 47, 99, 99, 99, 99], [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99], [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99]], dtype=torch.float32)


def _dct_matrix(n=8):
    m = torch.zeros(n, n)
    for u in range(n):
        for x in range(n):
            a = np.sqrt(1.0 / n) if u == 0 else np.sqrt(2.0 / n)
            m[u, x] = a * np.cos((2 * x + 1) * u * np.pi / (2 * n))
    return m


def _quality_to_tables(quality, device):
    q = float(quality)
    factor = 5000.0 / q if q < 50 else 200.0 - q * 2.0
    scale = lambda t: torch.clamp(torch.floor((t * factor + 50.0) / 100.0), min=1.0)
    return scale(_Y_TABLE).to(device), scale(_C_TABLE).to(device)


def _ste_round(x):
    # straight-through rounding: forward rounds, backward passes gradient through
    return x + (torch.round(x) - x).detach()


def _rgb_to_ycbcr(x):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return torch.cat([y, cb, cr], 1)


def _ycbcr_to_rgb(x):
    y, cb, cr = x[:, 0:1], x[:, 1:2] - 128.0, x[:, 2:3] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], 1)


def _block_dct_quant(chan, D, qtable):
    B, _, H, W = chan.shape
    x = chan.reshape(B, 1, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5).contiguous()
    coeff = torch.matmul(torch.matmul(D, x), D.t())
    q = _ste_round(coeff / qtable) * qtable
    rec = torch.matmul(torch.matmul(D.t(), q), D)
    return rec.permute(0, 1, 2, 4, 3, 5).contiguous().reshape(B, 1, H, W)


def diff_jpeg(x_rgb01, quality=75, chroma_subsample=True):
    """Differentiable JPEG. x_rgb01 (B,3,H,W) in [0,1] -> (B,3,H,W) in [0,1]."""
    device = x_rgb01.device
    B, C, H0, W0 = x_rgb01.shape
    D = _dct_matrix(8).to(device)
    yq, cq = _quality_to_tables(quality, device)
    ph, pw = (8 - H0 % 8) % 8, (8 - W0 % 8) % 8
    x = F.pad(x_rgb01, (0, pw, 0, ph), mode="replicate") * 255.0
    ycc = _rgb_to_ycbcr(x)
    Yc, Cb, Cr = ycc[:, 0:1], ycc[:, 1:2], ycc[:, 2:3]
    if chroma_subsample:   # 4:2:0 -- a big part of why chroma perturbations die
        Cb = F.interpolate(F.avg_pool2d(Cb, 2), size=Cb.shape[-2:], mode="nearest")
        Cr = F.interpolate(F.avg_pool2d(Cr, 2), size=Cr.shape[-2:], mode="nearest")
    Yc = _block_dct_quant(Yc - 128.0, D, yq) + 128.0
    Cb = _block_dct_quant(Cb - 128.0, D, cq) + 128.0
    Cr = _block_dct_quant(Cr - 128.0, D, cq) + 128.0
    rgb = _ycbcr_to_rgb(torch.cat([Yc, Cb, Cr], 1)) / 255.0
    return torch.clamp(rgb[:, :, :H0, :W0], 0.0, 1.0)


# ---------------------------------------------------------------------------
# Section 8b: compression-aware (EOT) Lab attack
# ---------------------------------------------------------------------------
def optimize_lab_face_only_eot(
    x_rgb, face_mask, G, c_list,
    K_steps=60, eps=9.0, lr=0.5,
    jpeg_qualities=(75, 40),   # c23 / c40 proxies to train robustness against
    chroma_subsample=True,
    include_clean=True,        # also keep the uncompressed view in the loss
    use_l1=True,
):
    """Like optimize_lab_face_only, but each step averages the disruption loss over
    the clean x_adv AND JPEG-recompressed copies (EOT). Returns the CLEAN
    (uncompressed) protected image -- what the user actually posts."""
    device = x_rgb.device
    with torch.no_grad():
        y_orig_list = [run_G(G, x_rgb, c) for c in c_list]

    lab = K.color.rgb_to_lab(x_rgb).detach()
    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    theta_a = torch.zeros_like(A, requires_grad=True)
    theta_b = torch.zeros_like(B, requires_grad=True)
    M = face_mask.to(device)
    optim = torch.optim.Adam([theta_a, theta_b], lr=lr)
    lossf = (lambda a, b: F.l1_loss(a, b)) if use_l1 else (lambda a, b: F.mse_loss(a, b))

    for _ in range(K_steps):
        optim.zero_grad()
        with torch.no_grad():
            theta_a.clamp_(-eps, eps)
            theta_b.clamp_(-eps, eps)
        x_adv = torch.clamp(K.color.lab_to_rgb(torch.cat([L, A + theta_a * M, B + theta_b * M], 1)), 0.0, 1.0)

        views = [x_adv] if include_clean else []
        for q in jpeg_qualities:
            views.append(diff_jpeg(x_adv, quality=q, chroma_subsample=chroma_subsample))

        loss_dist = 0.0
        for v in views:
            for y_orig, c in zip(y_orig_list, c_list):
                loss_dist = loss_dist + lossf(run_G(G, v, c), y_orig)
        loss = -loss_dist / (len(views) * len(c_list))
        loss.backward()
        optim.step()

    with torch.no_grad():
        theta_a.clamp_(-eps, eps)
        theta_b.clamp_(-eps, eps)
        x_adv_rgb = torch.clamp(K.color.lab_to_rgb(torch.cat([L, A + theta_a * M, B + theta_b * M], 1)), 0.0, 1.0)
    return x_adv_rgb, theta_a.detach(), theta_b.detach()


# ---------------------------------------------------------------------------
# small tensor/np helpers used across sections
# ---------------------------------------------------------------------------
def to_tensor01(rgb_uint8, device):
    """(H,W,3) uint8 -> (1,3,H,W) float [0,1] on device."""
    return torch.from_numpy(rgb_uint8).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)


def mask_to_tensor(mask_hw, device):
    return torch.from_numpy(mask_hw).float().unsqueeze(0).unsqueeze(0).to(device)


def to_uint8(x01):
    """(1,3,H,W) tensor in [0,1] -> (H,W,3) uint8 (same truncation as the notebook)."""
    return (x01.detach().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def to_np01(x01):
    return x01.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
