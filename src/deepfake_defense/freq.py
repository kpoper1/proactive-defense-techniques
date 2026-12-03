"""
Section 26: frequency-domain (DCT) parameterization of the perturbation.

The perturbation is optimised as 2-D DCT coefficients of the face crop, and only a
low/mid band of them is allowed to be non-zero. The pixel perturbation is
    delta = clamp( IDCT2(coef * band), -eps, eps )
so the L-infinity budget is enforced exactly in pixel space (same meaning of eps
as the pixel parameterization), while the energy is restricted to the frequencies
that JPEG's 8x8 quantization and CNN downsampling keep.

Band: normalized radius r = sqrt((u/H)^2 + (v/W)^2) of DCT-II index (u, v).
A DCT-II basis vector of index u has period 2H/u pixels, so r <= 0.25 keeps
patterns with a period of 8 pixels or more, i.e. what survives an 8x8 JPEG block.
Same idea as the low/mid-frequency perturbations of FaceShield (ICCV 2025) and
MetaCloak-JPEG; Sharma et al. (IJCAI-19) for the transfer argument.
"""
from __future__ import annotations

import math

import torch


def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix D (n x n): coefficients = D @ signal, signal = D.T @ coefficients."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n))
    D[0] *= math.sqrt(1.0 / n)
    D[1:] *= math.sqrt(2.0 / n)
    return D.to(device=device, dtype=dtype)


def band_mask(h: int, w: int, cut: float = 0.25, lo: float = 0.0, device=None) -> torch.Tensor:
    """(h, w) {0,1} mask of the DCT coefficients with lo <= r <= cut."""
    u = torch.arange(h, dtype=torch.float32).view(-1, 1) / h
    v = torch.arange(w, dtype=torch.float32).view(1, -1) / w
    r = torch.sqrt(u ** 2 + v ** 2)
    return ((r >= lo) & (r <= cut)).float().to(device)


class DCTParam:
    """Holds the DCT matrices and band for one crop size.

        p = DCTParam(H, W, cut=0.25, device=dev)
        coef = torch.zeros(1, C, H, W, requires_grad=True)
        d_pix = p.expand(coef, eps)          # (1, C, H, W), |d_pix| <= eps
        p.project_(coef, eps)                # after each step (in-place, no grad)
    """

    def __init__(self, h: int, w: int, cut: float = 0.25, lo: float = 0.0, device=None):
        self.h, self.w = h, w
        self.DH = dct_matrix(h, device)
        self.DW = dct_matrix(w, device)
        self.band = band_mask(h, w, cut, lo, device)[None, None]
        self.n_band = int(self.band.sum().item())
        assert self.n_band > 0, f"empty DCT band (cut={cut}, lo={lo}, size {h}x{w})"

    def dct2(self, x: torch.Tensor) -> torch.Tensor:
        return self.DH @ x @ self.DW.T

    def idct2(self, c: torch.Tensor) -> torch.Tensor:
        return self.DH.T @ c @ self.DW

    def expand(self, coef: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.clamp(self.idct2(coef * self.band), -eps, eps)

    @torch.no_grad()
    def project_(self, coef: torch.Tensor, eps: float, iters: int = 2) -> None:
        """Pull the coefficients back so the band-limited signal stays inside the
        eps box (alternating projection; expand() clamps anyway, this only keeps
        the variable from drifting far outside it)."""
        for _ in range(iters):
            d = torch.clamp(self.idct2(coef * self.band), -eps, eps)
            coef.copy_(self.dct2(d) * self.band)

    def coef_step(self, pixel_step: float) -> float:
        """Coefficient step giving the same per-pixel RMS change as a pixel-domain
        sign step of size pixel_step (orthonormal DCT preserves energy)."""
        return pixel_step * math.sqrt(self.h * self.w / self.n_band)
